"""Stage 3: supervised fine-tuning with the ChatML template (TRL SFTTrainer + LoRA).

Data: data/sft/{train,val}.jsonl in TRL's conversational prompt-completion format
(system + user -> assistant). completion_only_loss=True, so only the assistant turn is trained.
The ChatML template is the one shipped with Qwen2.5 (<|im_start|>role ... <|im_end|>).
The end-of-turn token is <|im_end|>, as in Qwen2.5-Instruct, so generation stops after one reply.

The same script and hyper-parameters are used for both arms of RQ2:
  direct SFT : --model_path Qwen/Qwen2.5-0.5B
  CPT -> SFT : --model_path <merged CPT model>
Reruns resume from the last checkpoint in --out_dir.
"""
import argparse
import glob
import json
import os
import time

import torch

from .common import DATA, init_im_end_from_eot, read_jsonl, seed_everything, write_json


def last_checkpoint(out_dir):
    cks = sorted(glob.glob(os.path.join(out_dir, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    return cks[-1] if cks else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_dir", default=os.path.join(DATA, "sft"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=1536)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--eval_steps", type=int, default=100)
    ap.add_argument("--save_steps", type=int, default=100)
    ap.add_argument("--max_train", type=int, default=None, help="debug: limit training rows")
    ap.add_argument("--max_steps", type=int, default=-1, help="debug override")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported() and "T4" not in torch.cuda.get_device_name(0)
    fp16 = cuda and not bf16

    tok = AutoTokenizer.from_pretrained(args.model_path)
    tok.eos_token = "<|im_end|>"          # end of an assistant turn (as in Qwen2.5-Instruct)
    tok.pad_token = "<|endoftext|>"

    def load(split, limit=None):
        rows = read_jsonl(os.path.join(args.data_dir, f"{split}.jsonl"))
        keep, dropped = [], 0
        for r in rows:
            text = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
            n = len(tok(text, add_special_tokens=False)["input_ids"])
            if n > args.max_length:      # drop instead of truncating away the answer
                dropped += 1
                continue
            keep.append({"prompt": r["prompt"], "completion": r["completion"]})
        print(f"{split}: {len(keep):,} rows ({dropped} longer than {args.max_length} tokens dropped)", flush=True)
        return Dataset.from_list(keep[:limit] if limit else keep)

    train_ds = load("train", args.max_train)
    val_ds = load("val", None if not args.max_train else max(8, args.max_train // 20))

    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.float32, attn_implementation="sdpa")
    init_im_end_from_eot(model, tok)   # untrained <|im_end|> row in the base model, see common.py
    model.generation_config.eos_token_id = [tok.convert_tokens_to_ids("<|im_end|>"),
                                            tok.convert_tokens_to_ids("<|endoftext|>")]
    model.generation_config.pad_token_id = tok.pad_token_id

    peft_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
                          task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    class FileLog(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if logs:
                with open(os.path.join(args.out_dir, "log_history.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(logs, step=state.global_step)) + "\n")

    cfg = SFTConfig(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_bs,
        per_device_eval_batch_size=args.micro_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        weight_decay=0.0,
        max_grad_norm=1.0,
        fp16=fp16,
        bf16=bf16,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
        eos_token="<|im_end|>",
        train_sampling_strategy="group_by_length",
        dataloader_num_workers=2 if cuda else 0,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tok, peft_config=peft_cfg, callbacks=[FileLog()])
    trainer.model.print_trainable_parameters()

    # sanity check: show which tokens of the first example carry loss
    ex = trainer.train_dataset[0]
    mask = ex.get("completion_mask") or [int(l != -100) for l in ex.get("labels", [])]
    if mask:
        ids = [i for i, m in zip(ex["input_ids"], mask) if m]
        print("trained span of example 0:", repr(tok.decode(ids)[-300:]), flush=True)

    ck = last_checkpoint(args.out_dir)
    if ck:
        print("resuming from", ck, flush=True)
    else:
        m0 = trainer.evaluate()
        print("step 0:", m0, flush=True)
        with open(os.path.join(args.out_dir, "log_history.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(m0, step=0)) + "\n")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=ck)
    final = trainer.evaluate()
    print("final:", final, flush=True)

    out = os.path.join(args.out_dir, "final")
    trainer.save_model(out)
    tok.save_pretrained(out)
    write_json(os.path.join(args.out_dir, "log_history.json"), trainer.state.log_history)
    write_json(os.path.join(args.out_dir, "run_config.json"), dict(
        vars(args), train_rows=len(train_ds), val_rows=len(val_ds), fp16=fp16, bf16=bf16,
        gpu=torch.cuda.get_device_name(0) if cuda else "cpu", train_seconds_this_session=time.time() - t0,
        final_eval=final))
    print("saved", out)


if __name__ == "__main__":
    main()

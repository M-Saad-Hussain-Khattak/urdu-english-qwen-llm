"""Generate Kaggle script kernels (kaggle/kernels/<name>/{run.py,kernel-metadata.json}).

Each kernel = shared setup (kernels/common/setup_snippet.py) + a stage body below.
Push and run:  kaggle kernels push -p kaggle/kernels/<name> --accelerator NvidiaTeslaT4
Later stages attach earlier kernels' outputs (runs/, results/) via kernel_sources.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
USER = "saadhussainktk"
DATASET = f"{USER}/urdullm-project"

BODIES = {}

BODIES["urdullm-smoke"] = ([], r'''
# throughput + environment check: CPT on GPU0 and SFT on GPU1 in parallel, then the 4-bit judge
p1 = bg("python -m src.train_cpt --urdu_frac 0.75 --total_tokens 10000000 --out_dir runs/smoke_cpt "
        "--max_steps 12 --eval_steps 6 --save_steps 1000 --eval_blocks 16", 0, "logs/smoke_cpt.log")
p2 = bg("python -m src.train_sft --model_path Qwen/Qwen2.5-0.5B --out_dir runs/smoke_sft --max_train 3000 "
        "--max_steps 12 --eval_steps 1000 --save_steps 1000", 1, "logs/smoke_sft.log")
wait_all([p1, p2])
sh("grep -h tokens_per_sec runs/smoke_cpt/log_history.jsonl | tail -3", check=False)
sh("tail -5 runs/smoke_sft/log_history.jsonl", check=False)
sh("tail -25 logs/smoke_cpt.log; tail -25 logs/smoke_sft.log", check=False)
sh("python -m src.generate --models instruct=Qwen/Qwen2.5-0.5B-Instruct --out_dir runs/smoke_gen --limit 8 --max_new_tokens 200")
sh("python -m src.judge absolute --gen_dir runs/smoke_gen --models instruct --out runs/smoke_judge.jsonl")
sh("python -c \"import json;[print(json.loads(l)['id'],json.loads(l)['score'],json.loads(l)['reason']) for l in open('runs/smoke_judge.jsonl')]\"")
sh("rm -rf runs/smoke_cpt/checkpoint-* runs/smoke_cpt/final runs/smoke_sft/checkpoint-* runs/smoke_sft/final", check=False)
print(f"total {(time.time()-T0)/60:.1f} min")
''')

BODIES["urdullm-cpt"] = ([], r'''
# RQ1: four CPT runs (same 10M-token budget, nested data), two at a time (one per T4)
TOTAL = 10_000_000
def cpt(r, gpu):
    out = f"runs/cpt_{r}"
    if os.path.exists(f"{out}/final/adapter_model.safetensors"):
        print("done:", out); return None
    return bg(f"python -m src.train_cpt --urdu_frac {int(r[2:])/100} --total_tokens {TOTAL} --out_dir {out}",
              gpu, f"logs/cpt_{r}.log")
for pair in (("ur75", "ur50"), ("ur90", "ur100")):
    wait_all([p for p in (cpt(pair[0], 0), cpt(pair[1], 1)) if p])
    sh(f"tail -4 logs/cpt_{pair[0]}.log logs/cpt_{pair[1]}.log", check=False)
for r in ("ur50", "ur75", "ur90", "ur100"):
    sh(f"rm -rf runs/cpt_{r}/checkpoint-*", check=False)   # keep only final adapters (output size)
sh("python -m src.merge_lora --base Qwen/Qwen2.5-0.5B --adapter runs/cpt_ur75/final --out runs/cpt_ur75/merged")
# RQ1 evaluation: perplexity on GPU0, benchmarks on GPU1
models = "base=Qwen/Qwen2.5-0.5B " + " ".join(f"cpt_{r}=Qwen/Qwen2.5-0.5B::runs/cpt_{r}/final"
                                             for r in ("ur50", "ur75", "ur90", "ur100"))
wait_all([bg(f"python -m src.eval_ppl --models {models} --out results/ppl.json", 0, "logs/eval_ppl.log"),
          bg(f"python -m src.eval_benchmarks --models {models} --n 1000 --out results/benchmarks.json", 1,
             "logs/eval_bench.log")])
sh("tail -8 logs/eval_ppl.log logs/eval_bench.log", check=False)
sh("python -m src.analyze --runs_dir runs --results_dir results", check=False)
print(f"total {(time.time()-T0)/60:.1f} min")
''')

BODIES["urdullm-sft"] = (["urdullm-cpt"], r'''
# RQ2: identical SFT from the CPT model (GPU0) and from the original base model (GPU1)
assert os.path.exists("runs/cpt_ur75/merged/model.safetensors"), "CPT kernel output missing"
def sft(name, start, gpu):
    out = f"runs/{name}"
    if os.path.exists(f"{out}/final/adapter_model.safetensors"):
        print("done:", out); return None
    return bg(f"python -m src.train_sft --model_path {start} --out_dir {out}", gpu, f"logs/{name}.log")
wait_all([p for p in (sft("sft_cpt", "runs/cpt_ur75/merged", 0), sft("sft_direct", "Qwen/Qwen2.5-0.5B", 1)) if p])
sh("tail -6 logs/sft_cpt.log logs/sft_direct.log", check=False)
for name, start in (("sft_cpt", "runs/cpt_ur75/merged"), ("sft_direct", "Qwen/Qwen2.5-0.5B")):
    sh(f"rm -rf runs/{name}/checkpoint-*", check=False)
    sh(f"python -m src.merge_lora --base {start} --adapter runs/{name}/final --out runs/{name}/merged")
sh("rm -rf runs/cpt_ur75/merged runs/cpt_ur50 runs/cpt_ur90 runs/cpt_ur100", check=False)  # already in the CPT kernel output
sh("python -m src.analyze --runs_dir runs --results_dir results", check=False)
print(f"total {(time.time()-T0)/60:.1f} min")
''')

BODIES["urdullm-eval"] = (["urdullm-cpt", "urdullm-sft"], r'''
# generation (4 models, 2 GPUs) -> judge (absolute, pairwise, calibration) -> PPL of chat models -> tables
assert os.path.exists("runs/sft_cpt/merged/model.safetensors"), "SFT kernel output missing"
wait_all([bg("python -m src.generate --models base=Qwen/Qwen2.5-0.5B instruct=Qwen/Qwen2.5-0.5B-Instruct "
             "--out_dir results/generations", 0, "logs/gen_a.log"),
          bg("python -m src.generate --models sft_direct=runs/sft_direct/merged cpt_sft=runs/sft_cpt/merged "
             "--out_dir results/generations", 1, "logs/gen_b.log")])
sh("python -m src.make_calibration --out_dir results/generations_calib")
wait_all([bg("python -m src.judge absolute --gen_dir results/generations --models base instruct sft_direct cpt_sft "
             "--out results/judge_absolute.jsonl", 0, "logs/judge_abs.log"),
          bg("python -m src.judge pairwise --gen_dir results/generations --pair cpt_sft sft_direct "
             "--out results/judge_pairwise.jsonl && python -m src.judge absolute --gen_dir results/generations_calib "
             "--models reference mismatched --out results/judge_calibration.jsonl", 1, "logs/judge_pair.log")])
sh("tail -3 logs/judge_abs.log logs/judge_pair.log", check=False)
B = "Qwen/Qwen2.5-0.5B"
wait_all([bg(f"python -m src.eval_ppl --models base={B} " + " ".join(f"cpt_ur{r}={B}::runs/cpt_ur{r}/final" for r in (50, 75, 90, 100))
             + " --out results/ppl_a.json", 0, "logs/eval_ppl_a.log"),
          bg("python -m src.eval_ppl --models instruct=Qwen/Qwen2.5-0.5B-Instruct sft_direct=runs/sft_direct/merged "
             "cpt_sft=runs/sft_cpt/merged --out results/ppl_b.json", 1, "logs/eval_ppl_b.log")])
sh("tail -6 logs/eval_ppl_a.log logs/eval_ppl_b.log", check=False)
import json
json.dump({**json.load(open("results/ppl_a.json")), **json.load(open("results/ppl_b.json"))},
          open("results/ppl.json", "w"), indent=2)
sh("python -m src.analyze --runs_dir runs --results_dir results")
sh("rm -rf runs/sft_cpt runs/sft_direct runs/cpt_*", check=False)  # weights live in the earlier kernels' outputs
print(f"total {(time.time()-T0)/60:.1f} min")
''')


BODIES["urdullm-judge2"] = (["urdullm-eval"], r'''
# re-run the pairwise + calibration judging (crashed in urdullm-eval: concurrent model download race)
assert os.path.exists("results/generations/cpt_sft.jsonl")
sh("python -c \"from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-7B-Instruct')\"")  # download once
wait_all([bg("python -m src.judge pairwise --gen_dir results/generations --pair cpt_sft sft_direct "
             "--out results/judge_pairwise.jsonl", 0, "logs/judge_pair.log"),
          bg("python -m src.judge absolute --gen_dir results/generations_calib --models reference mismatched "
             "--out results/judge_calibration.jsonl", 1, "logs/judge_calib.log")])
sh("tail -3 logs/judge_pair.log logs/judge_calib.log", check=False)
sh("python -m src.analyze --runs_dir runs --results_dir results", check=False)
''')

def main():
    setup = open(os.path.join(HERE, "kernels", "common", "setup_snippet.py"), encoding="utf-8").read()
    for name, (deps, body) in BODIES.items():
        d = os.path.join(HERE, "kernels", name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "run.py"), "w", encoding="utf-8") as f:
            f.write(setup + "\n" + body.strip() + "\n")
        meta = {"id": f"{USER}/{name}", "title": name, "code_file": "run.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "dataset_sources": [DATASET], "kernel_sources": [f"{USER}/{k}" for k in deps],
                "competition_sources": [], "model_sources": []}
        with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        print("wrote", d)


if __name__ == "__main__":
    main()

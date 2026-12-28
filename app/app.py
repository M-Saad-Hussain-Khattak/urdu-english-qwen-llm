"""Gradio demo for the bilingual (Urdu-English) Qwen2.5-0.5B project. Two tabs:

  Chat            : chat with our final model (CPT + SFT).
  Compare models  : one prompt, answered side by side by every model along the way:
                    base -> our CPT stage -> our SFT-only model -> our final model, plus Qwen2.5-0.5B-Instruct.

Run locally (CPU is fine):
    pip install gradio transformers peft torch
    python app/app.py            then open http://127.0.0.1:7860
The chat model loads at start. The other comparison models load the first time you press "Compare"
(about 10 GB RAM for all five). On Colab a public link is made automatically.
"""
import html
import os
import threading
import time

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("MODEL_ID", "Saadktk/qwen2.5-0.5b-urdu-cpt-sft")
BASE = "Qwen/Qwen2.5-0.5B"
SYSTEM_PROMPT = ("You are a helpful bilingual assistant. "
                 "Reply in the same language as the user: Urdu for Urdu messages, English for English messages.")
COMPARE = [  # (key, title above the window, subtitle, where to load it from)
    ("base", "Qwen2.5-0.5B (base)", "Starting point. No Urdu training, no instruction tuning.", BASE),
    ("cpt", "Ours, stage 1: Urdu CPT only", "Base + continual pre-training LoRA (75% Urdu). Not a chat model yet.",
     ("lora", "Saadktk/qwen2.5-0.5b-urdu-cpt75-lora")),
    ("sft_direct", "Ours: SFT only (no CPT)", "Instruction tuning directly on the base. RQ2 comparison model.",
     "Saadktk/qwen2.5-0.5b-urdu-sft-direct"),
    ("cpt_sft", "Ours, final: CPT + SFT", "Continual pre-training (40M tokens), then instruction tuning.", MODEL_ID),
    ("instruct", "Qwen2.5-0.5B-Instruct (official)", "Alibaba's own chat model of the same size. Reference.",
     "Qwen/Qwen2.5-0.5B-Instruct"),
]

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
LOADED, LOCK = {}, threading.Lock()


def get_model(src):
    """Load a model once and keep it in memory. src is a repo id or ("lora", adapter_repo)."""
    with LOCK:
        if src not in LOADED:
            print(f"loading {src} ...", flush=True)
            if isinstance(src, tuple):  # base model + LoRA adapter, merged for speed
                from peft import PeftModel
                base = AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype)
                model = PeftModel.from_pretrained(base, src[1]).merge_and_unload()
                tok = AutoTokenizer.from_pretrained(BASE)
            else:
                model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype)
                tok = AutoTokenizer.from_pretrained(src)
            LOADED[src] = (tok, model.to(device).eval())
        return LOADED[src]


def stream(src, msgs, temperature, max_new_tokens):
    tok, model = get_model(src)
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kw = dict(**ids, streamer=streamer, max_new_tokens=int(max_new_tokens), repetition_penalty=1.1,
              eos_token_id=stop, pad_token_id=tok.pad_token_id or stop[-1])
    if temperature > 0:
        kw.update(do_sample=True, temperature=float(temperature), top_p=0.9)
    else:
        kw.update(do_sample=False)
    threading.Thread(target=model.generate, kwargs=kw).start()
    yield from streamer


# ---------------- tab 1: chat ----------------
def chat(message, history, temperature, max_new_tokens):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history:  # gradio messages: {"role", "content"}; content may be a list of parts in gradio 6
        c = turn["content"]
        if isinstance(c, list):
            c = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
        msgs.append({"role": turn["role"], "content": str(c)})
    msgs.append({"role": "user", "content": message})
    out = ""
    for piece in stream(MODEL_ID, msgs, temperature, max_new_tokens):
        out += piece
        yield out


# ---------------- tab 2: side-by-side comparison ----------------
def box(text, note=""):
    body = html.escape(text) if text else '<span class="muted">waiting...</span>'
    foot = f'<div class="muted foot">{note}</div>' if note else ""
    return f'<div class="answer" dir="auto">{body}</div>{foot}'


def compare(prompt, selected, temperature, max_new_tokens):
    prompt = (prompt or "").strip()
    keys = [m[0] for m in COMPARE]
    outs = {k: box("", "" if k in selected else "skipped") for k in keys}
    if not prompt:
        yield [outs[k] for k in keys]
        return
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    for key, title, _, src in COMPARE:  # one model at a time, so each gets the whole CPU
        if key not in selected:
            continue
        if src not in LOADED:
            outs[key] = box("", "loading model (first time only)...")
            yield [outs[k] for k in keys]
        text, t0 = "", None
        for piece in stream(src, msgs, temperature, max_new_tokens):
            t0 = t0 or time.time()
            text += piece
            outs[key] = box(text, "generating...")
            yield [outs[k] for k in keys]
        outs[key] = box(text, f"done in {time.time() - (t0 or time.time()):.1f} s")
        yield [outs[k] for k in keys]


CSS = """
.message-wrap .message, textarea { font-size: 16px; }
.message-wrap .message:has(:lang(ur)), [dir=rtl] { font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', serif; }
.panel { border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 10px; }
.panel h3 { margin: 0 0 2px 0; font-size: 17px; }
.panel .sub { font-size: 12.5px; opacity: .75; margin-bottom: 6px; }
.final { border: 2px solid #2e7d32; }
.answer { white-space: pre-wrap; font-size: 16px; line-height: 1.7; min-height: 120px; unicode-bidi: plaintext;
          font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', system-ui, sans-serif; }
.muted { opacity: .55; } .foot { font-size: 12px; margin-top: 6px; }
"""

get_model(MODEL_ID)  # the chat model is ready before the page opens

with gr.Blocks(title="Urdu-English Bilingual Assistant") as demo:
    gr.Markdown("# اردو–English Bilingual Assistant (Qwen2.5-0.5B, CPT + SFT)")
    with gr.Tabs():
        with gr.Tab("Chat"):
            gr.ChatInterface(
                chat,
                description=f"Model: `{MODEL_ID}`. Ask in Urdu or English; the assistant answers in the same language. "
                            "Clear the chat before starting a new topic.",
                additional_inputs=[gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="temperature (0 = greedy)"),
                                   gr.Slider(32, 2048, value=1024, step=32, label="max new tokens")],
                examples=[["پاکستان کا سب سے بلند پہاڑ کون سا ہے؟", 0.0, 1024],
                          ["Explain photosynthesis in simple words.", 0.0, 1024],
                          ["اس جملے کا انگریزی میں ترجمہ کریں: علم حاصل کرنا ہر انسان کا حق ہے۔", 0.0, 128],
                          ["Translate into Urdu: Cleanliness is half of faith.", 0.0, 128],
                          ["صحت مند زندگی کے لیے پانچ مشورے دیں۔", 0.7, 1024]],
            )
        with gr.Tab("Compare models"):
            gr.Markdown("Type one prompt. Every model answers it with the same settings, so you can compare them "
                        "side by side. Models run one after another, left to right. "
                        "The first run also loads the models, so it takes longer.")
            with gr.Row():
                prompt = gr.Textbox(label="Prompt (Urdu or English)", lines=2, scale=5,
                                    placeholder="مثال: اس جملے کا انگریزی میں ترجمہ کریں: بارش کی وجہ سے آج اسکول بند ہے۔")
                run = gr.Button("Compare", variant="primary", scale=1)
            with gr.Accordion("Settings", open=False):
                selected = gr.CheckboxGroup([(m[1], m[0]) for m in COMPARE], value=[m[0] for m in COMPARE],
                                            label="Models to run (untick some to get answers faster)")
                c_temp = gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="temperature (0 = same answer every time)")
                c_max = gr.Slider(64, 2048, value=1024, step=32, label="max new tokens (Urdu needs more than English)")
            boxes = []
            with gr.Row(equal_height=False):
                for key, title, sub, _ in COMPARE:
                    with gr.Column(min_width=260, elem_classes=["panel"] + (["final"] if key == "cpt_sft" else [])):
                        gr.HTML(f"<h3>{html.escape(title)}</h3><div class='sub'>{html.escape(sub)}</div>")
                        boxes.append(gr.HTML(box("")))
            gr.Examples([["اس جملے کا انگریزی میں ترجمہ کریں: بارش کی وجہ سے آج اسکول بند ہے۔"],
                         ["Translate into Urdu: Reading books every day improves your vocabulary."],
                         ["امتحان کی تیاری کیسے کی جائے؟ چند مشورے دیں۔"],
                         ["کمپیوٹر کیا ہے؟ آسان الفاظ میں سمجھائیں۔"],
                         ["What are the benefits of drinking water? Answer in Urdu."],
                         ["سورج کہاں سے نکلتا ہے؟"],
                         ["پانی کیوں ضروری ہے؟"],
                         ["ایک ہفتے میں کتنے دن ہوتے ہیں؟"],
                         ["اچھی صحت کے لیے ایک مشورہ دیں۔"],
                         ["دوست کسے کہتے ہیں؟"]], inputs=[prompt])
            c_inputs = [prompt, selected, c_temp, c_max]
            run.click(compare, c_inputs, boxes)
            prompt.submit(compare, c_inputs, boxes)

if __name__ == "__main__":
    demo.launch(share="COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ, css=CSS)

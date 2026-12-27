"""Gradio demo: bilingual (Urdu-English) chat with the final model.

Run locally (CPU is fine for a 0.5B model):
    pip install gradio transformers torch
    MODEL_ID=<user>/qwen2.5-0.5b-urdu-cpt-sft python app/app.py
On Colab, add share=True (done automatically) to get a public link. The same file works as a
Hugging Face Space (SDK: gradio): set the MODEL_ID variable in the Space settings.
"""
import os
import threading

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("MODEL_ID", "Saadktk/qwen2.5-0.5b-urdu-cpt-sft")
SYSTEM_PROMPT = ("You are a helpful bilingual assistant. "
                 "Reply in the same language as the user: Urdu for Urdu messages, English for English messages.")

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
STOP = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]


def chat(message, history, temperature, max_new_tokens):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history:  # gradio messages: {"role", "content"}; content may be a list of parts in gradio 6
        c = turn["content"]
        if isinstance(c, list):
            c = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
        msgs.append({"role": turn["role"], "content": str(c)})
    msgs.append({"role": "user", "content": message})
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kw = dict(**ids, streamer=streamer, max_new_tokens=int(max_new_tokens), repetition_penalty=1.1,
              eos_token_id=STOP, pad_token_id=tok.pad_token_id or STOP[-1])
    if temperature > 0:
        kw.update(do_sample=True, temperature=float(temperature), top_p=0.9)
    else:
        kw.update(do_sample=False)
    threading.Thread(target=model.generate, kwargs=kw).start()
    out = ""
    for piece in streamer:
        out += piece
        yield out


CSS = """
.message-wrap .message, textarea { font-size: 16px; }
.message-wrap .message:has(:lang(ur)), [dir=rtl] { font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', serif; }
"""

demo = gr.ChatInterface(
    chat,
    title="اردو–English Bilingual Assistant (Qwen2.5-0.5B, CPT + SFT)",
    description=f"Model: `{MODEL_ID}`. Ask in Urdu or English; the assistant answers in the same language.",
    additional_inputs=[gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="temperature (0 = greedy)"),
                       gr.Slider(32, 1024, value=768, step=32, label="max new tokens")],
    examples=[["پاکستان کا سب سے بلند پہاڑ کون سا ہے؟", 0.0, 768],
              ["Explain photosynthesis in simple words.", 0.0, 768],
              ["اس جملے کا انگریزی میں ترجمہ کریں: علم حاصل کرنا ہر انسان کا حق ہے۔", 0.0, 128],
              ["Translate into Urdu: Cleanliness is half of faith.", 0.0, 128],
              ["صحت مند زندگی کے لیے پانچ مشورے دیں۔", 0.7, 768]],
)

if __name__ == "__main__":
    demo.launch(share="COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ, css=CSS)

"""Zip everything Colab needs into upload/UrduLLM.zip (code + prepared data, no raw corpora).

  python make_bundle.py
Then upload upload/UrduLLM.zip to the root of "My Drive"; the notebooks unzip it on first run.
"""
import os
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
INCLUDE_DIRS = ["src", "eval", "app", "notebooks", "data/cpt", "data/sft"]
INCLUDE_FILES = ["requirements.txt", "README.md", "make_bundle.py"]
SKIP = ("__pycache__", ".pyc")

REQUIRED = ["data/cpt/ur_train.bin", "data/cpt/en_train.bin", "data/cpt/ur_val.jsonl", "data/cpt/ur_test.jsonl",
            "data/cpt/en_val.jsonl", "data/cpt/en_test.jsonl", "data/sft/train.jsonl", "data/sft/val.jsonl",
            "eval/eval_prompts.jsonl"]


def main():
    missing = [p for p in REQUIRED if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        raise SystemExit("missing (run the data preparation first): " + ", ".join(missing))
    os.makedirs(os.path.join(ROOT, "upload"), exist_ok=True)
    out = os.path.join(ROOT, "upload", "UrduLLM.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in INCLUDE_FILES:
            z.write(os.path.join(ROOT, f), f"UrduLLM/{f}")
            n += 1
        for d in INCLUDE_DIRS:
            for dp, _, files in os.walk(os.path.join(ROOT, d)):
                for f in files:
                    if any(s in dp or f.endswith(s) for s in SKIP):
                        continue
                    full = os.path.join(dp, f)
                    z.write(full, "UrduLLM/" + os.path.relpath(full, ROOT).replace(os.sep, "/"))
                    n += 1
    print(f"wrote {out} ({n} files, {os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

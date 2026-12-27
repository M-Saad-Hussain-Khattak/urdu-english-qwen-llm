# ---- shared setup for every Kaggle kernel (inlined by kaggle/build_kernels.py) ----
import glob, os, shutil, subprocess, sys, time, zipfile
T0 = time.time()
def sh(cmd, env=None, check=True):
    print(f"\n$ {cmd}  [{(time.time()-T0)/60:.1f} min]", flush=True)
    r = subprocess.run(cmd, shell=True, env=env)
    if check and r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r.returncode
def bg(cmd, gpu, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    print(f"\n$ [gpu{gpu}] {cmd} > {log}", flush=True)
    return subprocess.Popen(f"{cmd} > {log} 2>&1", shell=True, env=env)
def wait_all(procs):
    codes = [p.wait() for p in procs]
    print("exit codes:", codes, flush=True)
    return codes
CODE = "/kaggle/temp/UrduLLM"
OUT = "/kaggle/working"
os.makedirs("/kaggle/temp", exist_ok=True)
src = glob.glob("/kaggle/input/**/UrduLLM.zip", recursive=True)
srcdir = [d for d in glob.glob("/kaggle/input/**/UrduLLM", recursive=True) if os.path.isdir(d)]
if not os.path.isdir(CODE):
    if srcdir:
        shutil.copytree(srcdir[0], CODE)
    else:
        zipfile.ZipFile(src[0]).extractall("/kaggle/temp")
os.chdir(CODE)
for d in ("runs", "results", "logs"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
    if not os.path.islink(d):
        shutil.rmtree(d, ignore_errors=True)
        os.symlink(f"{OUT}/{d}", d)
sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv")
sh("pip install -q " + " ".join(l.split(';')[0].strip() for l in open('requirements.txt')
                              if l.strip() and not l.startswith('#') and 'gradio' not in l))
sh("python -c \"import torch,transformers,peft,trl;print(torch.__version__,transformers.__version__,peft.__version__,trl.__version__,torch.cuda.device_count())\"")
# previous kernels' outputs (attached as kernel_sources) -> runs/, results/
sh("find /kaggle/input -maxdepth 4 -type d | head -40", check=False)
for root, dirs, _ in os.walk("/kaggle/input"):
    if "UrduLLM" in root or root.count(os.sep) > 7:
        dirs[:] = []
        continue
    for d in ("runs", "results"):
        if d in dirs:
            sh(f"cp -rn '{os.path.join(root, d)}/.' {OUT}/{d}/", check=False)
    dirs[:] = [x for x in dirs if x not in ("runs", "results")]
sh(f"ls {OUT}/runs {OUT}/results", check=False)
# ---- end setup ----

# Final model, part 2. GPU0: SFT from the 40M-token CPT model. GPU1 meanwhile: evaluations that do not need it.
# Then generation + judging of the two SFT models (base / Instruct results are unchanged and reused).
assert os.path.exists("runs/cpt_main/merged/model.safetensors") and os.path.exists("runs/sft_direct/merged/model.safetensors")
sh("rm -rf results/*", check=False)
os.makedirs("results/generations", exist_ok=True)
p0 = bg("python -m src.train_sft --model_path runs/cpt_main/merged --out_dir runs/sft_cpt", 0, "logs/sft_cpt.log")
p1 = bg("python -m src.generate --models sft_direct=runs/sft_direct/merged --out_dir results/generations && "
        "python -m src.eval_ppl --models cpt_main=runs/cpt_main/merged sft_direct=runs/sft_direct/merged --out results/ppl_c.json && "
        "python -m src.eval_benchmarks --models cpt_main=runs/cpt_main/merged sft_direct=runs/sft_direct/merged --n 1000 --out results/benchmarks_c.json && "
        "python -c \"from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-7B-Instruct')\"", 1, "logs/eval_gpu1.log")
wait_all([p0, p1])
sh("tail -6 logs/sft_cpt.log logs/eval_gpu1.log", check=False)
sh("rm -rf runs/sft_cpt/checkpoint-*", check=False)
sh("python -m src.merge_lora --base runs/cpt_main/merged --adapter runs/sft_cpt/final --out runs/sft_cpt/merged")
wait_all([bg("python -m src.generate --models cpt_sft=runs/sft_cpt/merged --out_dir results/generations", 0, "logs/gen.log"),
          bg("python -m src.eval_ppl --models cpt_sft=runs/sft_cpt/merged --out results/ppl_d.json", 1, "logs/ppl_d.log")])
sh("python -c \"from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-7B-Instruct')\"")  # once, avoids a download race
wait_all([bg("python -m src.judge absolute --gen_dir results/generations --models sft_direct cpt_sft "
             "--out results/judge_absolute_new.jsonl", 0, "logs/judge_abs.log"),
          bg("python -m src.judge pairwise --gen_dir results/generations --pair cpt_sft sft_direct "
             "--out results/judge_pairwise.jsonl", 1, "logs/judge_pair.log")])
sh("tail -3 logs/gen.log logs/ppl_d.log logs/judge_abs.log logs/judge_pair.log", check=False)
sh("rm -rf runs/cpt_main runs/sft_direct runs/cpt_main_cont", check=False)  # live in the urdullm-cpt2 output
print(f"total {(time.time()-T0)/60:.1f} min")

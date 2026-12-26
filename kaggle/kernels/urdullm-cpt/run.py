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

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

# Final model, part 1. GPU0: continue the 75% CPT run on 30M *unseen* tokens (10M -> 40M in total).
# GPU1: direct SFT of the base model on the revised SFT data (so CPT->SFT vs direct SFT stays a fair RQ2 comparison).
assert os.path.exists("runs/cpt_ur75/merged/model.safetensors"), "CPT kernel output missing"
p0 = bg("python -m src.train_cpt --base_model runs/cpt_ur75/merged --urdu_frac 0.75 --total_tokens 30000000 "
        "--offset_tokens 10000000 --out_dir runs/cpt_main_cont", 0, "logs/cpt_main_cont.log")
p1 = bg("python -m src.train_sft --model_path Qwen/Qwen2.5-0.5B --out_dir runs/sft_direct", 1, "logs/sft_direct.log")
wait_all([p0, p1])
sh("tail -5 logs/cpt_main_cont.log logs/sft_direct.log", check=False)
sh("rm -rf runs/cpt_main_cont/checkpoint-* runs/sft_direct/checkpoint-*", check=False)
sh("python -m src.merge_lora --base runs/cpt_ur75/merged --adapter runs/cpt_main_cont/final --out runs/cpt_main/merged")
sh("python -m src.merge_lora --base Qwen/Qwen2.5-0.5B --adapter runs/sft_direct/final --out runs/sft_direct/merged")
sh("rm -rf runs/cpt_ur50 runs/cpt_ur75 runs/cpt_ur90 runs/cpt_ur100 runs/sft_cpt results/*", check=False)
sh("du -sh runs/*", check=False)
print(f"total {(time.time()-T0)/60:.1f} min")

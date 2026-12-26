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

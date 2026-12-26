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

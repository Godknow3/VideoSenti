"""Run one stage, retain unmodified subprocess output, and verify saved files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"A": ("legacy",1), "B":("continuous",1), "C":("continuous",0), "D":("legacy",0)}
DEFAULTS = ["--seed","123","--split_seed","123","--eval_interval","20","--checkpoint_interval","100","--batch_size","8"]


def run_logged(command, log):
    log.parent.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    with log.open("a",encoding="utf8") as file:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), command, file=file,flush=True)
        with subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              encoding="utf8",errors="replace",env=dict(os.environ,PYTHONIOENCODING="utf8")) as proc:
            try:
                for line in proc.stdout:
                    print(line,end="",flush=True)
                    print(line,end="",file=file,flush=True)
            except BaseException:
                proc.terminate()
                raise
        print("Exit",proc.returncode,"elapsed_s",time.monotonic()-start,file=file)
        if proc.returncode:
            raise RuntimeError(f"Stopped. See {log}")


def weight_id(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify(folder, training):
    names = ["config.txt","evaluation.txt","temp_result.json"] if not training else [
        "model_seed_123.pkl","model_seed_123.json","latest.pt","best_record.txt","best_result.json",
        "training_monitor.json","samples.jsonl"]
    names += ["splits.json","model.txt","metrics.jsonl","timing.jsonl","evaluation.jsonl"]
    rows = {}
    for name in names:
        p = folder/name
        if not p.stat().st_size:
            raise IOError(f"Empty output {p}")
        rows[name] = dict(bytes=p.stat().st_size, sha256=weight_id(p))
    manifest = folder / "verified.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf8")) != rows:
            raise ValueError(f"Files changed since verification: {folder}")
        return
    (folder/"verified.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    print("Verified",folder,len(rows),flush=True)


def stage(root,data,name,device="cuda",steps=800):
    root, data = Path(root).resolve(), Path(data).resolve()
    folder = root / name
    log = root/"logs"/(name+".log")
    prefix = [sys.executable,"-B","-u"]
    if name == "audit":
        run_logged(prefix+["core/check_runtime.py","--data-path",str(data),"--device","cpu","--report",str(root/"audit.json")],log)
        return
    pilot = name in ("pilot", "gpu_pilot")
    group = "B" if pilot else name[0]
    mode, bspg = GROUPS[group]
    training = pilot or name in GROUPS
    args = ["--device",device,"--data_path",str(data),"--audio_context",mode,
            "--bspg_smoothing",str(bspg)] + DEFAULTS
    if training:
        steps = 3 if pilot else steps
        args += ["--steps",str(steps)]
        if pilot:
            args[args.index("--batch_size")+1] = "1"
        monitor_path = folder / "training_monitor.json"
        if monitor_path.is_file():
            monitor = json.loads(monitor_path.read_text(encoding="utf8"))
            done_step = monitor["history"][-1]["step"] if monitor.get("history") else 0
            if monitor.get("status") == "stopped" or (monitor.get("status") == "completed" and done_step >= steps):
                verify(folder, training)
                print("Stage already completed", folder, "at step", done_step, flush=True)
                return
        if (folder/"latest.pt").is_file():
            if (folder/"verified.json").exists():
                if any(root.glob(group + "_*/verified.json")):
                    raise ValueError("Use a new experiment root after independent evaluations")
                verify(folder, True)
                (folder/"verified.json").rename(folder/f"verified_step_{done_step}.json")
            args += ["--resume",str(folder/"latest.pt")]
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Incomplete run without checkpoint. Preserve {folder} and use a new experiment directory.")
        else:
            args += ["--run_dir",str(folder)]
    else:
        digest = weight_id(root/group/"model_seed_123.pkl")
        identity = folder/"weight.sha256"
        if (folder/"verified.json").is_file():
            if not identity.is_file() or identity.read_text().strip() != digest:
                raise ValueError(f"Evaluation belongs to a different or unknown checkpoint: {folder}")
            verify(folder, training)
            print("Stage already verified", folder, flush=True)
            return
        split = "test" if name.endswith("_test") else "val"
        scale = 24 if split=="test" else int(name.split("_s")[-1])
        args += ["--split",split,"--scale",str(scale),"--model_file",
                 str(root/group/"model_seed_123.pkl"),"--run_dir",str(folder)]
    run_logged(prefix+["core/main.py" if training else "core/main_eval.py"]+args,log)
    if not training:
        identity.write_text(digest, encoding="ascii")
    verify(folder,training)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name",choices=["audit","pilot","gpu_pilot","A","B","C","B_s1","B_s4","B_s24","A_test","B_test","C_test","D","D_test"])
    p.add_argument("--root",type=Path,default=ROOT/"experiments")
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--device",default="cuda",choices=["cpu","cuda"])
    a=p.parse_args()
    stage(a.root,a.data,a.name,a.device,a.steps)


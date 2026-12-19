"""Build the self-contained CPU notebook without embedding upstream files or weights."""
import json
from build_notebooks import ROOT, notebook, bundle

ref = ROOT/'experiments/real_t4/B_test'
reference = dict(test=json.loads((ref/'splits.json').read_text())['test'],
                 B=json.loads((ref/'evaluation.jsonl').read_text().splitlines()[0]))
assert len(set(reference['test']))==99
notebook('06_TSLNet_CPU.ipynb', [
    '# TSL-Net · ACM MM 2022 官方预训练权重推理复现\n选择 CPU，全部运行并授权 Google Drive。记录缺失特征，分别使用官方和课程评测器。成功后卸载 Drive 并释放本运行时。',
    """import os, shutil, subprocess, time, json
from pathlib import Path
from google.colab import drive, runtime
if shutil.which('nvidia-smi') and subprocess.run(['nvidia-smi','-L']).returncode==0:
    raise RuntimeError('Use CPU only')
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
ROOT=Path('/content/drive/MyDrive/VideoSenti')
RUNS=ROOT/'runs'
CACHE=ROOT/'dataset/tslnet'
assert (CACHE/'model_seed_123.pkl').stat().st_size==365393688
os.environ['CUDA_VISIBLE_DEVICES']=''
""" + bundle(),
    "reference="+repr(reference)+"""
OUT=EXP/('tslnet_cpu_'+time.strftime('%Y%m%d_%H%M%S',time.gmtime()))
OUT.mkdir(exist_ok=False)
(OUT/'reference.json').write_text(json.dumps(reference))
(OUT/'runner.zip').write_bytes(payload)
print('CPU only',OUT,flush=True)
with (OUT/'run.log').open('x') as f:
    cmd=[sys.executable,'-B','-u','tools/tslnet_cpu.py',str(CACHE),str(DATA),str(OUT)]
    with subprocess.Popen(cmd,cwd=CODE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            print(line,end='',file=f,flush=True)
        if proc.wait():
            raise RuntimeError('See run.log')
for name in ['common99','official','coverage','temp_result','source_manifest']:
    assert json.loads((OUT/(name+'.json')).read_text())
print('Verified',OUT,flush=True)
drive.flush_and_unmount()
runtime.unassign()
"""])


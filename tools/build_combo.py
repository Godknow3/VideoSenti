"""Build the CPU-only cached-response Colab replay."""
from build_notebooks import notebook, bundle

notebook('05_Combo_CPU.ipynb', [
    '# VideoSenti · 时长与边界评分组合验证\n仅读取上轮 120 份响应及验证标注，不加载权重。完成后释放本 CPU 运行时。',
    """import os, shutil, subprocess, time, csv
from pathlib import Path
from google.colab import drive, runtime
if shutil.which('nvidia-smi') and subprocess.run(['nvidia-smi','-L']).returncode==0:
    raise RuntimeError('Use a CPU runtime')
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
ROOT=Path('/content/drive/MyDrive/VideoSenti')
RUNS=ROOT/'runs'
assert (ROOT/'dataset/metadata/gt.json').is_file()
print('CPU only. Mounted', ROOT)
""" + bundle(),
    """OUT=EXP/('combo_val_'+time.strftime('%Y%m%d_%H%M%S',time.gmtime()))
OUT.mkdir(exist_ok=False)
CACHE=EXP/'rescore_val_20261217_144800/validation'
print('Response source',CACHE,'Output',OUT,flush=True)
shutil.copyfile(EXP/(CODE.name+'.zip'),OUT/'source.zip')
with (OUT/'run.log').open('x') as f:
    cmd=[sys.executable,'-B','-u','tools/combine.py',str(CACHE),str(ROOT/'dataset/metadata'),str(OUT/'validation')]
    with subprocess.Popen(cmd,cwd=CODE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            print(line,end='',file=f,flush=True)
        if proc.wait():
            raise RuntimeError('See run.log')
""",
    """table=OUT/'validation/comparison.csv'
assert len(list(csv.DictReader(table.open())))==15
print(table.read_text())
print('Verified combined results',OUT,flush=True)
drive.flush_and_unmount()
runtime.unassign()"""
])

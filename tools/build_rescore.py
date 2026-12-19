"""Generate only the standalone CPU validation notebook."""
import json
from build_notebooks import ROOT, bundle, notebook

mount = "".join(json.loads((ROOT/'01_Drive.ipynb').read_text(encoding='utf8'))['cells'][1]['source'])
notebook('04_Rescore_CPU.ipynb', [
    '# VideoSenti · 仅验证集评分对比\n请使用独立的 Colab CPU 运行时。运行全部并授权 Google Drive。自动核对 A、B、C 三组权重，不训练、不评测测试集。成功后自动卸载并释放本 CPU 会话。',
    """import os, shutil, subprocess
if shutil.which('nvidia-smi') and subprocess.run(['nvidia-smi','-L']).returncode == 0:
    raise RuntimeError('请换到 CPU 会话，避免占用 GPU')
os.environ['CUDA_VISIBLE_DEVICES']='-1'
""" + mount + "\n" + bundle(),
    """import time
OUT = EXP/('rescore_val_'+time.strftime('%Y%m%d_%H%M%S',time.gmtime()))
OUT.mkdir(exist_ok=False)
print('Output:',OUT,flush=True)
shutil.copyfile(EXP/(CODE.name+'.zip'),OUT/'source.zip')
execute('tools/prepare.py',PARTS,DATA,OUT)
with (OUT/'run.log').open('x') as log:
    cmd=[sys.executable,'-B','-u','tools/rescore.py',str(DATA),str(EXP),str(OUT/'validation')]
    with subprocess.Popen(cmd,cwd=CODE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            print(line,end='',file=log,flush=True)
        if proc.wait():
            raise RuntimeError('查看 run.log')
""",
    """import csv
table=OUT/'validation/comparison.csv'
print(table.read_text())
assert len(list(csv.DictReader(table.open())))==12
for group in 'ABC':
    folder=OUT/'validation'/group
    assert len(list(folder.glob('cas_*.npz')))==40 and (folder/'scores.json').is_file()
print('Verified CPU results',OUT, flush=True)
from google.colab import runtime
drive.flush_and_unmount()
runtime.unassign()"""
])

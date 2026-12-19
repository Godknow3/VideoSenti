"""Build standalone notebooks from the local, reviewed source files."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def notebook(name, cells):
    out=[]
    for i, s in enumerate(cells):
        markdown=s.startswith('# ')
        row=dict(cell_type='markdown' if markdown else 'code',metadata={},source=s.splitlines(True))
        if not markdown:
            compile(s, name+str(i), "exec")
            row.update(execution_count=None,outputs=[])
        out.append(row)
    meta=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python'))
    (ROOT/name).write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=meta,cells=out),
                                       ensure_ascii=False,indent=1),encoding='utf8')


def bundle():
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as z:
        for directory in ("core","tools","tests"):
            for f in sorted((ROOT/directory).rglob("*.py")):
                z.write(f,f.relative_to(ROOT))
        z.write(ROOT/'tools/demo.html','tools/demo.html')
        z.write(ROOT/'core/requirements.txt','core/requirements.txt')
    payload=buffer.getvalue()
    text=base64.b64encode(payload).decode()
    return """import base64,io,zipfile,hashlib,sys,os,importlib.util
payload=base64.b64decode('''\n""" + "\n".join(text[i:i+120] for i in range(0,len(text),120)) + """
''')
assert hashlib.sha256(payload).hexdigest()==""" + repr(hashlib.sha256(payload).hexdigest())+"""
WORK = Path('/content/VideoSenti')
DATA = WORK/'data'
CODE = WORK / ('source_'+hashlib.sha256(payload).hexdigest()[:12])
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    z.extractall(CODE)
os.chdir(CODE)
packages = WORK/'packages'
sys.path.insert(0,str(packages))
os.environ['PYTHONPATH']=str(packages)+os.pathsep+os.environ.get('PYTHONPATH','')
missing=[x for x in ['numpy','scipy','torch','pandas','joblib','matplotlib','requests'] if not importlib.util.find_spec(x)]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install','--target',str(packages),'--no-deps','--no-cache-dir',*missing])
print('Source',CODE, 'Missing packages installed:',missing)
EXP=RUNS/'experiments'
EXP.mkdir(parents=True,exist_ok=True)
(EXP/(CODE.name+'.zip')).write_bytes(payload)
def execute(script,*args):
    cmd=[sys.executable,'-u','-B',script,*map(str,args)]
    with subprocess.Popen(cmd,cwd=CODE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          encoding='utf8',errors='replace') as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
        ret=proc.wait()
        if ret:
            raise subprocess.CalledProcessError(ret,cmd)
def stage(name, steps=800, device='cuda'):
    execute('tools/experiment.py',name,'--data',DATA,'--root',EXP,'--steps',steps,'--device',device)
def plots():
    subprocess.run([sys.executable,'-B','-c','from tools.report import report;import sys;print(report(sys.argv[1],sys.argv[2]))',str(EXP),str(DATA)],cwd=CODE,check=True)
"""


def build(train_only=False):
    drive=json.loads((ROOT/'01_Drive.ipynb').read_text(encoding='utf8'))
    mount=''.join(drive['cells'][1]['source'])
    if not train_only:
        notebook('01_Prepare.ipynb',[
            '# VideoSenti · CPU 数据准备\n使用固定版本。会复用已校验的分卷，第一卷和不兼容的新版分开保存。',
            mount, (ROOT/'tools/dataset.py').read_text(encoding='utf8')+'\narchives = fetch_parts(PARTS)'])
    init=mount+'\n'+bundle()
    extract="""execute('tools/prepare.py',PARTS,DATA,EXP)
stage('audit',device='cpu')"""
    if not train_only:
        notebook('02_Audit.ipynb',[
            '# VideoSenti · CPU 数据核查\n确认三份分卷全部校验成功后运行。代码包内嵌在首个单元，不读取本机路径。',
            init,extract,
            '# 真实数据试跑\n确认核查日志没有错误后再执行。CPU 试跑单独保留，不能混入正式对比。',
            "stage('pilot',device='cpu')\nplots()"])
    notebook('03_Train.ipynb',[
        '# VideoSenti · 单卡实验\n按单元执行。先完成 CPU 数据核查。切换运行时后重新挂载网盘、恢复代码和数据。下方开关防止误点全部运行启动正式训练。',
        init,extract,
        """import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0))
stage('gpu_pilot')
print((EXP/'gpu_pilot/timing.jsonl').read_text())
print((EXP/'gpu_pilot/metrics.jsonl').read_text()[-2100:])""",
        '# 预算估算\n依据 T4 单卡试跑实测每步耗时与峰值显存核算正式训练（A/B/C 三组）总耗时与计算单元消耗，确认在可用额度内再执行下一单元。',
        """budget_ok = False
import json
sys.path.insert(0,str(CODE))
from tools.budget import estimate
steps = 0
units_per_hour = 0.0
available_units = 0.0
stats=[json.loads(x) for x in (EXP/'gpu_pilot/metrics.jsonl').read_text().splitlines()]
times=[x['value'] for x in stats if x['name']=='train/seconds']
pilot=json.loads((EXP/'gpu_pilot/timing.jsonl').read_text().splitlines()[-1])
splits=json.loads((EXP/'gpu_pilot/splits.json').read_text())
assert (EXP/'gpu_pilot/verified.json').is_file()
plan=estimate(steps,units_per_hour,available_units,times,pilot['elapsed_s'],
              pilot['peak_bytes'],len(splits['val']),len(splits['test']))
print(plan)
with (EXP/'budget.jsonl').open('a') as out:
    print(json.dumps(plan),file=out)
budget_ok=plan['fits']
assert budget_ok""",
        """assert budget_ok and steps == plan["steps"]
for group in ['A','B','C']:
    stage(group,steps)
    plots()
print((EXP/'results.csv').read_text(encoding='utf-8-sig'))""",
        """assert budget_ok and all((EXP/g/'verified.json').is_file() for g in 'ABC')
for name in ['B_s1','B_s4','B_s24']:
    stage(name)
plots()
print((EXP/'results.csv').read_text(encoding='utf-8-sig'))""",
        '# 最终测试\n仅在验证集对比与插值分析全部完成、方案冻结后单独执行一次本单元。',
        """frozen=False
assert frozen and budget_ok, "Freeze configuration before testing"
for g in ['A','B','C','B_s1','B_s4','B_s24']:
    assert (EXP/g/'verified.json').is_file(), g
    assert json.loads((EXP/g/'splits.json').read_text()) == splits, g
for group in ['A_test','B_test','C_test']:
    stage(group)
plots()
print((EXP/'results.csv').read_text(encoding='utf-8-sig'))""",
        '# 结束当前运行时\n核验所有实验组 verified.json 与 results.csv 均已落盘至网盘后，刷新卸载网盘并主动释放 GPU 运行时。',
        """expected = ['gpu_pilot','A','B','C','B_s1','B_s4','B_s24','A_test','B_test','C_test']
missing_verified = [g for g in expected if not (EXP/g/'verified.json').is_file()]
assert not missing_verified and (EXP/'results.csv').is_file(), f'Unverified stages: {missing_verified}'
print('All stages verified on Drive:', expected)
from google.colab import runtime
drive.flush_and_unmount()
runtime.unassign()"""])


if __name__=="__main__":
    import sys
    build(train_only="--train-only" in sys.argv)


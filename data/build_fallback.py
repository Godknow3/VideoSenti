from pathlib import Path
import json
import sys
sys.path.insert(0,'tools')
from build_notebooks import notebook, bundle
# 复用已有笔记本的网盘挂载步骤，再嵌入当前版本的代码包。
mount=''.join(json.loads(Path('01_Drive.ipynb').read_text(encoding='utf8'))['cells'][1]['source'])
init=mount+'\n'+bundle()
notebook('data/07_Ablation_T4.ipynb',[
'# VideoSenti · 循环取邻，关闭局部平滑\n使用 T4，原数据划分、种子 123 和 800 步训练设置。按验证集平均 mAP 选模，完成后评测测试集。',
"""import torch
assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
print(torch.cuda.get_device_name())
"""+init,
"""import json
from tools.experiment import stage as run_stage
out=EXP/'ablation_legacy_no_smoothing'
execute('tools/prepare.py',PARTS,DATA,out)
sys.path.insert(0,str(CODE/'core'))
from main import split_ids
assert split_ids(DATA,123)==json.loads((EXP/'B/splits.json').read_text())
stage_args=['--data',DATA,'--root',out,'--device','cuda','--steps',800]
execute('tools/experiment.py','D',*stage_args)
assert json.loads((out/'D/training_monitor.json').read_text())['history'][-1]['step']==800
execute('tools/experiment.py','D_test',*stage_args)
print((out/'D/model_seed_123.json').read_text(), (out/'D_test/evaluation.jsonl').read_text())
print(out)
""".replace('from tools.experiment import stage as run_stage\n','')])
notebook('data/08_Sensitivity_CPU.ipynb',[
'# VideoSenti · 时长与 NMS 阈值实验\n使用 Colab CPU，读取连续取邻且开启平滑的第 600 步模型已保存的 40 条验证响应。',
"""import torch,time
assert not torch.cuda.is_available()
"""+init,
"""out=EXP/('sensitivity_'+time.strftime('%Y%m%d_%H%M%S'))
execute('-m','tools.sensitivity','--data',PARTS/'metadata','--reference',EXP/'B',
        '--cache',EXP/'rescore_val_20261217_144800/validation/B','--output',out)
print((out/'sensitivity.csv').read_text())
print(out)"""])

"""Cloud-only TSL-Net inference. Preserve upstream files and log CPU adaptations."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

REV = 'ed5158d576b9f8ae68ad306adcf8378d0db9c217'
WEIGHT = 'a555f9673f14acf6ce6476c0937c29d206321879d9dbcf416316e1886bd05bfc'
BLOBS = {
  "main_eval.py": "10ecb7ca22afc54c15ffb79513e99e626b3f4dd0",
  "dataset/VideoSenti/gt.json": "bbcb785db1e3ea210b09fbdf8ed4ab9e28117eb2",
  "utils.py": "f3d2938c7e1a9c68327a9b0825ef61a02fad4f42",
  "config.py": "59a7d05d395dfe5ef778d5583d17235d82d290f9",
  "model_tsl.py": "5a200f6eb97440bf511bfff68650b09e37cb256f",
  "eval/utils_eval.py": "317f5868c59e97366ba177cd814cf6a47e45b74a",
  "test_all.py": "481b4ddde661fbfd79cc7d710581012f5ac7b2ef",
  "senti_features.py": "fe4d74d85d16090642f4245c50dbea105df09471",
  "eval/eval_detection.py": "333b966f30b6371e1484dcbeac2b691e68ed7982",
  "LICENSE": "62c0d2814b63cacd82f20509361f2d30103ea923",
  "options.py": "97e949f5eb014b38cca674fa1aaabc64cdf548bd"
}
MISSING = '371_CMU_MOSEI_36o2cux9kfQ'


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')


def source(cache, work, out):
    import requests
    edits = {
        'model_tsl.py': [('import torchvision', '')],
        'senti_features.py': [('from natsort import natsorted', '')],
        'test_all.py': [('from train import *', ''), ('.cuda()', '.cpu()')],
        'eval/eval_detection.py': [('astype(np.float)', 'astype(float)'),
                                   ('n_jobs=len(self.activity_index)', 'n_jobs=1')],
    }
    for name, sha in BLOBS.items():
        path = cache / REV / name
        if not path.exists():
            url = f'https://raw.githubusercontent.com/nku-zhichengzhang/TSL300/{REV}/{name}'
            for attempt in range(3):
                try:
                    r = requests.get(url, timeout=40)
                    r.raise_for_status()
                    raw = r.content
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(2)
        else:
            raw = path.read_bytes()
        if hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() != sha:
            raise ValueError('Source integrity: ' + name)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        dst = work / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        code = raw.decode()
        for old, new in edits.get(name, []):
            if old not in code:
                raise ValueError(old)
            code = code.replace(old, new)
        dst.write_text(code, encoding='utf8')
    (work / 'eval/__init__.py').touch()
    save(out / 'source_manifest.json', dict(commit=REV, blobs=BLOBS, cpu_edits=edits, weight=WEIGHT))
    return work / 'dataset/VideoSenti/gt.json'


def intervals(path):
    db = json.loads(path.read_text())['database']
    return {k: sorted((a['label'], *map(float, a['segment'])) for a in v['annotations'])
            for k, v in db.items() if v['subset'] == 'test'}


def run(cache, data, out):
    import numpy as np
    import torch
    import pandas as pd
    from collections import defaultdict
    from prepare import prepare
    start = time.monotonic()
    work = Path('/content/VideoSenti/tslnet') / out.name
    work.mkdir(parents=True)
    gt = source(cache, work, out)
    sys.path.insert(0, str(work))
    from config import Config
    from model_tsl import Model
    from senti_features import SentiFeature
    from test_all import test
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    torch.manual_seed(123)
    np.random.seed(123)
    weight = work / 'model_seed_123.pkl'
    shutil.copyfile(cache / weight.name, weight)
    with weight.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != WEIGHT:
            raise ValueError('Unexpected checkpoint')
    cfg = Config(SimpleNamespace(data_path=str(data), output_path=str(out), model_path=str(work),
        log_path=str(out), model_file=str(weight), seed=123, lr='[0.00001]*2000',
        batch_size=16, modal='all', num_workers=0, lambdas='[2,1,0.5,1]', r_act=8, class_th=0.5))
    cfg.gt_path = str(gt)
    net = Model(cfg.len_feature, cfg.num_classes, cfg.r_act)
    net.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
    net.eval()
    env = dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__,
               threads=torch.get_num_threads(), device='cpu', parameters=sum(p.numel() for p in net.parameters()))
    print('Strict checkpoint load OK', env)
    save(out / 'environment.json', env)
    (out / 'config.txt').write_text(str(cfg))
    prepare(cache.parent, data, out)
    ids = json.loads((out / 'reference.json').read_text())['test']
    truth = intervals(gt)
    current = intervals(data / 'gt.json')
    full = (data / 'split_test.txt').read_text().splitlines()
    available = [v for v in full if all((data/'features/test'/m/(v+'.npy')).is_file()
                                       for m in ('rgb','logmfcc'))]
    audit = dict(full=full, available=available, common=ids, missing=sorted(set(full)-set(available)),
                 gt_count=sum(map(len, truth.values())), same_annotations=truth==current)
    save(out / 'coverage.json', audit)
    print('Videos', len(available), '/', len(full), 'missing', audit['missing'], 'GT', audit['gt_count'])
    if (set(full)!=set(truth) or truth!=current or len(ids)!=99 or set(full)-set(ids)!={MISSING}
            or truth[MISSING] or not set(ids).issubset(available) or audit['gt_count']!=584):
        raise ValueError('Split/annotation mismatch, inspect coverage.json')
    class TestSet(SentiFeature):
        def __getitem__(self, i):
            x, n, indices = self.get_data(i)
            label, _ = self.get_label(i, n, indices)
            if i % 5 == 0:
                print(i+1, self.vid_list[i], [list(t.shape) for t in x], round(time.monotonic()-start, 1))
            return i, x, label, 0, 0, self.vid_list[i], n, 0
    ds = TestSet(str(data), 'test', cfg.modal, cfg.feature_fps, -1, 'random', supervision='video')
    ds.vid_list = available
    info = defaultdict(list)
    test(net, cfg, SimpleNamespace(log_value=lambda *a: None),
         torch.utils.data.DataLoader(ds, batch_size=1, num_workers=0), info, 0)
    save(out/'official.json', {k:float(v[0]) for k,v in info.items()})
    print('Official evaluator', (out/'official.json').read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from core.eval.eval_detection import ANETdetection
    pred = out / 'temp_result.json'
    results = json.loads(pred.read_text())['results']
    if set(results)!=set(available):
        raise ValueError('Incomplete predictions')
    thresholds = np.linspace(.1,.3,5)
    ev = ANETdetection(str(data/'gt.json'), str(pred), subset='test', video_ids=ids,
                       tiou_thresholds=thresholds, check_status=False)
    ap, avg, (_, _, rc, f2) = ev.evaluate()
    ref = json.loads((out/'reference.json').read_text())['B']
    summary = dict(tiou=thresholds.tolist(), mAP=ap.tolist(), mean_mAP=float(avg),
                   recall=rc.tolist(), F2=f2.tolist(), delta_vs_B_pp=100*(float(avg)-ref['mean_mAP']),
                   seconds=time.monotonic()-start, predictions=sum(len(results[k]) for k in ids))
    save(out/'common99.json', summary)
    print('VideoSenti evaluator', summary)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))


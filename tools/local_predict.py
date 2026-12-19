"""用本地特征按连续取邻配置生成基线候选片段，无需标注和测试集预测结果。"""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from local_features import state, WEIGHTS, torch, np
from rescore import Model, proposals


@torch.no_grad()
def predict(folder):
    torch.set_num_threads(min(6, torch.get_num_threads()))
    with np.load(folder / 'features.npz', allow_pickle=False) as features:
        inputs = [
            torch.from_numpy(v).float().unsqueeze(0)
            for v in (features['rgb'], (features['audio'] + 50) / 80, features['face'])
        ]
        fps, seconds, face_hits = (
            float(features['fps']), float(features['seconds']), int(features['face_hits'])
        )
    num_steps = inputs[0].shape[1]
    if not all(torch.isfinite(v).all() for v in inputs):
        raise ValueError('特征存在无效数值')

    model = Model(1024, 2, 8)
    model.cls_module.audio_context = 'continuous'
    model.load_state_dict(state('model_seed_123.pkl'), strict=True)
    model.eval()
    score, signal, _, _ = model(inputs)
    score, signal = score[0].numpy(), signal[0].numpy()
    if not np.isfinite(signal).all() or not np.isfinite(score).all():
        raise ValueError('模型输出存在无效数值')
    np.savez(folder / 'response.npz', score=score, signal=signal)

    config = SimpleNamespace(
        class_thresh=.5, scale=24, act_thresh_cas=np.arange(0, .25, .025),
        act_thresh_agnostic=np.arange(.4, .75, .025)
    )
    rows = proposals(config, score, signal, fps, num_steps)['baseline']
    items = []
    for row in sorted(rows, key=lambda x: -x['score']):
        start_s, end_s = row['segment']
        start_s, end_s = max(0., float(start_s)), min(seconds, float(end_s))
        if end_s > start_s:
            items.append(dict(
                label=row['label'], score=float(row['score']),
                segment=[start_s, end_s], rank=len(items) + 1
            ))
    result = dict(
        video=folder.name, items=items, proposals=len(items), seconds=seconds, fps=fps,
        steps=num_steps, face_hits=face_hits, video_scores=score.tolist(), weights=WEIGHTS,
        frontend='experimental-i3d-logmel-haar-bs32-v1', model='B / continuous / baseline'
    )
    (folder / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    return result


if __name__=='__main__':
    r=predict(Path(sys.argv[1]))
    print(r['video_scores'],r['proposals'],r['items'][:2])


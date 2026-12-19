"""Replay B's baseline proposal pipeline without reading labels or test predictions."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from local_features import state, WEIGHTS, torch, np
from rescore import Model, proposals


@torch.no_grad()
def predict(folder):
    torch.set_num_threads(min(6,torch.get_num_threads()))
    with np.load(folder/'features.npz',allow_pickle=False) as f:
        x=[torch.from_numpy(v).float().unsqueeze(0) for v in
           (f['rgb'],(f['audio']+50)/80,f['face'])]
        fps,seconds,hits=float(f['fps']),float(f['seconds']),int(f['face_hits'])
    n=x[0].shape[1]
    if not all(torch.isfinite(v).all() for v in x):
        raise ValueError('特征存在无效数值')
    net=Model(1024,2,8)
    net.cls_module.audio_context='continuous'
    net.load_state_dict(state('model_seed_123.pkl'),strict=True)
    net.eval()
    score,signal,_,_=net(x)
    score,signal=score[0].numpy(),signal[0].numpy()
    if not np.isfinite(signal).all() or not np.isfinite(score).all():
        raise ValueError('模型输出存在无效数值')
    np.savez(folder/'response.npz',score=score,signal=signal)
    cfg=SimpleNamespace(class_thresh=.5,scale=24,act_thresh_cas=np.arange(0,.25,.025),
                        act_thresh_agnostic=np.arange(.4,.75,.025))
    rows=proposals(cfg,score,signal,fps,n)['baseline']
    items=[]
    for row in sorted(rows,key=lambda x:-x['score']):
        a,b=row['segment']
        a,b=max(0.,float(a)),min(seconds,float(b))
        if b>a:
            items.append(dict(label=row['label'],score=float(row['score']),segment=[a,b],rank=len(items)+1))
    result=dict(video=folder.name,items=items,proposals=len(items),seconds=seconds,fps=fps,
                steps=n,face_hits=hits,video_scores=score.tolist(),weights=WEIGHTS,
                frontend='experimental-i3d-logmel-haar-bs32-v1',model='B / continuous / baseline')
    (folder/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    return result


if __name__=='__main__':
    r=predict(Path(sys.argv[1]))
    print(r['video_scores'],r['proposals'],r['items'][:2])


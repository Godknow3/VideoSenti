"""在验证集上逐项调整阈值。在项目根目录运行 python -m tools.sensitivity。"""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tools import rescore as rs
from main import split_ids

NMS = (.3, .4, .5, .6, .7)
DURATIONS = (5, 10, 15, 20, 25, 30)


def suppress(groups, threshold):
    return rs.utils.result2json([row for items in groups.values()
                                for row in rs.utils.nms(items, thresh=threshold)])


def coverage(predictions, db):
    lengths, covered, total = [], [0, 0], [0, 0]
    for vid, rows in predictions.items():
        top = sorted(rows, key=lambda x: -x["score"])[:10]
        lengths.extend(x["segment"][1]-x["segment"][0] for x in top)
        for gt in db[vid]["annotations"]:
            gt_start, gt_end = map(float, gt["segment"])
            group = int(gt_end-gt_start >= 5)
            total[group] += 1
            for row in top:
                pred_start, pred_end = row["segment"]
                overlap = max(0., min(pred_end,gt_end)-max(pred_start,gt_start))
                if row["label"] == gt["label"] and overlap/(gt_end-gt_start+pred_end-pred_start-overlap) >= .2:
                    covered[group] += 1
                    break
    if total != [79,136]:
        raise ValueError(total)
    return [sum(map(len,predictions.values())), float(np.median(lengths)), *covered, sum(covered)]


def run(data, reference, weights, output, cache):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    split = rs.read(reference/"splits.json")
    ids = split["val"]
    meta = rs.read(reference/"model_seed_123.json")
    assert len(ids) == 40 and meta["step"] == 600 and meta["audio_context"] == "continuous"
    manifest = rs.read(reference/"verified.json")
    sha = manifest["model_seed_123.pkl"]["sha256"]
    assert sha == "3e6874d1ea339773734fe78351aa83ff889a2d3ee92ed8c120938ffac8af2273"
    assert rs.weight_id(reference/"splits.json") == manifest["splits.json"]["sha256"]
    assert rs.weight_id(data/"gt.json") == "762afd8f56af4b0ac536d4338ee26986ba6d21f5c3673f9036777ec67ff77a6e"
    db = rs.read(data/"gt.json")["database"]
    cfg = rs.Config(SimpleNamespace(lr=1e-5, steps=800, data_path=str(data), output_path=output,
        batch_size=1, num_workers=0, lambdas=[2,1,.5,1], bspg_smoothing=True,
        early_stop_start=0, r_act=8, class_th=.5, scale=24, audio_context="continuous",
        split_seed=123, split="val", model_file=weights, seed=123))
    output.mkdir(parents=True, exist_ok=False)
    if cache is None:
        assert split_ids(data,123) == split and rs.weight_id(weights) == sha
        rs.utils.set_seed(cfg.seed)
        net = rs.Model(cfg.len_feature, cfg.num_classes, cfg.r_act)
        net.cls_module.audio_context = "continuous"
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        net.eval()
        fps = rs.read(data/"fps_dict.json")
        cache = output/"responses"
        cache.mkdir()
        rs.write(cache/"protocol.json",dict(validation_ids=ids,weights=manifest[weights.name],replay=False))
        loader = rs.DataLoader(rs.dataset(cfg, "val", ids), batch_size=1, num_workers=0)
        with torch.no_grad():
            for i, (_, features, _, _, _, names, lengths, _) in enumerate(loader):
                assert names[0] == ids[i]
                score, signal, _, _ = net(features)
                np.savez_compressed(cache/f"cas_{i:03d}.npz", video=ids[i],score=score[0].numpy(),
                                    signal=signal[0].numpy(),fps=fps[ids[i]],n=int(lengths[0]))
                if (i+1)%5 == 0:
                    print("Inference", i+1, "/ 40",flush=True)
        del net
    protocol = rs.read(cache/"protocol.json")
    assert protocol["validation_ids"] == ids and protocol["weights"]["sha256"] == sha and not protocol["replay"]
    rs.write(output/"protocol.json",dict(validation_ids=ids,weights_sha256=sha,source=str(cache),
             duration_seconds=DURATIONS, duration_coefficient=.1, nms=NMS, scale=24,
             class_threshold=.5, top_k=10, coverage_tiou=.2, torch_version=str(torch.__version__)))
    predictions = {level:{} for level in NMS}
    for i,vid in enumerate(ids):
        with np.load(cache/f"cas_{i:03d}.npz",allow_pickle=False) as f:
            assert f["video"].item() == vid
            assert np.isfinite(f["signal"]).all() and np.isfinite(f["score"]).all()
            groups = rs.proposal_buckets(cfg,f["score"],f["signal"],f["fps"].item(),f["n"].item())["baseline"]
        for level in NMS:
            predictions[level][vid] = suppress(groups,level)
    with (output/"sensitivity.csv").open("x",newline="",encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["nms","duration_seconds","mean_mAP","mAP10","mAP15","mAP20","mAP25","mAP30",
                         "candidates","median_seconds","short_hits","long_hits","total_hits"])
        def record(level,seconds,rows):
            name = f"nms_{level:.1f}_duration_{seconds or 'off'}"
            scores = rs.evaluate(output/(name+".json"),rows,data,ids)
            metrics = coverage(rows,db)
            writer.writerow([level,seconds,*scores,*metrics])
            stream.flush()
            print(name, round(scores[0]*100,5),metrics,flush=True)
            return scores[0]
        baseline = predictions[.5]
        ref = record(.5,None,baseline)
        if abs(ref-meta["validation_map"]) > .001:
            raise ValueError("Check reference predictions")
        for level in NMS:
            if level != .5:
                record(level,None,predictions[level])
        for seconds in DURATIONS:
            record(.5,seconds,{v:rs.duration(rows,seconds) for v,rows in baseline.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--reference",type=Path,default=Path("experiments/real_t4/B"))
    parser.add_argument("--weights",type=Path,default=Path("weights/model_seed_123.pkl"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cache",type=Path)
    run(**vars(parser.parse_args()))

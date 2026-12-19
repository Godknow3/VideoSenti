"""Replay cached validation responses, without importing weights or fitting scores."""
import csv
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.rescore import duration, evaluate, proposals, read, write


def combo(score, signal, fps, n):
    cfg = SimpleNamespace(class_thresh=.5, scale=24,
        act_thresh_cas=np.arange(0, .25, .025), act_thresh_agnostic=np.arange(.4, .75, .025))
    rows = proposals(cfg, score, signal, fps, n)
    rows["combined"] = duration(rows["boundary"])
    return rows


def run(cache, metadata, out):
    out.mkdir(exist_ok=False)
    ids = read(cache/"A/protocol.json")["validation_ids"]
    if len(ids) != 40 or len(set(ids)) != 40:
        raise ValueError("Expected 40 unique validation IDs")
    gt = hashlib.sha256((metadata/"gt.json").read_bytes()).hexdigest()
    if gt != "762afd8f56af4b0ac536d4338ee26986ba6d21f5c3673f9036777ec67ff77a6e":
        raise ValueError("Different ground truth")
    with (out/"comparison.csv").open("x", newline="", encoding="utf8") as f:
        table = csv.writer(f)
        table.writerow(["group","method","mean_mAP","mAP10","mAP15","mAP20","mAP25","mAP30"])
        for g in "ABC":
            src, target = cache/g, out/g
            target.mkdir()
            info = read(src/"protocol.json")
            if info["validation_ids"] != ids or info["group"] != g or info["replay"]:
                raise ValueError("Wrong protocol")
            reference = read(src/"scores.json")["scores"]
            previous = read(src/"boundary.json")["results"]
            results, hashes = {}, {}
            for i, vid in enumerate(ids):
                path = src/f"cas_{i:03d}.npz"
                payload = path.read_bytes()
                hashes[path.name] = hashlib.sha256(payload).hexdigest()
                import io
                with np.load(io.BytesIO(payload), allow_pickle=False) as z:
                    if z["video"].item() != vid:
                        raise ValueError(f"Unexpected ID for {path}")
                    rows = combo(z["score"], z["signal"], z["fps"].item(), z["n"].item())
                if rows["boundary"] != previous[vid]:
                    raise ValueError(f"Boundary predictions differ for {vid}")
                for k, preds in rows.items():
                    results.setdefault(k, {})[vid] = preds
                if (i+1) % 10 == 0:
                    print(g, i+1, "/ 40 response files verified", flush=True)
            scores = {k:evaluate(target/(k+".json"), p, metadata, ids) for k,p in results.items()}
            for k in ("baseline","duration","raw","boundary"):
                np.testing.assert_allclose(scores[k], reference[k], rtol=0, atol=1e-10)
            write(target/"protocol.json", dict(original=info, hashes=hashes, gt=gt, source=str(src)))
            write(target/"scores.json", scores)
            table.writerows([[g,k,*v] for k,v in scores.items()])
            f.flush()
            print(g, "verified", {k: round(v[0]*100,5) for k,v in scores.items()},flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))


"""Check boundaries on video 283 with fixed weights and one input changed at a time.

Run from the project root with the local PyTorch environment:
    python -B tools/check_case283.py
Uses the demo features and the saved local extraction in local_runs/check283.
"""
import json
from pathlib import Path

import numpy as np
import torch

from serve_demo import InferenceEngine, align_modalities, decode_proposals


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"


def tiou(interval, candidate):
    a, b = map(float, interval)
    c, d = candidate
    return max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))


@torch.no_grad()
def run(engine, inputs, fps, annotations):
    rgb, audio, face, steps = align_modalities(*inputs)
    tensors = [torch.from_numpy(x).unsqueeze(0) for x in (rgb, audio, face)]
    scores, response, _, _ = engine.net(tensors)
    rows, video_scores, _ = decode_proposals(scores, response, fps, steps)
    top = [dict(r, rank=i) for i, r in enumerate(rows[:10], 1)]
    matches = []
    for gt in annotations:
        same = [r for r in top if r["label"] == gt["label"]]
        best = max(same, key=lambda r: tiou(gt["segment"], r["segment"]), default=None)
        value = tiou(gt["segment"], best["segment"]) if best else 0.0
        matches.append(dict(annotation=gt, detection=best, tiou=value))
    return dict(steps=steps, video_scores=video_scores.tolist(), candidates=len(rows),
                top10=top, matches=matches, mean_best_tiou=float(np.mean([m["tiou"] for m in matches])),
                positive_response=response[0, :, 1].tolist())


def main():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    reference = json.loads((EVIDENCE / "local_283.json").read_text(encoding="utf8"))
    name = reference["source"]
    engine = InferenceEngine(ROOT / "demo_assets/B/model_seed_123.pkl", ROOT / "demo_assets/data", "cpu")
    expected = (ROOT / "experiments/real_t4/B_test/weight.sha256").read_text().strip()
    assert engine.weight_sha256 == expected
    fps = engine.fps_dict[name]
    annotations = engine.gt_db[name]["annotations"]
    assert annotations == [m["annotation"] for m in reference["comparison"]]
    feature_dir = engine.data_dir / "features/test"
    saved = [np.load(feature_dir / k / (name + ".npy"), allow_pickle=False)
             for k in ("rgb", "logmfcc", "img")]
    with np.load(ROOT / "local_runs/check283/features.npz", allow_pickle=False) as data:
        assert float(data["fps"]) == fps
        local = [data["rgb"], data["audio"].reshape(-1, 60), data["face"]]
        missing = np.flatnonzero(~local[2].any(axis=1))
        assert len(missing) == len(local[2]) - int(data["face_hits"])
    length = min(align_modalities(*seq)[-1] for seq in (saved, local))
    results = {}
    for label, switched in [("archived", ()), ("rgb", (0,)), ("audio", (1,)),
                            ("face", (2,)), ("all", (0, 1, 2)), ("local", (0, 1, 2))]:
        seq = [local[i] if i in switched else saved[i] for i in range(3)]
        if label != "local":
            seq = [arr[:length * width] for arr, width in zip(seq, (1, 32, 1))]
        out = run(engine, seq, fps, annotations)
        if label in ("archived", "local"):
            for match, previous in zip(out["matches"], reference["comparison"]):
                pred = previous[label]["prediction"]
                assert pred["rank"] == match["detection"]["rank"]
                np.testing.assert_allclose(pred["segment"], match["detection"]["segment"], atol=1e-4)
                np.testing.assert_allclose(previous[label]["tiou"], match["tiou"], atol=1e-5)
        results[label] = out
        last = out["matches"][-1]
        print(label, out["steps"], out["candidates"], round(out["mean_best_tiou"], 4),
              last["detection"]["segment"], round(last["tiou"], 4))
    report = dict(video=name, fps=fps, weight_sha256=expected, device="cpu", common_steps=length,
                  raw_shapes=[a.shape for a in saved], local_missing_face_steps=missing.tolist(),
                  class_threshold=0.5, nms_threshold=0.5, scale=24, duration_penalty=False,
                  score_order=["n", "p"], runs=results)
    (EVIDENCE / "case_283_inputs.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False, default=float) + "\n",
        encoding="utf8")


if __name__ == "__main__":
    main()

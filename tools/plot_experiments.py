"""Build the VideoSenti paper figures from saved logs and validation predictions.

From the project root:
    python -B tools/plot_experiments.py
Use --output to send the PNGs to another folder, or --dpi 110 for a quick preview.
No training or Internet connection is needed.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments"
EVIDENCE = ROOT / "evidence"
SWEEP = RESULTS / "rtx4060/sensitivity"
DEFAULT_OUT = ROOT.parent / "wenben/VideoSenti配图"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def log_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def style():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    names = ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"]
    family = next((f for f in names if f in fonts), None)
    if family is None:
        raise RuntimeError("Choose a Chinese font available to Matplotlib in style().")
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", family],
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titlepad": 9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.45,
            "grid.linewidth": 0.7,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.65,
            "legend.fontsize": 9.5,
            "legend.framealpha": 0.96,
            "legend.fancybox": False,
            "legend.edgecolor": ".82",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
        }
    )


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.85), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.07, h_pad=0.07, wspace=0.045)
    return fig, axes


def training():
    fig, (loss_ax, val_ax) = panels()
    demo = RESULTS / "real_t4/B"
    extra = RESULTS / "rtx4060/resumed/D"
    loss = [
        r for r in log_rows(demo / "metrics.jsonl") if r["name"] == "loss/loss_total"
    ]
    steps = np.arange(1, 801)
    np.testing.assert_array_equal([r["step"] for r in loss], steps)
    values = np.array([r["value"] for r in loss])
    loss_ax.plot(steps, values, lw=0.65, color="C0", alpha=0.36, label="每步损失")
    loss_ax.plot(
        steps[19::20],
        values.reshape(-1, 20).mean(axis=1),
        color="C1",
        lw=2.1,
        label="每 20 步均值",
    )
    loss_ax.set(title="(a) 连续取邻、开启平滑", ylabel="训练总损失")
    loss_ax.legend(loc="upper right")
    for path, label, fmt in [
        (demo, "连续取邻、开启平滑", "o-"),
        (extra, "循环取邻、关闭平滑", "s--"),
    ]:
        val = list(log_rows(path / "evaluation.jsonl"))
        x = np.array([row["step"] for row in val])
        y = 100 * np.array([row["mean_mAP"] for row in val])
        np.testing.assert_array_equal(x, steps[19::20])
        i = y.argmax()
        meta = read_json(path / "model_seed_123.json")
        assert x[i] == meta["step"] and np.isclose(y[i], 100 * meta["validation_map"])
        val_ax.plot(x, y, fmt, ms=3.6, lw=1.45, label=label)
        val_ax.annotate(
            f"{x[i]} 步  {y[i]:.3f}%",
            (x[i], y[i]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
        )
    val_ax.set(title="(b) 验证集定位精度", ylabel="平均 mAP（%）", ylim=(0, 13.1))
    val_ax.legend(loc="lower right")
    for ax in (loss_ax, val_ax):
        ax.set(xlim=(0, 820), xticks=np.arange(0, 801, 100), xlabel="参数更新步数")
    return fig


def sensitivity(rows):
    fig, axes = panels()
    for ax, field, xlabel, title, fmt, color in [
        (
            axes[0],
            "duration_seconds",
            "时长惩罚阈值（秒）",
            "(a) 固定 NMS 阈值为 0.5",
            "o-",
            "C0",
        ),
        (axes[1], "nms", "NMS 阈值", "(b) 关闭时长惩罚", "s-", "C1"),
    ]:
        series = [
            r
            for r in rows
            if bool(r["duration_seconds"]) == (field == "duration_seconds")
        ]
        series.sort(key=lambda r: float(r[field]))
        x = np.array([float(r[field]) for r in series])
        y = 100 * np.array([float(r["mean_mAP"]) for r in series])
        ax.plot(x, y, fmt, ms=6, color=color)
        peak = y.argmax()
        ax.annotate(
            f"{y[peak]:.3f}%",
            (x[peak], y[peak]),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=11,
        )
        ax.set(title=title, xticks=x, xlabel=xlabel, ylabel="验证集平均 mAP（%）")
        ax.set_ylim(y.min() - 0.09, y.max() + 0.125)
        ax.margins(x=0.085)
    return fig


def match_ranks():
    """First matching rank per annotation at tIoU >= .20, with both classes ranked together."""
    ids = read_json(RESULTS / "real_t4/B/splits.json")["val"]
    protocol = read_json(SWEEP / "protocol.json")
    assert (
        len(ids) == 40
        and ids == protocol["validation_ids"]
        and protocol["coverage_tiou"] == 0.2
    )
    gt = read_json(ROOT / "data/gt.json")["database"]
    preds = [
        read_json(SWEEP / f"nms_0.5_duration_{name}.json")["results"]
        for name in ("off", "15")
    ]
    assert all(set(p) == set(ids) for p in preds)
    records = []
    for vid in ids:
        old, new = preds[0][vid], preds[1][vid]
        assert len(old) == len(new)
        assert all(
            a["label"] == b["label"] and a["segment"] == b["segment"]
            for a, b in zip(old, new)
        )
        ranked = [sorted(group, key=lambda row: -row["score"]) for group in (old, new)]
        for i, target in enumerate(gt[vid]["annotations"], 1):
            a, b = map(float, target["segment"])
            rec = dict(
                video=vid,
                annotation=i,
                label=target["label"],
                start=a,
                end=b,
                short=b - a < 5,
            )
            for name, group in zip(("original", "duration15"), ranked):
                rec[name + "_rank"] = None
                rec[name + "_start"] = rec[name + "_end"] = rec[name + "_tiou"] = None
                for rank, item in enumerate(group, 1):
                    if item["label"] != target["label"]:
                        continue
                    lo, hi = item["segment"]
                    intersection = max(0.0, min(b, hi) - max(a, lo))
                    tiou = intersection / (b - a + hi - lo - intersection)
                    if tiou >= 0.2:
                        rec[name + "_rank"] = rank
                        rec[name + "_start"], rec[name + "_end"] = lo, hi
                        rec[name + "_tiou"] = tiou
                        break
            assert (rec["original_rank"] is None) == (rec["duration15_rank"] is None)
            records.append(rec)
    assert len(records) == 215 and sum(r["short"] for r in records) == 79
    return records


def coverage(records, rows):
    fig, axes = panels()
    k = np.arange(1, 21)
    for short, ax, field, title in [
        (True, axes[0], "short_hits", "(a) 短于 5 秒的标注（79 条）"),
        (False, axes[1], "long_hits", "(b) 至少 5 秒的标注（136 条）"),
    ]:
        for name, duration, label, fmt in [
            ("original", "", "原评分", "o-"),
            ("duration15", "15", "时长感知评分", "s--"),
        ]:
            ranks = np.array(
                [r[name + "_rank"] or np.inf for r in records if r["short"] == short]
            )
            counts = np.array([(ranks <= n).sum() for n in k])
            reference = next(
                r
                for r in rows
                if r["duration_seconds"] == duration and float(r["nms"]) == 0.5
            )
            assert counts[9] == int(reference[field])
            print(
                name,
                field,
                "top 10",
                counts[9],
                "top 20",
                counts[-1],
                "below 10",
                sum((ranks > 10) & np.isfinite(ranks)),
                "uncovered",
                sum(np.isinf(ranks)),
            )
            ax.plot(
                k,
                counts,
                fmt,
                ms=4.8,
                label=label,
                markerfacecolor="white" if duration else None,
            )
        ax.set(
            title=title,
            xlabel="每条视频保留的候选数 K",
            ylabel="覆盖的标注数（条）",
            xticks=[1, 5, 10, 15, 20],
            xlim=(0.5, 20.5),
        )
        ax.set_ylim(bottom=-0.45 if short else 0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.legend(loc="upper left")
    return fig


def test_coverage():
    """Summarise the archived Top-10 diagnostics; no new predictions or threshold selection."""
    source = RESULTS / "real_t4/B_test"
    cases = read_json(source / "case_diagnostics.json")
    assert set(c["video"] for c in cases) == set(
        read_json(source / "splits.json")["test"]
    )
    gt = read_json(ROOT / "data/gt.json")["database"]
    groups = {"<5s": [], ">=5s": []}
    for case in cases:
        assert [m["annotation"] for m in case["matches"]] == gt[case["video"]][
            "annotations"
        ]
        for match in case["matches"]:
            a, b = map(float, match["annotation"]["segment"])
            det = match["detection"]
            if det:
                assert match["annotation"]["label"] == det["label"]
                lo, hi = map(float, det["segment"])
                tiou = max(0, min(b, hi) - max(a, lo)) / (max(b, hi) - min(a, lo))
                assert np.isclose(tiou, match["tiou"])
            else:
                assert match["tiou"] == 0
            groups["<5s" if b - a < 5 else ">=5s"].append(match)
    groups["all"] = groups["<5s"] + groups[">=5s"]
    assert len(groups["all"]) == 584
    with (EVIDENCE / "test_top10_by_duration.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "duration",
                "annotations",
                "no_same_class",
                "no_overlap_same_class",
                "positive_below_0.20",
                "at_least_0.20",
                "coverage_pct",
            ]
        )
        for key, values in groups.items():
            missing = sum(m["detection"] is None for m in values)
            zero = sum(m["tiou"] == 0 for m in values) - missing
            low = sum(0 < m["tiou"] < 0.2 for m in values)
            hit = sum(m["tiou"] >= 0.2 for m in values)
            assert missing + zero + low + hit == len(values)
            writer.writerow(
                [key, len(values), missing, zero, low, hit, 100 * hit / len(values)]
            )


def case_boundaries():
    """Show actual positive responses and the four matched proposals in test video 283."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    check = read_json(EVIDENCE / "case_283_inputs.json")
    saved = check["runs"]["archived"]
    response = np.asarray(saved["positive_response"])
    time = np.arange(saved["steps"]) * 16 / check["fps"]
    assert time.size == response.size and len(saved["matches"]) == 4
    ink, band, line, mark = "#25303F", "#D7EDE4", "#20599A", "#BC5127"
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 5.45), sharey=True)
    fig.subplots_adjust(left=.086, right=.979, top=.839, bottom=.135, hspace=.57, wspace=.115)
    windows = [(0, 70), (70, 140), (120, 190), (175, 245)]
    for i, (ax, m, limits) in enumerate(zip(axes.flat, saved["matches"], windows)):
        lo, hi = map(float, m["annotation"]["segment"])
        det = m["detection"]
        a, b = det["segment"]
        ax.axvspan(lo, hi, color=band, lw=0, zorder=0)
        ax.plot(time, response, lw=1.55, color=line, zorder=3)
        ax.plot([a, b], [.965, .965], color=mark, marker="|", ms=9, mew=1.9,
                lw=2.0, zorder=4, clip_on=False)
        ax.set(xlim=limits, ylim=(0,1.05), yticks=[0,.25,.5,.75,1])
        ax.set_xticks(np.arange(np.ceil(limits[0]/10)*10,limits[1]+1,10))
        ax.set_title(f"({chr(97+i)})  第 {i+1} 段", loc="left", fontsize=12, color=ink)
        ax.set_title(f"第 {det['rank']} 名      tIoU = {m['tiou']:.3f}",
                     loc="right", fontsize=10.5, color=ink)
        ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1"])
        ax.tick_params(axis="both", direction="out", length=3, labelsize=10, pad=4, colors=ink)
        ax.spines[["top","right"]].set_visible(False)
        for k in ("left", "bottom"):
            ax.spines[k].set_color("#778697")
        ax.grid(False)
        ax.grid(axis="y", color="#92A0AD", alpha=.4, linestyle=":", lw=.8)
    fig.supylabel("正向情感响应", fontsize=12, x=.007, y=.49, color=ink)
    fig.supxlabel("原片时间（秒）", fontsize=12, y=.013, x=.535, color=ink)
    fig.legend(handles=[
        Patch(facecolor=band, label="人工标注区间"),
        Line2D([],[],color=mark,marker="|",ms=9,mew=1.9,lw=2,label="匹配的预测区间"),
        Line2D([],[],color=line,lw=1.65,label="背景抑制后的正向响应"),
    ], loc="upper center", frameon=False, numpoints=2, ncol=3, fontsize=11, columnspacing=2.8, handlelength=2.5)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()
    style()
    rows = read_csv(EVIDENCE / "threshold_sensitivity.csv")
    assert len(rows) == 11 and rows == read_csv(SWEEP / "sensitivity.csv")
    records = match_ranks()
    test_coverage()
    figures = {
        "curves": training(),
        "replay-coverage": coverage(records, rows),
        "threshold-sensitivity": sensitivity(rows),
        "case283": case_boundaries(),
    }
    args.output.mkdir(exist_ok=True, parents=True)
    for name, fig in figures.items():
        path = args.output / (name + ".png")
        fig.savefig(path, dpi=args.dpi, facecolor="white")
        plt.close(fig)
        print(path)
    with (EVIDENCE / "replay_match_ranks.csv").open(
        "w", encoding="utf8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()

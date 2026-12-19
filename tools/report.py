from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s]


def examples(gt,pred):
    # 把得分前十的预测与每条标注按类别匹配，
    # 选取时间交并比最大的预测，供逐例分析。
    pairs=[]
    for vid,items in pred.items():
        top=sorted(items,key=lambda x:-x["score"])[:10]
        matches=[]
        for ann in gt[vid]["annotations"]:
            gt_start,gt_end=map(float,ann["segment"])
            candidates=[]
            for det in top:
                if det["label"]!=ann["label"]:
                    continue
                pred_start,pred_end=map(float,det["segment"])
                intersection=max(0,min(gt_end,pred_end)-max(gt_start,pred_start))
                candidates.append((intersection/(gt_end-gt_start+pred_end-pred_start-intersection),det))
            score,det=max(candidates,key=lambda x:x[0],default=(0,None))
            matches.append(dict(annotation=ann,detection=det,tiou=score))
        if matches:
            pairs.append(dict(video=vid,mean_best_tiou=float(np.mean([m["tiou"] for m in matches])),
                              matches=matches,proposals=len(items)))
    pairs.sort(key=lambda x:(-x["mean_best_tiou"],x["video"]))
    return pairs


def export_demo(folder, tag, cases, gt, pred):
    if not cases:
        return
    payload = dict(run=f"{tag} / {folder.name}", cases=[])
    for case in cases:
        vid = case["video"]
        top = sorted(pred[vid], key=lambda x: -x["score"])[:10]
        items = [dict(label=x["label"], segment=x["segment"]) for x in gt[vid]["annotations"]]
        items.extend(dict(label=x["label"], segment=x["segment"], score=x["score"], rank=i)
                     for i, x in enumerate(top, 1))
        payload["cases"].append(dict(video=vid, proposals=case["proposals"],
                                     mean_best_tiou=case["mean_best_tiou"], items=items))
    template = Path(__file__).with_name("demo.html").read_text(encoding="utf8")
    encoded = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    (folder/"demo.html").write_text(template.replace(">null</script>", ">"+encoded+"</script>"), encoding="utf8")


def report(root,data,synthetic=False):
    root, data = Path(root),Path(data)
    gt=read(data/"gt.json")["database"]
    tag="SYNTHETIC TEST ONLY" if synthetic else "VideoSenti"
    rows=[]
    splits=None
    for p in sorted(root.iterdir()):
        if not (p/"verified.json").exists():
            continue
        split=read(p/"splits.json")
        if splits and split!=splits:
            raise ValueError("Different video splits")
        splits=split
        train=(p/"training_monitor.json").exists()
        scores=lines(p/"evaluation.jsonl")
        if train:
            best=read(p/"model_seed_123.json")["step"]
            rec=next(r for r in reversed(scores) if r["step"]==best)
            loss={r["step"]:r["value"] for r in lines(p/"metrics.jsonl") if r["name"]=="loss/loss_total"}
            fig,axes=plt.subplots(1,2,figsize=(10,4))
            for ax,series,title in zip(axes,[loss,{r["step"]:r["mean_mAP"] for r in scores}],["Training loss","Validation mAP"]):
                ax.plot(list(series),list(series.values()),".-",color="#146d88")
                ax.set(xlabel="Optimizer step",title=title)
                ax.grid(alpha=.2)
            fig.suptitle(tag+" / "+p.name)
            fig.tight_layout()
            fig.savefig(p/"curves.png",dpi=160)
            plt.close(fig)
        else:
            parent=read(root/p.name[0]/"verified.json")
            if (p/"weight.sha256").read_text().strip()!=parent["model_seed_123.pkl"]["sha256"]:
                raise ValueError(f"Stale evaluation: {p.name}")
            rec=scores[-1]
        row=[tag,p.name,rec["split"],rec["step"],rec["mean_mAP"],*rec["mAP"]]
        for key in ("n","p"):
            row.append(np.mean(rec["per_class_AP"][key]) if key in rec["per_class_AP"] else "")
        if p.name not in ("pilot", "gpu_pilot"):
            rows.append(row)
        pred=read(p/("best_result.json" if train else "temp_result.json"))["results"]
        cases=examples(gt,pred)
        (p/"case_diagnostics.json").write_text(json.dumps(cases,indent=1),encoding="utf8")
        export_demo(p, tag, cases, gt, pred)
        selected=cases[:2]+(cases[-1:] if len(cases)>2 else [])
        for i,case in enumerate(selected):
            vid=case["video"]
            fig,ax=plt.subplots(figsize=(10,3))
            for y,items in enumerate([gt[vid]["annotations"],sorted(pred[vid],key=lambda x:-x["score"])[:10]]):
                for a in items:
                    lo,hi=map(float,a["segment"])
                    level=y*3+(a["label"]=="p")
                    ax.barh(level,hi-lo,left=lo,height=.55,color="#138776" if a["label"]=="p" else "#bb503d",alpha=.65)
            ax.set(yticks=[0,1,3,4],yticklabels=["GT n","GT p","Top 10 n","Top 10 p"],xlabel="Time (seconds)",title=f"{tag} / {p.name} / {vid}")
            ax.grid(axis="x",alpha=.25)
            fig.tight_layout()
            fig.savefig(p/f"timeline_{i}.png",dpi=150)
            plt.close(fig)
    with (root/"results.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["source","run","split","step","mean_mAP","mAP10","mAP15","mAP20","mAP25","mAP30","nAP","pAP"])
        w.writerows(rows)
    return rows


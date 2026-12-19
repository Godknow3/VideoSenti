"""检查训练集和测试集的特征与标注，可用通过检查的样本进行冒烟测试，保留原始划分。"""

import argparse
from pathlib import Path
import json
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from senti_features import SentiFeature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--smoke', action='store_true')
    from options import resolve_device

    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = {'data_path': args.data_path, 'splits': {}}
    datasets = {}
    valid_indices = {}
    for split in ('train', 'test'):
        dataset = SentiFeature(args.data_path, split, 'all', 25, -1, 'uniform')
        datasets[split] = dataset
        valid_indices[split] = []
        errors = []
        lengths = {}
        coverage = {}
        for index in range(len(dataset)):
            try:
                sample = dataset[index]
                video_id = dataset.vid_list[index]
                lengths[video_id] = int(sample[6])
                sequence_lengths = [
                    len(np.load(Path(feature_dir) / (video_id + ".npy"), mmap_mode="r"))
                    for feature_dir in dataset.feature_path
                ]
                fps = float(dataset.fps_dict[video_id])
                coverage[video_id] = dict(
                    rgb=sequence_lengths[0],
                    audio_steps=sequence_lengths[1] // 32,
                    audio_remainder=sequence_lengths[1] % 32,
                    face=sequence_lengths[2],
                    fps=fps,
                    aligned=int(sample[6]),
                    points=int((sample[3] > 0.5).any(dim=-1).sum()),
                )
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError(f"Invalid FPS for {video_id}")
                for annotation in dataset.anno["database"][video_id]["annotations"]:
                    start_time, end_time = map(float, annotation["segment"])
                    if not (0 <= start_time < end_time and np.isfinite(end_time)) or annotation[
                        "label"
                    ] not in ("n", "p"):
                        raise ValueError(f"Invalid annotation in {video_id}")
                assert all(torch.isfinite(x).all() for x in sample[1])
                assert torch.isfinite(sample[3]).all() and np.isfinite(sample[7]).all()
                valid_indices[split].append(index)
            except (KeyError, ValueError, FileNotFoundError, AssertionError) as exc:
                errors.append({'video': dataset.vid_list[index], 'error': str(exc)})
        report['splits'][split] = {
            'total': len(dataset),
            'valid': len(valid_indices[split]),
            'errors': errors,
            'lengths': lengths,
            'over_600': sum(v > 600 for v in lengths.values()),
        }
        summary = report["splits"][split]
        summary["coverage"] = coverage
        summary["unequal_lengths"] = sum(
            len({v["rgb"], v["audio_steps"], v["face"]}) > 1 for v in coverage.values()
        )
        if lengths:
            summary["length_range"] = [min(lengths.values()), max(lengths.values())]
        print(
            split,
            {k: v for k, v in summary.items() if k not in ("lengths", "coverage", "errors")},
            "sample errors",
            errors[:4],
            flush=True,
        )
    if args.report:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf8")
    if args.smoke:
        from model import Model
        from train import Total_loss, train_all
        from types import SimpleNamespace

        if not valid_indices['train'] or not valid_indices['test']:
            raise RuntimeError('No valid samples for smoke test')
        device = resolve_device(args.device)
        report['device'] = str(device)
        torch.manual_seed(123)
        net = Model(1024, 2).to(device)
        criterion = Total_loss([2, 1, 0.5, 1]).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-5, weight_decay=5e-4)
        loader = DataLoader(Subset(datasets['train'], valid_indices['train'][:2]), batch_size=1)

        class Logger:
            def log_value(self, name, value, step):
                if not np.isfinite(float(value)):
                    raise FloatingPointError(name)
                print('TRAIN', step, name, float(value), flush=True)

        weights_before_update = net.cls_module.classifier[0].weight.detach().clone()
        # 调用训练流程，最多累积两段视频的梯度后更新一次参数。
        train_all(
            net,
            SimpleNamespace(batch_size=min(2, len(loader))),
            iter(loader),
            optimizer,
            criterion,
            Logger(),
            1,
        )
        assert all(
            torch.isfinite(parameter.grad).all()
            for parameter in net.parameters()
            if parameter.grad is not None
        )
        assert not torch.equal(weights_before_update, net.cls_module.classifier[0].weight)
        net.eval()
        with torch.no_grad():
            batch = next(
                iter(DataLoader(Subset(datasets['test'], valid_indices['test'][:1]), batch_size=1))
            )
            output = net([x.to(device) for x in batch[1]])
            assert all(torch.isfinite(x).all() for x in output)
            single_step_output = net([x[:, :1].to(device) for x in batch[1]])
            assert all(torch.isfinite(x).all() for x in single_step_output)
        report['smoke'] = {
            'optimizer_update': True,
            'finite_gradients': True,
            'inference_shapes': [list(x.shape) for x in output],
            'one_step_sequence_finite': True,
            'peak_cuda_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
        }
    if not args.report:
        print("FINAL_REPORT", json.dumps(report, ensure_ascii=False), flush=True)
    else:
        print("Full report", args.report, flush=True)
    # 只要任一数据划分存在错误，就返回非零状态码。
    return int(any(x['errors'] for x in report['splits'].values()))


if __name__ == '__main__':
    sys.exit(main())

import torch
import torch.nn as nn
import numpy as np
from scipy.interpolate import interp1d
import os
import sys
import random
import config


def upgrade_resolution(arr, scale):
    # 沿时间轴线性插值，将 [T, C, 1] 的响应细化到 [T × scale, C, 1]。
    # 超过末个采样位置的尾段按末两点的斜率外推，结果可能超出 [0, 1]。
    if len(arr) == 1:
        return np.repeat(arr, scale, axis=0)
    time_grid = np.arange(0, arr.shape[0])
    interpolate = interp1d(time_grid, arr, kind='linear', axis=0, fill_value='extrapolate')
    dense_grid = np.arange(0, arr.shape[0], 1 / scale)
    dense_scores = interpolate(dense_grid)
    return dense_scores


def norm(data):
    l2_norm = torch.norm(data, p=2, dim=-1, keepdim=True)
    return torch.div(data, l2_norm)


def get_proposal_oic(
    tList, wtcam, final_score, c_pred, scale, v_len, sampling_frames, num_segments, _lambda=0.03, gamma=0.3
):
    # 将各类别的连续激活区间转为候选片段，按内外对比得分（OIC）排序时使用。
    # tList 存放每类激活位置，wtcam 提供逐步分数，c_pred 把列号映射回原始类别。
    # 返回按类别分组的候选，每项依次记录类别编号、得分、开始秒数和结束秒数。

    # 每个原始特征步按 16 帧换算，sampling_frames 传入实际帧率。
    # v_len 是采样前的对齐长度，num_segments 是采样后的长度，scale 为插值倍率。
    seconds_per_step = float(16 * v_len) / (scale * num_segments * sampling_frames)
    proposals_by_class = []
    for class_index in range(len(tList)):
        class_proposals = []
        active_indices = np.array(tList[class_index])[0]
        if active_indices.size:
            regions = grouping(active_indices)
            for region_index in range(len(regions)):
                # 连续激活位置构成一个候选，内部均值衡量该类响应强度。
                inner_score = np.mean(wtcam[regions[region_index], class_index, 0])

                # 默认向两侧各扩展片段长度的 3%，取整和边界截断可能使外部区域为空。
                region_length = len(regions[region_index])
                outer_start = max(0, int(regions[region_index][0] - _lambda * region_length))
                outer_end = min(
                    int(wtcam.shape[0] - 1), int(regions[region_index][-1] + _lambda * region_length)
                )

                outer_indices = list(range(outer_start, int(regions[region_index][0]))) + list(
                    range(int(regions[region_index][-1] + 1), outer_end + 1)
                )

                if len(outer_indices) == 0:
                    outer_score = 0
                else:
                    outer_score = np.mean(wtcam[outer_indices, class_index, 0])

                # 用内部均值减去外部均值，再加上该类的视频级分数乘以 gamma。
                proposal_score = inner_score - outer_score + gamma * final_score[c_pred[class_index]]
                # 结束位置取末个激活索引的下一格，将边界转为左闭右开的秒级区间。
                start_seconds = regions[region_index][0] * seconds_per_step
                end_seconds = (regions[region_index][-1] + 1) * seconds_per_step
                class_proposals.append([c_pred[class_index], proposal_score, start_seconds, end_seconds])
            proposals_by_class.append(class_proposals)
    return proposals_by_class


def result2json(result):
    # 按评估器格式写入类别、得分和秒级区间，类别 0、1 分别映射为 n、p。
    entries = []
    for proposal_index in range(len(result)):
        entry = {
            'label': config.class_dict[result[proposal_index][0]],
            'score': result[proposal_index][1],
            'segment': [result[proposal_index][2], result[proposal_index][3]],
        }
        entries.append(entry)
    return entries


def grouping(arr):
    # 相邻索引之差不为 1 时切分，例如 [2, 3, 4, 8, 9] 分成 [2, 3, 4] 和 [8, 9]。
    return np.split(arr, np.where(np.diff(arr) != 1)[0] + 1)


def save_best_record(test_info, file_path):
    record_file = open(file_path, "a+")
    record_file.write("Step: {}\n".format(test_info["step"][-1]))
    record_file.write("average_mAP[0.1:0.3]: {:.4f}\n".format(test_info["average_mAP[0.1:0.3]"][-1]))
    record_file.write("\n")
    if test_info["average_pAP[0.1:0.3]"][-1] is not None:
        record_file.write("average_pAP[0.1:0.3]: {:.4f}\n".format(test_info["average_pAP[0.1:0.3]"][-1]))
    if test_info["average_nAP[0.1:0.3]"][-1] is not None:
        record_file.write("average_nAP[0.1:0.3]: {:.4f}\n".format(test_info["average_nAP[0.1:0.3]"][-1]))
    record_file.write("\n")

    tiou_thresholds = np.linspace(0.1, 0.3, 5)
    for threshold_index in range(len(tiou_thresholds)):
        record_file.write(
            "mAP@{:.2f}: {:.4f}\n".format(
                tiou_thresholds[threshold_index],
                test_info["mAP@{:.2f}".format(tiou_thresholds[threshold_index])][-1],
            )
        )
    record_file.write("\n")
    recall_sum = 0
    for threshold_index in range(len(tiou_thresholds)):
        recall_sum += test_info["Rc@{:.2f}".format(tiou_thresholds[threshold_index])][-1]
        record_file.write(
            "Rc@{:.2f}: {:.4f}\n".format(
                tiou_thresholds[threshold_index],
                test_info["Rc@{:.2f}".format(tiou_thresholds[threshold_index])][-1],
            )
        )
    record_file.write("\n")
    f2_sum = 0
    for threshold_index in range(len(tiou_thresholds)):
        f2_sum += test_info["F2@{:.2f}".format(tiou_thresholds[threshold_index])][-1]
        record_file.write(
            "F2@{:.2f}: {:.4f}\n".format(
                tiou_thresholds[threshold_index],
                test_info["F2@{:.2f}".format(tiou_thresholds[threshold_index])][-1],
            )
        )
    record_file.write("\n")
    record_file.write("Rc@AVG: {:.4f}\n".format(recall_sum / 5))
    record_file.write("F2@AVG: {:.4f}\n".format(f2_sum / 5))
    record_file.write("\n")
    record_file.write("\n")

    record_file.close()


def minmax_norm(act_map, min_val=None, max_val=None):
    if min_val is None or max_val is None:
        relu = nn.ReLU()
        max_val = relu(torch.max(act_map, dim=1)[0])
        min_val = relu(torch.min(act_map, dim=1)[0])

    delta = max_val - min_val
    delta[delta <= 0] = 1
    normalized = (act_map - min_val) / delta.detach()

    normalized[normalized > 1] = 1
    normalized[normalized < 0] = 0

    return normalized


def nms(proposals, thresh):
    # 对同一类别执行非极大值抑制（NMS）。每轮保留得分最高的片段，
    # 剔除时间交并比达到阈值的其余片段，保留原始起止时间。
    proposals = np.array(proposals)
    starts = proposals[:, 2]
    ends = proposals[:, 3]
    scores = proposals[:, 1]

    # 起止时间以秒计，片段长度按连续时间计算。
    durations = ends - starts
    order = scores.argsort()[::-1]

    kept_proposals = []
    while order.size > 0:
        best_index = order[0]

        kept_proposals.append(proposals[best_index].tolist())
        overlap_starts = np.maximum(starts[best_index], starts[order[1:]])
        overlap_ends = np.minimum(ends[best_index], ends[order[1:]])

        intersection = np.maximum(0.0, overlap_ends - overlap_starts)

        temporal_iou = intersection / (durations[best_index] + durations[order[1:]] - intersection)

        # 剩余索引相对于排序列表的第二项，映射回原列表时加 1。
        remaining_indices = np.where(temporal_iou < thresh)[0]
        order = order[remaining_indices + 1]

    return kept_proposals


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def extract_region_feat(seq, embeded_feature):
    """从时间掩码的跳变位置提取连续前景片段，每个片段保留全部特征维度。"""
    seq_diff = seq[1:] - seq[:-1]
    boundaries = torch.nonzero(seq_diff).squeeze(1)
    boundaries = boundaries.cpu().data.numpy().tolist()
    if len(boundaries) == 0:
        return
    if seq_diff[boundaries[0]] != 1:
        boundaries = [-1] + boundaries
    if seq_diff[boundaries[-1]] != -1:
        boundaries = boundaries + [seq_diff.shape[0] - 1]

    region_features = []
    region_bounds = []
    for region_index in range(len(boundaries) // 2):
        if boundaries[2 * region_index + 1] - boundaries[2 * region_index] < 1:
            continue
        region_features.append(
            embeded_feature[boundaries[2 * region_index] + 1 : boundaries[2 * region_index + 1] + 1].clone()
        )
        region_bounds.append([boundaries[2 * region_index] + 1, boundaries[2 * region_index + 1] + 1])
    return region_features


def save_config(config, file_path):
    config_file = open(file_path, "w")
    config_file.write("Configurtaions:\n")
    config_file.write(str(config))
    config_file.close()


def feature_sampling(features, start, end, num_divide):
    step = (end - start) / num_divide

    sampled_features = features.new_zeros((num_divide, features.shape[1]))
    for bin_index in range(num_divide):
        start_point = int(start + step * bin_index)
        end_point = int(start + step * (bin_index + 1))

        if start_point >= end_point:
            end_point += 1

        sample_index = np.random.randint(start_point, end_point)

        sampled_features[bin_index] = features[sample_index]

    return sampled_features.mean(dim=0)


def get_oic_score(cas_sigmoid_fuse, start, end, delta=0.25):
    length = end - start + 1

    inner_score = torch.mean(cas_sigmoid_fuse[start : end + 1])

    outer_start = max(0, int(start - delta * length))
    outer_end = min(int(cas_sigmoid_fuse.shape[0] - 1), int(end + delta * length))

    outer_indices = list(range(outer_start, start)) + list(range(end + 1, outer_end + 1))

    if len(outer_indices) == 0:
        outer_score = 0
    else:
        outer_score = torch.mean(cas_sigmoid_fuse[outer_indices])

    return inner_score - outer_score


def select_seed_act_score(cas_sigmoid_fuse, point_anno):
    point_strength = point_anno.max(dim=2)[0]
    background_seeds = torch.zeros_like(point_strength)
    foreground_seeds = point_anno.clone().detach()

    background_threshold = 0.95
    background_scores = cas_sigmoid_fuse[:, :, -1]

    for batch_index in range(point_anno.shape[0]):
        points = torch.nonzero(point_strength[batch_index]).squeeze(1)
        if points.numel() == 0:
            continue
        # 首个标注点左侧优先选高置信背景，若权重不足则以背景峰值为界。
        if points[0] > 0:
            local_scores = background_scores[batch_index, : points[0]]
            local_seeds = background_seeds[batch_index, : points[0]]
            local_seeds[local_scores >= background_threshold] = local_scores.max().detach()

            if local_seeds.sum() >= 1:
                start_index = local_seeds.nonzero().squeeze(1)[-1]
                local_seeds[:start_index] = local_scores.max().detach()
            else:
                peak_index = local_scores.argmax(dim=0)
                local_seeds[: peak_index + 1] = local_scores.max().detach()

            # 从首个标注点向左扩展前景，直到背景占优或遇到确定的背景种子。
            for time_index in range(points[0] - 1, -1, -1):
                if (
                    background_scores[batch_index][time_index]
                    <= torch.max(cas_sigmoid_fuse[batch_index][time_index][:-1])
                    and background_seeds[batch_index][time_index] < 1
                ):
                    foreground_seeds[batch_index, time_index] = cas_sigmoid_fuse[batch_index, time_index]
                else:
                    break

        # 末个标注点右侧按相同规则确定背景区域。
        if points[-1] < (point_anno.shape[1] - 1):
            local_scores = background_scores[batch_index, points[-1] + 1 :]
            local_seeds = background_seeds[batch_index, points[-1] + 1 :]
            local_seeds[local_scores >= background_threshold] = local_scores.max().detach()

            if local_seeds.sum() >= 1:
                start_index = local_seeds.nonzero().squeeze(1)[0]
                local_seeds[start_index:] = local_scores.max().detach()
            else:
                peak_index = local_scores.argmax(dim=0)
                local_seeds[peak_index:] = local_scores.max().detach()

            # 从末个标注点向右扩展前景。
            for time_index in range(points[-1] + 1, point_anno.shape[1]):
                if (
                    background_scores[batch_index][time_index]
                    <= torch.max(cas_sigmoid_fuse[batch_index][time_index][:-1])
                    and background_seeds[batch_index][time_index] < 1
                ):
                    foreground_seeds[batch_index, time_index] = cas_sigmoid_fuse[batch_index, time_index]
                else:
                    break

        # 相邻标注点之间先找背景，权重充足时填充首尾背景种子之间的空隙。
        for point_index in range(len(points) - 1):
            if points[point_index + 1] - points[point_index] <= 1:
                continue

            local_scores = background_scores[batch_index, points[point_index] + 1 : points[point_index + 1]]
            local_seeds = background_seeds[batch_index, points[point_index] + 1 : points[point_index + 1]]
            local_seeds[local_scores >= background_threshold] = local_scores.max().detach()

            if local_seeds.sum() >= 2:
                start_index = local_seeds.nonzero().squeeze(1)[0]
                end_index = local_seeds.nonzero().squeeze(1)[-1]
                local_seeds[start_index + 1 : end_index] = local_scores.max().detach()
            else:
                peak_index = local_scores.argmax(dim=0)
                local_seeds[peak_index] = local_scores.max().detach()

            # 从左侧标注点向右搜索前景。
            for time_index in range(points[point_index] + 1, points[point_index + 1]):
                if (
                    background_scores[batch_index][time_index]
                    <= torch.max(cas_sigmoid_fuse[batch_index][time_index][:-1])
                    and background_seeds[batch_index][time_index] < 1
                ):
                    foreground_seeds[batch_index, time_index] = cas_sigmoid_fuse[batch_index, time_index]
                else:
                    break
            # 从右侧标注点向左搜索前景。
            for time_index in range(points[point_index + 1] - 1, points[point_index], -1):
                if (
                    background_scores[batch_index][time_index]
                    <= torch.max(cas_sigmoid_fuse[batch_index][time_index][:-1])
                    and background_seeds[batch_index][time_index] < 1
                ):
                    foreground_seeds[batch_index, time_index] = cas_sigmoid_fuse[batch_index, time_index]
                else:
                    break
    return foreground_seeds, background_seeds


def gaussian_smoothing(S, r=0.25):

    batch_size, time_steps, num_classes = S.shape
    positions = torch.arange(time_steps, device=S.device).float()
    kernel = torch.exp(-((positions[:, None] - positions[None, :]) ** 2) / (2 * r**2)) / torch.sqrt(
        2 * torch.tensor(3.1415926, device=S.device) * r**2
    )
    kernel = kernel.clamp(min=1e-5)
    kernel = kernel / kernel.sum(dim=1, keepdim=True)
    smoothed_scores = torch.zeros_like(S)
    for batch_index in range(batch_size):
        for class_index in range(num_classes):
            smoothed_scores[batch_index, :, class_index] = torch.matmul(
                kernel, S[batch_index, :, class_index].unsqueeze(-1)
            ).squeeze(-1)
    smoothed_scores = smoothed_scores.clamp(min=1e-5)
    return smoothed_scores


def BSPG(point_labels, sentiment_scores=None, window_size=7, beta=0.6, background_threshold=0.95):
    """在点标注附近生成带背景通道的伪标签，将 [B, T, C] 扩展为 [B, T, C+1]。

    以标注时刻 t_p 为中心，窗口半径 h 取 window_size，边缘权重 eta 取 beta。
    目标类别的权重 g_t = eta + (1 - eta) × (1 - |t - t_p| / h)，重叠时逐类取最大值。
    窗口内的背景权重为 1 减去最强前景权重。若预测背景分数达到阈值，该位置只保留背景。
    """
    if point_labels.ndim != 3:
        raise ValueError("point_labels must have shape [B,T,C]")
    h, eta = window_size, beta
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0,1]")

    batch_size, time_steps, num_classes = point_labels.shape
    pseudo_labels = point_labels.new_zeros((batch_size, time_steps, num_classes + 1))
    supervised_window = torch.zeros((batch_size, time_steps), dtype=torch.bool, device=point_labels.device)

    # 标注类别的权重为 0.9，用 0.5 作阈值可排除其余类别的平滑值 0.1。
    point_strength, point_class = point_labels.max(dim=-1)
    point_mask = point_strength > 0.5

    for batch_index in range(batch_size):
        for point_index in torch.nonzero(point_mask[batch_index], as_tuple=False).flatten():
            point_index = int(point_index.item())
            class_index = int(point_class[batch_index, point_index].item())
            start = max(0, point_index - h)
            stop = min(time_steps, point_index + h + 1)
            offsets = torch.arange(start, stop, device=point_labels.device)
            g_t = eta + (1.0 - eta) * (1.0 - (offsets - point_index).abs().to(point_labels.dtype) / h)
            supervised_window[batch_index, start:stop] = True
            pseudo_labels[batch_index, start:stop, class_index] = torch.maximum(
                pseudo_labels[batch_index, start:stop, class_index], g_t
            )

    foreground_strength = pseudo_labels[..., :-1].max(dim=-1).values
    pseudo_labels[..., -1] = (1.0 - foreground_strength) * supervised_window

    if sentiment_scores is not None:
        if sentiment_scores.shape != pseudo_labels.shape:
            raise ValueError("sentiment_scores must have shape [B,T,C+1]")
        confident_background = (sentiment_scores[..., -1] >= background_threshold) & supervised_window
        pseudo_labels[..., :-1] = pseudo_labels[..., :-1].masked_fill(
            confident_background.unsqueeze(-1), 0.0
        )
        pseudo_labels[..., -1] = torch.where(
            confident_background,
            torch.ones_like(pseudo_labels[..., -1]),
            pseudo_labels[..., -1],
        )

    return pseudo_labels.clamp_(0.0, 1.0)


@torch.no_grad()
def merge_bspg_foreground(act_seed, bkg_seed, point_labels, scores):
    """将局部平滑结果合入动态伪标签。

    只在未标注且有平滑前景响应的位置更新前景并清除背景。
    保留原始标注点的软标签和窗口外的动态伪标签。
    """
    h, eta = 7, 0.6
    smoothed_labels = BSPG(
        point_labels, scores.detach(), window_size=h, beta=eta, background_threshold=0.95
    )
    annotated = point_labels.gt(0.5).any(dim=-1)
    smoothing_mask = smoothed_labels[..., :-1].gt(0).any(dim=-1) & ~annotated
    merged_seeds = act_seed.clone()
    foreground_targets = torch.maximum(act_seed[..., :-1], smoothed_labels[..., :-1])
    merged_seeds[..., :-1] = torch.where(
        smoothing_mask.unsqueeze(-1), foreground_targets, act_seed[..., :-1]
    )
    merged_seeds[..., -1] = torch.where(
        smoothing_mask, torch.zeros_like(merged_seeds[..., -1]), merged_seeds[..., -1]
    )
    background_seeds = bkg_seed.clone().masked_fill(smoothing_mask, 0)
    return merged_seeds, background_seeds

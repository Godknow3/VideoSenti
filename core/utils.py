import torch
import torch.nn as nn
import numpy as np
from scipy.interpolate import interp1d
import os
import sys
import random
import config


def upgrade_resolution(arr, scale): # 提高分辨率
    # 沿第 0 维（时间）插值：[T,C_selected,1] -> [T*scale,C_selected,1]。
    # 将相邻响应线性连接，在更密网格上搜索阈值边界，不增加真实观测。
    # scale_x 的末尾会超过原始最后一点 T-1，因此最后一小段实际采用
    # extrapolate 外推；输出不做 [0,1] 裁剪，不能保证始终落在该范围内。
    if len(arr) == 1:
        return np.repeat(arr, scale, axis=0)
    x = np.arange(0, arr.shape[0]) # 0 ~ T
    f = interp1d(x, arr, kind='linear', axis=0, fill_value='extrapolate')
    scale_x = np.arange(0, arr.shape[0], 1 / scale)
    up_scale = f(scale_x)
    return up_scale

def norm(data):
    l2 = torch.norm(data, p = 2, dim = -1, keepdim = True)
    return torch.div(data, l2)

def get_proposal_oic(tList, wtcam, final_score, c_pred, scale, v_len, sampling_frames, num_segments, _lambda=0.03, gamma=0.3):
    # 将激活索引转成候选区间，并计算内外对比（OIC）分数。
    # tList：每个已选类别的 np.where 结果；wtcam：用于评分的时间曲线。
    # final_score：所有前景类别的视频级分数；c_pred：已选原始类别编号。
    # scale：时间插值倍率；v_len：加载器记录的 vid_num_seg；
    # num_segments：实际输入序列长度；sampling_frames：调用方传入的视频 FPS。
    # 返回按类别分组的列表，每条候选为 [类别编号, 分数, 开始秒, 结束秒]。
    # 这里只为阈值区域打分，不通过回归进一步移动边界。

    # 每个插值网格单位对应的秒数。常数 16 是当前实现采用的时间尺度，
    # 需与实际特征提取间隔匹配；不能仅凭这行确认实际特征每 16 帧采一次。
    # 当 v_len==num_segments 时，系数简化为 16/(scale*FPS)。
    t_factor = float(16 * v_len) / (scale * num_segments * sampling_frames)
    # ourfactor
    # t_factor = float(v_len) / (scale * num_segments * sampling_frames)
    temp = []
    for i in range(len(tList)):
        # i: class_ind  tList: Cx1xTseg
        c_temp = []
        temp_list = np.array(tList[i])[0] # Tseg
        if temp_list.size:
            grouped_temp_list = grouping(temp_list)
            for j in range(len(grouped_temp_list)):
                # 连续激活位置构成一个候选，内部均值衡量该类响应强度。
                inner_score = np.mean(wtcam[grouped_temp_list[j], i, 0])

                # 在两侧各扩展约候选长度的 3%，只取候选外部位置作对照。
                # 取整和序列边缘裁剪会影响实际邻域长度，可能得到空邻域。
                len_proposal = len(grouped_temp_list[j])
                outer_s = max(0, int(grouped_temp_list[j][0] - _lambda * len_proposal))
                outer_e = min(int(wtcam.shape[0] - 1), int(grouped_temp_list[j][-1] + _lambda * len_proposal))

                outer_temp_list = list(range(outer_s, int(grouped_temp_list[j][0]))) + list(range(int(grouped_temp_list[j][-1] + 1), outer_e + 1))
                
                if len(outer_temp_list) == 0:
                    outer_score = 0
                else:
                    outer_score = np.mean(wtcam[outer_temp_list, i, 0])

                # 内部高、外部低、视频级类别分数高的候选得分更高。
                # gamma 默认 0.3；该线性组合不是概率，可超出 [0,1]。
                # wtcam 由调用方决定：CAS 路径已阈值清零，前景路径未清零。
                c_score = inner_score - outer_score + gamma * final_score[c_pred[i]]
                # 边界取连续区域首索引和末索引+1，再换算为秒；
                # 例如网格 [2,3,4] 对应 [2*t_factor,5*t_factor)。
                t_start = grouped_temp_list[j][0] * t_factor
                t_end = (grouped_temp_list[j][-1] + 1) * t_factor
                c_temp.append([c_pred[i], c_score, t_start, t_end])
            temp.append(c_temp)
    return temp


def result2json(result):
    # 将内部候选结构映射为评估器读取的字段；类别 0/1 映射为 n/p。
    # 此处只整理格式，不重新预测类别、不改变区间或评分。
    result_file = []    
    for i in range(len(result)):
        line = {'label': config.class_dict[result[i][0]], 'score': result[i][1],
                'segment': [result[i][2], result[i][3]]}
        result_file.append(line)
    return result_file


def grouping(arr):
    # 输入为升序时间索引；相邻差不为 1 的位置意味着激活区域断开。
    # 示例：[2,3,4,8,9] -> [array([2,3,4]), array([8,9])]。
    return np.split(arr, np.where(np.diff(arr) != 1)[0] + 1)


def save_best_record(test_info, file_path):
    fo = open(file_path, "a+")
    fo.write("Step: {}\n".format(test_info["step"][-1]))
    fo.write("average_mAP[0.1:0.3]: {:.4f}\n".format(test_info["average_mAP[0.1:0.3]"][-1]))
    fo.write("\n")
    if test_info["average_pAP[0.1:0.3]"][-1] is not None:
        fo.write("average_pAP[0.1:0.3]: {:.4f}\n".format(test_info["average_pAP[0.1:0.3]"][-1]))
    if test_info["average_nAP[0.1:0.3]"][-1] is not None:
        fo.write("average_nAP[0.1:0.3]: {:.4f}\n".format(test_info["average_nAP[0.1:0.3]"][-1]))
    fo.write("\n")

    tIoU_thresh = np.linspace(0.1, 0.3, 5)
    for i in range(len(tIoU_thresh)):
        fo.write("mAP@{:.2f}: {:.4f}\n".format(tIoU_thresh[i], test_info["mAP@{:.2f}".format(tIoU_thresh[i])][-1]))
    fo.write("\n")
    RcAVG=0
    for i in range(len(tIoU_thresh)):
        RcAVG+=test_info["Rc@{:.2f}".format(tIoU_thresh[i])][-1]
        fo.write("Rc@{:.2f}: {:.4f}\n".format(tIoU_thresh[i], test_info["Rc@{:.2f}".format(tIoU_thresh[i])][-1]))
    fo.write("\n")
    F2AVG=0
    for i in range(len(tIoU_thresh)):
        F2AVG+=test_info["F2@{:.2f}".format(tIoU_thresh[i])][-1]
        fo.write("F2@{:.2f}: {:.4f}\n".format(tIoU_thresh[i], test_info["F2@{:.2f}".format(tIoU_thresh[i])][-1]))
    fo.write("\n")
    fo.write("Rc@AVG: {:.4f}\n".format(RcAVG/5))
    fo.write("F2@AVG: {:.4f}\n".format(F2AVG/5))
    fo.write("\n")
    fo.write("\n")    
    
    fo.close()


def minmax_norm(act_map, min_val=None, max_val=None):
    if min_val is None or max_val is None:
        relu = nn.ReLU()
        max_val = relu(torch.max(act_map, dim=1)[0])
        min_val = relu(torch.min(act_map, dim=1)[0])

    delta = max_val - min_val
    delta[delta <= 0] = 1
    ret = (act_map - min_val) / delta.detach()

    ret[ret > 1] = 1
    ret[ret < 0] = 0

    return ret


def nms(proposals, thresh):
    # 非极大值抑制（NMS）。调用方已按类别分组，单次只处理一种情感。
    # 输入每行为 [class_id, score, start_seconds, end_seconds]。
    # 按 score 降序保留候选，将与已选候选重叠达到阈值的候选删掉；
    # 不平均边界、不拼接区间，直接返回保留下来的原候选。
    proposals = np.array(proposals)
    x1 = proposals[:, 2]
    x2 = proposals[:, 3]
    scores = proposals[:, 1]

    # 连续时间的秒数与评测 tIoU 保持一致。
    areas = x2 - x1
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]

        keep.append(proposals[i].tolist())
        xx1 = np.maximum(x1[i], x1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1)

        iou = inter / (areas[i] + areas[order[1:]] - inter)

        # 仅让重叠率低于阈值的候选进入下一轮（等于阈值也会被抑制）。
        inds = np.where(iou < thresh)[0]
        order = order[inds + 1]
        
    return keep


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

def extract_region_feat(seq, embeded_feature): 
    '''
    Extract region features.
    Input: seq:[0,1,1,0,...,0,1,1,0] embeded_feature: [T,F]
    Output: feature list:[[T1,F],[T2,F],...]
    '''
    seq_diff = seq[1:] - seq[:-1]
    range_idx = torch.nonzero(seq_diff).squeeze(1)
    range_idx = range_idx.cpu().data.numpy().tolist()
    if len(range_idx) == 0:
        return
    if seq_diff[range_idx[0]] != 1:
        range_idx = [-1] + range_idx
    if seq_diff[range_idx[-1]] != -1:
        range_idx = range_idx + [seq_diff.shape[0] - 1]

    feature_lsts = []
    idx = []
    for i in range(len(range_idx) // 2):
        if range_idx[2 * i + 1] - range_idx[2 * i] < 1:
            continue
        feature_lsts.append(embeded_feature[range_idx[2 * i] + 1:range_idx[2 * i + 1] + 1].clone())
        idx.append([range_idx[2 * i] + 1, range_idx[2 * i + 1] + 1])
    return feature_lsts
def save_config(config, file_path):
    fo = open(file_path, "w")
    fo.write("Configurtaions:\n")
    fo.write(str(config))
    fo.close()


def feature_sampling(features, start, end, num_divide):
    step = (end - start) / num_divide

    feature_lst = features.new_zeros((num_divide, features.shape[1]))
    for i in range(num_divide):
        start_point = int(start + step * i)
        end_point = int(start + step * (i+1))
        
        if start_point >= end_point:
            end_point += 1

        sample_id = np.random.randint(start_point, end_point)

        feature_lst[i] = features[sample_id]

    return feature_lst.mean(dim=0)


def get_oic_score(cas_sigmoid_fuse, start, end, delta=0.25):
    length = end - start + 1

    inner_score = torch.mean(cas_sigmoid_fuse[start:end+1])
    
    outer_s = max(0, int(start - delta * length))
    outer_e = min(int(cas_sigmoid_fuse.shape[0] - 1), int(end + delta * length))

    outer_seg = list(range(outer_s, start)) + list(range(end + 1, outer_e + 1))

    if len(outer_seg) == 0:
        outer_score = 0
    else:
        outer_score = torch.mean(cas_sigmoid_fuse[outer_seg])

    return inner_score - outer_score


def select_seed_act_score(cas_sigmoid_fuse, point_anno):
    point_anno_agnostic = point_anno.max(dim=2)[0]
    bkg_seed = torch.zeros_like(point_anno_agnostic)
    act_seed = point_anno.clone().detach()

    bkg_thresh = 0.95
    bkg_score = cas_sigmoid_fuse[:,:,-1]

    for b in range(point_anno.shape[0]):
        act_idx = torch.nonzero(point_anno_agnostic[b]).squeeze(1) # index of point
        if act_idx.numel() == 0:
            continue
        """ most left """
        if act_idx[0] > 0:
            bkg_score_tmp = bkg_score[b,:act_idx[0]]
            idx_tmp = bkg_seed[b,:act_idx[0]]
            idx_tmp[bkg_score_tmp >= bkg_thresh] = bkg_score_tmp.max().detach()

            if idx_tmp.sum() >= 1:
                start_index = idx_tmp.nonzero().squeeze(1)[-1]
                idx_tmp[:start_index] = bkg_score_tmp.max().detach()
            else:
                max_index = bkg_score_tmp.argmax(dim=0)
                idx_tmp[:max_index+1] = bkg_score_tmp.max().detach()

            """ pseudo action point selection """
            for j in range(act_idx[0] - 1, -1, -1):
                if bkg_score[b][j] <= torch.max(cas_sigmoid_fuse[b][j][:-1]) and bkg_seed[b][j] < 1:
                    act_seed[b, j] = cas_sigmoid_fuse[b, j]
                    # act_anno[b, j] = act_anno[b, act_idx[0]]
                else:
                    break

        """ most right """
        if act_idx[-1] < (point_anno.shape[1] - 1):
            bkg_score_tmp = bkg_score[b,act_idx[-1]+1:]
            idx_tmp = bkg_seed[b,act_idx[-1]+1:]
            idx_tmp[bkg_score_tmp >= bkg_thresh] = bkg_score_tmp.max().detach()

            if idx_tmp.sum() >= 1:
                start_index = idx_tmp.nonzero().squeeze(1)[0]
                idx_tmp[start_index:] = bkg_score_tmp.max().detach()
            else:
                max_index = bkg_score_tmp.argmax(dim=0)
                idx_tmp[max_index:] = bkg_score_tmp.max().detach()

            """ pseudo action point selection """
            for j in range(act_idx[-1] + 1, point_anno.shape[1]):
                if bkg_score[b][j] <= torch.max(cas_sigmoid_fuse[b][j][:-1]) and bkg_seed[b][j] < 1:
                    act_seed[b, j] = cas_sigmoid_fuse[b, j]
                    # act_anno[b, j] = act_anno[b, act_idx[-1]]
                else:
                    break
            
        """ between two instances """
        for i in range(len(act_idx) - 1):
            if act_idx[i+1] - act_idx[i] <= 1:
                continue

            bkg_score_tmp = bkg_score[b,act_idx[i]+1:act_idx[i+1]] #B T 1
            idx_tmp = bkg_seed[b,act_idx[i]+1:act_idx[i+1]] #B T C+1
            idx_tmp[bkg_score_tmp >= bkg_thresh] = bkg_score_tmp.max().detach()

            if idx_tmp.sum() >= 2: # 多个背景点
                start_index = idx_tmp.nonzero().squeeze(1)[0]
                end_index = idx_tmp.nonzero().squeeze(1)[-1]
                idx_tmp[start_index+1:end_index] = bkg_score_tmp.max().detach()                                   
            else:
                max_index = bkg_score_tmp.argmax(dim=0)
                idx_tmp[max_index] = bkg_score_tmp.max().detach()

            """ pseudo action point selection """
            #右边
            for j in range(act_idx[i] + 1, act_idx[i+1]): # 两个point实例之间
                if bkg_score[b][j] <= torch.max(cas_sigmoid_fuse[b][j][:-1]) and bkg_seed[b][j] < 1: # 背景点小于point实例的分数
                    act_seed[b, j] = cas_sigmoid_fuse[b, j]
                    # act_anno[b, j] = act_anno[b, act_idx[i]]
                else:
                    break
            #左边
            for j in range(act_idx[i+1] - 1, act_idx[i], -1):
                if bkg_score[b][j] <= torch.max(cas_sigmoid_fuse[b][j][:-1]) and bkg_seed[b][j] < 1:
                    act_seed[b, j] = cas_sigmoid_fuse[b, j]
                    # act_anno[b, j] = act_anno[b, act_idx[i+1]]
                else:
                    break
    return act_seed, bkg_seed
def gaussian_smoothing(S, r=0.25):
   
    B, T, C = S.shape
    t = torch.arange(T, device=S.device).float()
    kernel = torch.exp(-((t[:, None] - t[None, :]) ** 2) / (2 * r ** 2)) / torch.sqrt(2 * torch.tensor(3.1415926, device=S.device) * r ** 2)
    kernel = kernel.clamp(min=1e-5)
    kernel = kernel / kernel.sum(dim=1, keepdim=True)  # 归一化
    smoothed_S = torch.zeros_like(S)
    for b in range(B):
        for c in range(C):
            smoothed_S[b, :, c] = torch.matmul(kernel, S[b, :, c].unsqueeze(-1)).squeeze(-1)
    smoothed_S = smoothed_S.clamp(min=1e-5)
    return smoothed_S
def BSPG(point_labels, sentiment_scores=None, window_size=7, beta=0.6,
         background_threshold=0.95):
    """Generate the boundary-aware pseudo label from Eq. (7)--(8).

    ``point_labels`` contains only the annotated sentiment points and has
    shape ``[B, T, C]``.  The returned pseudo label has an additional
    non-sentiment channel and shape ``[B, T, C+1]``.

    Around an annotated point ``t_p``, Eq. (7) gives

        g_t = eta + (1-eta) * (1 - |t-t_p| / h), with h=window_size and eta=beta.

    The sentiment class receives ``g_t`` and the non-sentiment class receives
    ``1-g_t``.  Following Eq. (8), a location whose predicted non-sentiment
    confidence exceeds ``background_threshold`` is kept as non-sentiment.
    Overlapping windows are merged by retaining the strongest class target.
    """
    if point_labels.ndim != 3:
        raise ValueError("point_labels must have shape [B,T,C]")
    h, eta = window_size, beta
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0,1]")

    batch_size, time_steps, num_classes = point_labels.shape
    pseudo_labels = point_labels.new_zeros(
        (batch_size, time_steps, num_classes + 1)
    )
    supervised_window = torch.zeros(
        (batch_size, time_steps), dtype=torch.bool, device=point_labels.device
    )

    # A point annotation is represented by the dominant class value (0.9 in
    # the released labels).  Values such as 0.1 are label smoothing entries,
    # not additional annotated points.
    point_strength, point_class = point_labels.max(dim=-1)
    point_mask = point_strength > 0.5

    for batch_index in range(batch_size):
        for point_index in torch.nonzero(point_mask[batch_index], as_tuple=False).flatten():
            point_index = int(point_index.item())
            class_index = int(point_class[batch_index, point_index].item())
            start = max(0, point_index - h)
            stop = min(time_steps, point_index + h + 1)
            offsets = torch.arange(start, stop, device=point_labels.device)
            g_t = eta + (1.0 - eta) * (
                1.0 - (offsets - point_index).abs().to(point_labels.dtype) / h
            )
            supervised_window[batch_index, start:stop] = True
            pseudo_labels[batch_index, start:stop, class_index] = torch.maximum(
                pseudo_labels[batch_index, start:stop, class_index], g_t
            )

    foreground_strength = pseudo_labels[..., :-1].max(dim=-1).values
    pseudo_labels[..., -1] = (1.0 - foreground_strength) * supervised_window

    if sentiment_scores is not None:
        if sentiment_scores.shape != pseudo_labels.shape:
            raise ValueError("sentiment_scores must have shape [B,T,C+1]")
        confident_background = (
            (sentiment_scores[..., -1] >= background_threshold) & supervised_window
        )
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
    """Experimental local BSPG augmentation of legacy dynamic pseudo labels.

    Keep distant dynamic seeds and annotated soft labels unchanged. Only merge
    foreground smoothing; do not turn unobserved times into zero supervision.
    This hybrid is not a literal implementation of paper Eq. (8).
    """
    h, eta = 7, 0.6
    g_smooth = BSPG(point_labels, scores.detach(), window_size=h, beta=eta,
                    background_threshold=0.95)
    annotated = point_labels.gt(0.5).any(dim=-1)
    support = g_smooth[..., :-1].gt(0).any(dim=-1) & ~annotated
    merged = act_seed.clone()
    foreground = torch.maximum(act_seed[..., :-1], g_smooth[..., :-1])
    merged[..., :-1] = torch.where(support.unsqueeze(-1), foreground,
                                   act_seed[..., :-1])
    merged[..., -1] = torch.where(support, torch.zeros_like(merged[..., -1]),
                                  merged[..., -1])
    background = bkg_seed.clone().masked_fill(support, 0)
    return merged, background

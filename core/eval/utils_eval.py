# 评测工具改编自 ActivityNet 官方仓库。
# 代码来源 https://github.com/activitynet/ActivityNet

import json
import urllib.request

import numpy as np

API = 'http://ec2-52-11-11-89.us-west-2.compute.amazonaws.com/challenge17/api.py'


def get_blocked_videos(api=API):
    api_url = '{}?action=get_blocked'.format(api)
    request = urllib.request.Request(api_url)
    response = urllib.request.urlopen(request)
    return json.loads(response.read().decode('utf-8'))


def interpolated_prec_rec(prec, rec):
    """按 VOC 2011 的插值规则，从右向左取精确率最大值，在召回率变化处积分。"""
    precision_envelope = np.hstack([[0], prec, [0]])
    padded_recall = np.hstack([[0], rec, [1]])
    for index in range(len(precision_envelope) - 1)[::-1]:
        precision_envelope[index] = max(precision_envelope[index], precision_envelope[index + 1])
    recall_changes = np.where(padded_recall[1::] != padded_recall[0:-1])[0] + 1
    ap = np.sum(
        (padded_recall[recall_changes] - padded_recall[recall_changes - 1])
        * precision_envelope[recall_changes]
    )
    return ap


def segment_iou(target_segment, candidate_segments):
    """计算一个目标片段与所有候选片段的时间交并比（tIoU）。
    目标片段给出起止时间，候选片段每行一对起止时间，返回每个候选的交并比。"""
    overlap_start = np.maximum(target_segment[0], candidate_segments[:, 0])
    overlap_end = np.minimum(target_segment[1], candidate_segments[:, 1])
    # 不相交的片段按零交集处理。
    intersection = (overlap_end - overlap_start).clip(0)
    # 并集时长等于两段时长之和减去交集时长。
    union = (
        (candidate_segments[:, 1] - candidate_segments[:, 0])
        + (target_segment[1] - target_segment[0]) - intersection
    )
    overlap_ratios = intersection.astype(float) / union
    return overlap_ratios


def wrapper_segment_iou(target_segments, candidate_segments):
    """计算两组片段的时间交并比矩阵，每行对应一个候选片段，每列对应一个目标片段。"""
    if candidate_segments.ndim != 2 or target_segments.ndim != 2:
        raise ValueError('Dimension of arguments is incorrect')

    candidate_count, target_count = candidate_segments.shape[0], target_segments.shape[0]
    overlap_matrix = np.empty((candidate_count, target_count))
    for target_index in range(target_count):
        overlap_matrix[:, target_index] = segment_iou(
            target_segments[target_index, :], candidate_segments
        )

    return overlap_matrix

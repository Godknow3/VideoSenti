# 时序检测评测改编自 ActivityNet 官方仓库。
# 代码来源 https://github.com/activitynet/ActivityNet

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .utils_eval import get_blocked_videos
from .utils_eval import interpolated_prec_rec
from .utils_eval import segment_iou

import warnings
warnings.filterwarnings("ignore", message="numpy.dtype size changed")
warnings.filterwarnings("ignore", message="numpy.ufunc size changed")


class ANETdetection(object):
    GROUND_TRUTH_FIELDS = ['database']
    PREDICTION_FIELDS = ['results', 'version', 'external_data']

    def __init__(self, ground_truth_filename=None, prediction_filename=None,
                 ground_truth_fields=GROUND_TRUTH_FIELDS,
                 prediction_fields=PREDICTION_FIELDS,
                 tiou_thresholds=np.linspace(0.5, 0.95, 10),
                 subset='validation', verbose=False,
                 check_status=False, video_ids=None):
        if not ground_truth_filename:
            raise IOError('Please input a valid ground truth file.')
        if not prediction_filename:
            raise IOError('Please input a valid prediction file.')
        self.video_ids = None if video_ids is None else set(video_ids)
        self.subset = subset
        self.tiou_thresholds = tiou_thresholds
        self.verbose = verbose
        self.gt_fields = ground_truth_fields
        self.pred_fields = prediction_fields
        self.ap = None
        self.check_status = check_status
        # 按需排除服务器标记为不可用的视频。

        if self.check_status:
            self.blocked_videos = get_blocked_videos()
        else:
            self.blocked_videos = list()

        # 先确定标注中存在的类别，再读取相应的预测。
        self.ground_truth, self.activity_index = self._import_ground_truth(
            ground_truth_filename)
        if not self.activity_index:
            raise ValueError("No ground truth segments in evaluation split")
        self.prediction = self._import_prediction(prediction_filename)

        if self.verbose:
            print ('[INIT] Loaded annotations from {} subset.'.format(subset))
            annotation_count = len(self.ground_truth)
            print ('\tNumber of ground truth instances: {}'.format(annotation_count))
            prediction_count = len(self.prediction)
            print ('\tNumber of predictions: {}'.format(prediction_count))
            print ('\tFixed threshold for tiou score: {}'.format(self.tiou_thresholds))

    def _import_ground_truth(self, ground_truth_filename):
        """读取评测范围内的标注，返回视频编号、起止时间、类别组成的表及类别映射。"""
        with open(ground_truth_filename, 'r') as fobj:
            data = json.load(fobj)
        if not all([field in data.keys() for field in self.gt_fields]):
            raise IOError('Please input a valid ground truth file.')

        # 显式指定视频列表时，优先使用该列表划分评测范围。
        activity_index, class_id = {}, 0
        video_ids, start_times, end_times, class_ids = [], [], [], []
        for video_id, video_info in data['database'].items():
            if self.video_ids is not None:
                if video_id not in self.video_ids:
                    continue
            elif self.subset != video_info['subset']:
                continue
            if video_id in self.blocked_videos:
                continue
            for annotation in video_info['annotations']:
                if annotation['label'] not in activity_index:
                    activity_index[annotation['label']] = class_id
                    class_id += 1
                video_ids.append(video_id)
                start_times.append(float(annotation['segment'][0]))
                end_times.append(float(annotation['segment'][1]))
                class_ids.append(activity_index[annotation['label']])

        ground_truth = pd.DataFrame({'video-id': video_ids,
                                     't-start': start_times,
                                     't-end': end_times,
                                     'label': class_ids})
        if self.verbose:
            print(activity_index)
        return ground_truth, activity_index

    def _import_prediction(self, prediction_filename):
        """读取预测片段，保留待评测视频的起止时间、类别和置信度。"""
        with open(prediction_filename, 'r') as fobj:
            data = json.load(fobj)
        if not all([field in data.keys() for field in self.pred_fields]):
            raise IOError('Please input a valid prediction file.')

        video_ids, start_times, end_times = [], [], []
        class_ids, scores = [], []
        for video_id, predictions in data['results'].items():
            if self.video_ids is not None and video_id not in self.video_ids:
                continue
            if video_id in self.blocked_videos:
                continue
            for result in predictions:
                if result['label'] not in self.activity_index:
                    continue  # 仅对当前划分中有标注的类别计算 AP。
                label = self.activity_index[result['label']]
                video_ids.append(video_id)
                start_times.append(float(result['segment'][0]))
                end_times.append(float(result['segment'][1]))
                class_ids.append(label)
                scores.append(result['score'])
        prediction = pd.DataFrame({'video-id': video_ids,
                                   't-start': start_times,
                                   't-end': end_times,
                                   'label': class_ids,
                                   'score': scores})
        return prediction

    def _get_predictions_with_label(self, prediction_by_label, label_name, cidx):
        """取出指定类别的预测。若该类没有预测，返回空表。"""
        try:
            return prediction_by_label.get_group(cidx).reset_index(drop=True)
        except:
            if self.verbose:
                print ('Warning: No predictions of label \'%s\' were provdied.' % label_name)
            return pd.DataFrame()

    def wrapper_compute_average_precision(self):
        """分别计算各时间交并比（tIoU）阈值下每个类别的 AP、精确率和召回率。"""
        ap = np.zeros((len(self.tiou_thresholds), len(self.activity_index)))
        precision = np.zeros((len(self.tiou_thresholds), len(self.activity_index)))
        recall = np.zeros((len(self.tiou_thresholds), len(self.activity_index)))

        # 先按类别分组，避免逐类重复扫描整张表。
        ground_truth_by_label = self.ground_truth.groupby('label')
        prediction_by_label = self.prediction.groupby('label')

        results = Parallel(n_jobs=1)(
                    delayed(compute_average_precision_detection)(
                        ground_truth=ground_truth_by_label.get_group(class_id).reset_index(drop=True),
                        prediction=self._get_predictions_with_label(prediction_by_label, label_name, class_id),
                        tiou_thresholds=self.tiou_thresholds,
                    ) for label_name, class_id in self.activity_index.items())

        for result_index, class_id in enumerate(self.activity_index.values()):
            ap[:, class_id], precision[:, class_id], recall[:, class_id] = results[result_index]
        return ap, precision, recall

    def evaluate(self):
        """先对各类别的 AP 求平均得到每个阈值的 mAP，再对阈值求平均。
        同时返回分类别 AP、精确率、召回率和 F2 分数。"""
        self.ap, self.pr, self.rc = self.wrapper_compute_average_precision()
        self.pr = self.pr.mean(axis=1)
        self.rc = self.rc.mean(axis=1)
        f2_denominator = 4 * self.pr + self.rc
        self.f2 = np.divide(
            5 * self.pr * self.rc, f2_denominator,
            out=np.zeros_like(f2_denominator), where=f2_denominator > 0
        )
        self.mAP = self.ap.mean(axis=1)
        self.cAP = self.ap.mean(axis=0)
        self.average_mAP = self.mAP.mean()

        if self.verbose:
            print ('[RESULTS] Performance on ActivityNet detection task.')
            print ('Average-mAP: {}'.format(self.average_mAP))

        return self.mAP, self.average_mAP, [self.cAP, self.pr, self.rc, self.f2]


def compute_average_precision_detection(ground_truth, prediction, tiou_thresholds=np.linspace(0.5, 0.95, 10)):
    """计算单个类别在各个 tIoU 阈值下的 AP、平均精确率与平均召回率。
    按预测得分降序匹配同一视频内的标注。每个阈值独立记录已匹配的标注，
    每次优先选取满足阈值且尚未命中的最大重叠片段。"""
    ap = np.zeros(len(tiou_thresholds))
    if prediction.empty:
        return ap, ap.copy(), ap.copy()

    reference_count = len(ground_truth)
    if not reference_count:
        raise ValueError("AP requires at least one reference segment")
    # 按视频缓存标注行号，避免逐次查询数据表时将整数索引转换为浮点数。
    indices_by_video = ground_truth.groupby("video-id").indices
    reference_bounds = ground_truth[["t-start","t-end"]].to_numpy(dtype=float)
    score_order = prediction["score"].to_numpy().argsort()[::-1]
    prediction_videos = prediction["video-id"].to_numpy()
    predicted_bounds = prediction[["t-start","t-end"]].to_numpy(dtype=float)
    matched = np.zeros((len(tiou_thresholds), reference_count), dtype=bool)
    true_positives = np.zeros((len(tiou_thresholds), len(prediction)))
    for rank, prediction_index in enumerate(score_order):
        reference_indices = indices_by_video.get(prediction_videos[prediction_index])
        if reference_indices is None:
            continue
        overlaps = segment_iou(predicted_bounds[prediction_index], reference_bounds[reference_indices])
        overlap_order = overlaps.argsort()[::-1]
        for level_index, threshold in enumerate(tiou_thresholds):
            for local_index in overlap_order:
                if overlaps[local_index] < threshold:
                    break
                reference_index = reference_indices[local_index]
                if not matched[level_index, reference_index]:
                    true_positives[level_index, rank] = 1
                    matched[level_index, reference_index] = True
                    break
    false_positives = 1 - true_positives

    cumulative_tp = np.cumsum(true_positives, axis=1).astype(float)
    cumulative_fp = np.cumsum(false_positives, axis=1).astype(float)
    recall_cumsum = cumulative_tp / reference_count
    precision_cumsum = cumulative_tp / (cumulative_tp + cumulative_fp)

    for threshold_index in range(len(tiou_thresholds)):
        ap[threshold_index] = interpolated_prec_rec(
            precision_cumsum[threshold_index, :], recall_cumsum[threshold_index, :]
        )


    return ap, np.mean(precision_cumsum, axis=1), np.mean(recall_cumsum, axis=1)

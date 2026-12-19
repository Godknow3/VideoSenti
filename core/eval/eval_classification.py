import json

import numpy as np
import pandas as pd

from .utils_eval import get_blocked_videos
from .utils_eval import interpolated_prec_rec


class ANETclassification(object):
    GROUND_TRUTH_FIELDS = ['database']
    PREDICTION_FIELDS = ['results', 'version', 'external_data']

    def __init__(self, ground_truth_filename=None, prediction_filename=None,
                 ground_truth_fields=GROUND_TRUTH_FIELDS,
                 prediction_fields=PREDICTION_FIELDS,
                 subset='validation', verbose=False, top_k=3,
                 check_status=True):
        if not ground_truth_filename:
            raise IOError('Please input a valid ground truth file.')
        if not prediction_filename:
            raise IOError('Please input a valid prediction file.')
        self.subset = subset
        self.verbose = verbose
        self.gt_fields = ground_truth_fields
        self.pred_fields = prediction_fields
        self.top_k = top_k
        self.ap = None
        self.hit_at_k = None
        self.check_status = check_status
        # 按需排除服务器标记为不可用的视频。
        if self.check_status:
            self.blocked_videos = get_blocked_videos()
        else:
            self.blocked_videos = list()
        # 先从标注建立类别编号，再用相同的编号读取预测。
        self.ground_truth, self.activity_index = self._import_ground_truth(
            ground_truth_filename)
        self.prediction = self._import_prediction(prediction_filename)

        if self.verbose:
            print('[INIT] Loaded annotations from {} subset.'.format(subset))
            annotation_count = len(self.ground_truth)
            print('\tNumber of ground truth instances: {}'.format(annotation_count))
            prediction_count = len(self.prediction)
            print('\tNumber of predictions: {}'.format(prediction_count))

    def _import_ground_truth(self, ground_truth_filename):
        """读取指定子集的标注，按视频和类别去重，返回标注表与类别编号。"""
        with open(ground_truth_filename, 'r') as fobj:
            data = json.load(fobj)
        if not all([field in data.keys() for field in self.gt_fields]):
            raise IOError('Please input a valid ground truth file.')

        activity_index, class_id = {}, 0
        video_ids, class_ids = [], []
        for video_id, video_info in data['database'].items():
            if self.subset != video_info['subset']:
                continue
            if video_id in self.blocked_videos:
                continue
            for annotation in video_info['annotations']:
                if annotation['label'] not in activity_index:
                    activity_index[annotation['label']] = class_id
                    class_id += 1
                video_ids.append(video_id)
                class_ids.append(activity_index[annotation['label']])
        ground_truth = pd.DataFrame({'video-id': video_ids,
                                     'label': class_ids})
        ground_truth = ground_truth.drop_duplicates().reset_index(drop=True)
        return ground_truth, activity_index

    def _import_prediction(self, prediction_filename):
        """读取预测结果，用标注中的类别编号记录各视频的预测分数。"""
        with open(prediction_filename, 'r') as fobj:
            data = json.load(fobj)
        if not all([field in data.keys() for field in self.pred_fields]):
            raise IOError('Please input a valid prediction file.')

        video_ids, class_ids, scores = [], [], []
        for video_id, predictions in data['results'].items():
            if video_id in self.blocked_videos:
                continue
            for result in predictions:
                label = self.activity_index[result['label']]
                video_ids.append(video_id)
                class_ids.append(label)
                scores.append(result['score'])
        prediction = pd.DataFrame({'video-id': video_ids,
                                   'label': class_ids,
                                   'score': scores})
        return prediction

    def wrapper_compute_average_precision(self):
        """分别计算当前子集中各类别的平均精度（AP）。"""
        ap = np.zeros(len(self.activity_index.items()))
        for _class_name, class_id in self.activity_index.items():
            reference_mask = self.ground_truth['label'] == class_id
            prediction_mask = self.prediction['label'] == class_id
            ap[class_id] = compute_average_precision_classification(
                self.ground_truth.loc[reference_mask].reset_index(drop=True),
                self.prediction.loc[prediction_mask].reset_index(drop=True))
        return ap

    def evaluate(self):
        """返回各类别的 AP 及其算术平均值（mAP）。"""
        ap = self.wrapper_compute_average_precision()
        if self.verbose:
            print('[RESULTS] Performance on ActivityNet untrimmed video '
                   'classification task.')
            print('\tMean Average Precision: {}'.format(ap.mean()))
        self.ap = ap
        self.mAP = ap.mean()
        return self.ap, self.mAP


def compute_average_precision_classification(ground_truth, prediction):
    """按视频匹配同一类别的标注和预测，计算插值平均精度。
    标注表包含 video-id 和 label，预测表还需提供 score。"""
    reference_count = float(len(ground_truth))
    matched_rank = np.ones(len(ground_truth)) * -1
    # 按置信度从高到低匹配，同一视频的同类标注只能命中一次。
    score_order = prediction['score'].values.argsort()[::-1]
    prediction = prediction.loc[score_order].reset_index(drop=True)

    true_positives = np.zeros(len(prediction))
    false_positives = np.zeros(len(prediction))

    for rank in range(len(prediction)):
        candidate = prediction.loc[rank]
        reference_mask = ground_truth['video-id'] == candidate['video-id']
        if not reference_mask.any():
            false_positives[rank] = 1
            continue
        video_references = ground_truth.loc[reference_mask].reset_index()
        if matched_rank[video_references['index']] >= 0:
            false_positives[rank] = 1
        else:
            true_positives[rank] = 1
            matched_rank[video_references['index']] = rank

    # 按排名累加命中和误报数量，得到精确率与召回率曲线。
    true_positives = np.cumsum(true_positives).astype(float)
    false_positives = np.cumsum(false_positives).astype(float)
    recall = true_positives / reference_count
    precision = true_positives / (true_positives + false_positives)
    return interpolated_prec_rec(precision, recall)


def compute_video_hit_at_k(ground_truth, prediction, top_k=3, avg=False):
    """计算各视频前 K 个预测的命中率，沿用 Karpathy 等人（CVPR 2014）的评测思路。
    默认命中任一标注类别即记为 1。启用 avg 时，按命中标注类别的比例计分。"""
    video_ids = np.unique(ground_truth['video-id'].values)
    hit_rates = np.zeros(video_ids.size)
    for video_index, video_id in enumerate(video_ids):
        prediction_mask = prediction['video-id'] == video_id
        if not prediction_mask.any():
            continue
        video_predictions = prediction.loc[prediction_mask].reset_index(drop=True)
        # 仅保留当前视频得分最高的前 K 个预测。
        score_order = video_predictions['score'].values.argsort()[::-1][:top_k]
        video_predictions = video_predictions.loc[score_order].reset_index(drop=True)
        predicted_labels = video_predictions['label'].tolist()
        reference_mask = ground_truth['video-id'] == video_id
        reference_labels = ground_truth.loc[reference_mask]['label'].tolist()
        hit_rates[video_index] = np.mean([1 if label in predicted_labels else 0
                                       for label in reference_labels])
        if not avg:
            hit_rates[video_index] = np.ceil(hit_rates[video_index])
    return float(hit_rates.mean())
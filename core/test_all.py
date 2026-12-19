import torch
import torch.nn as nn
import numpy as np
import utils
import os
import json
from train import *
from eval.eval_detection import ANETdetection


def save_tensor(tensor, dir_name, vid_name, prefix, fmt="%.6f"):
    values = tensor.detach().cpu().numpy()

    # 单个视频保存为文本时去掉大小为 1 的批次维度。
    if values.ndim >= 3 and values.shape[0] == 1:
        values = values.squeeze(0)
    if values.ndim not in (1, 2):
        raise ValueError(f"不支持的张量维度 {values.ndim}，期望1D或2D数据")
    os.makedirs(dir_name, exist_ok=True)
    save_path = os.path.join(dir_name, f"{vid_name}_{prefix}.txt")
    np.savetxt(save_path, values, fmt=fmt)
    print(f"[{prefix}] 特征保存至 {save_path} (shape: {values.shape})")


def test(net, config, logger, test_loader, test_info, step, model_file=None):
    # 逐视频推理，从类别响应和前景分数生成候选片段，按类别去重后评测。
    with torch.no_grad():
        # 推理时关闭随机丢弃，批归一化使用训练时积累的统计量。
        net.eval()
        device = next(net.parameters()).device
        if model_file is not None:
            net.load_state_dict(torch.load(model_file, map_location=device, weights_only=True))

        predictions = {}
        predictions['version'] = 'VERSION 1.3'
        predictions['results'] = {}
        predictions['external_data'] = {'used': True, 'details': 'Features from I3D Network'}
        with open(os.path.join(config.data_path, 'fps_dict.json')) as fps_file:
            fps_dict = json.load(fps_file)
        correct_videos = 0.0
        total_videos = 0.0

        video_iterator = iter(test_loader)

        for _video_index in range(len(test_loader.dataset)):

            _, inputs, video_labels, _, _, video_names, aligned_length, _ = next(video_iterator)
            inputs = [modality.to(device) for modality in inputs]
            video_labels = video_labels.to(device)

            aligned_length = aligned_length[0].cpu().item()

            num_segments = inputs[0].shape[1]

            # 每次输入一段视频，不传入真实标签。视频级分数 v_c 为 [1, C]。
            # 逐帧响应 p_tilde 为 [1, T, C+1]，前 C 列经过背景抑制，最后一列为背景分数。
            # 情感显著性 g_sent 和中间特征随网络返回，候选边界由逐帧响应确定。
            video_scores, temporal_scores, _, saliency = net(inputs)

            if not torch.isfinite(temporal_scores).all() or not torch.isfinite(video_scores).all():
                raise FloatingPointError(f"Nonfinite scores for {video_names[0]}")
            fps = float(fps_dict[video_names[0]])
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid FPS for {video_names[0]}: {fps}")
            # 前景分数为 1 减去背景分数，所有类别共用。其余通道保留各类情感响应。
            foreground_scores = 1 - temporal_scores[:, :, -1].unsqueeze(2)
            temporal_scores = temporal_scores[:, :, :-1]

            target_labels = video_labels.cpu().data.numpy()
            class_scores = video_scores[0].cpu().data.numpy()

            # 视频级准确率要求该视频所有类别的预测均与标注一致。
            predicted_labels = np.zeros_like(class_scores)
            predicted_labels[np.where(class_scores < config.class_thresh)] = 0
            predicted_labels[np.where(class_scores >= config.class_thresh)] = 1

            if predicted_labels.sum() == 0:
                predicted_labels[np.argmax(class_scores)] = 1

            matching_classes = np.sum(target_labels == predicted_labels, axis=1)

            correct_videos += np.sum((matching_classes == config.num_classes).astype(np.float32))
            total_videos += matching_classes.shape[0]

            class_responses = temporal_scores

            # 保留达到阈值的所有情感类别。若全部低于阈值，则取分数最高的一类。
            selected_classes = np.where(class_scores >= config.class_thresh)[0]

            if len(selected_classes) == 0:
                selected_classes = np.array([np.argmax(class_scores)])

            # 按原始类别编号取出对应列，保留编号以便将候选映射回情感类别。
            selected_responses = class_responses[0].cpu().numpy()[:, selected_classes]
            selected_responses = np.reshape(selected_responses, (num_segments, -1, 1))

            # 沿时间轴插值，默认将每个特征步细分为 24 格。
            selected_responses = utils.upgrade_resolution(selected_responses, config.scale)

            proposals_by_class = {}

            # 为各类复制同一条前景曲线，后续按各自的类别响应评分。
            foreground_scores = foreground_scores.expand((-1, -1, config.num_classes))
            foreground_curves = foreground_scores[0].cpu().data.numpy()[:, selected_classes]
            foreground_curves = np.reshape(foreground_curves, (num_segments, -1, 1))
            foreground_curves = utils.upgrade_resolution(foreground_curves, config.scale)

            # 第一路对每类激活序列（CAS）逐个应用阈值，分别生成候选。
            for threshold_index in range(len(config.act_thresh_cas)):
                scoring_curves = selected_responses.copy()

                # 清零低于阈值的响应，等于正阈值的位置保留。
                below_threshold = np.where(scoring_curves[:, :, 0] < config.act_thresh_cas[threshold_index])
                scoring_curves[below_threshold] = 0

                # 收集各类激活位置，评分函数再把连续位置合并为片段。
                active_by_class = []
                for class_index in range(len(selected_classes)):
                    active_positions = np.where(scoring_curves[:, class_index, 0] > 0)
                    active_by_class.append(active_positions)

                # 此路用阈值处理后的类别响应计算区间内外的平均分。
                proposals = utils.get_proposal_oic(
                    active_by_class,
                    scoring_curves,
                    class_scores,
                    selected_classes,
                    config.scale,
                    aligned_length,
                    fps,
                    num_segments,
                )

                for group_index in range(len(proposals)):
                    class_id = proposals[group_index][0][0]

                    if class_id not in proposals_by_class.keys():
                        proposals_by_class[class_id] = []

                    proposals_by_class[class_id] += proposals[group_index]
            # 第二路用各类共享的前景曲线划定候选边界。
            for threshold_index in range(len(config.act_thresh_agnostic)):
                # 只对前景曲线应用阈值，评分时保留完整的类别响应。
                scoring_curves = selected_responses.copy()

                thresholded_foreground = foreground_curves.copy()

                below_threshold = np.where(
                    thresholded_foreground[:, :, 0] < config.act_thresh_agnostic[threshold_index]
                )
                thresholded_foreground[below_threshold] = 0

                active_by_class = []
                for class_index in range(len(selected_classes)):
                    active_positions = np.where(thresholded_foreground[:, class_index, 0] > 0)
                    active_by_class.append(active_positions)

                proposals = utils.get_proposal_oic(
                    active_by_class,
                    scoring_curves,
                    class_scores,
                    selected_classes,
                    config.scale,
                    aligned_length,
                    fps,
                    num_segments,
                )

                for group_index in range(len(proposals)):
                    class_id = proposals[group_index][0][0]

                    if class_id not in proposals_by_class.keys():
                        proposals_by_class[class_id] = []

                    proposals_by_class[class_id] += proposals[group_index]

            # 汇合两路候选，只对同一类别的重叠片段做非极大值抑制。
            final_proposals = []
            for class_id in proposals_by_class.keys():
                final_proposals.append(utils.nms(proposals_by_class[class_id], thresh=0.5))

            final_proposals = [
                final_proposals[group_index][proposal_index]
                for group_index in range(len(final_proposals))
                for proposal_index in range(len(final_proposals[group_index]))
            ]

            # 每项依次记录情感类别、候选排序得分和起止时间（秒）。
            predictions['results'][video_names[0]] = utils.result2json(final_proposals)

        video_accuracy = correct_videos / total_videos
        logger.log_value("acc/video_exact", video_accuracy, step)

        json_path = os.path.join(config.output_path, 'temp_result.json')
        with open(json_path, 'w') as prediction_file:
            json.dump(predictions, prediction_file)
            prediction_file.close()

        # 预测写入文件后，再用真实区间标注计算定位指标。
        tiou_thresholds = np.linspace(0.1, 0.3, 5)
        evaluator = ANETdetection(
            config.gt_path,
            json_path,
            subset=config.split,
            tiou_thresholds=tiou_thresholds,
            video_ids=test_loader.dataset.vid_list,
            verbose=False,
            check_status=False,
        )
        mean_ap, _, metrics = evaluator.evaluate()
        class_ap, _, prefix_recall, prefix_f2 = metrics
        class_indices = evaluator.activity_index
        class_ap = [
            class_ap[class_indices[label]] if label in class_indices else None for label in ('n', 'p')
        ]
        print("mAP", mean_ap, "legacy mean prefix recall", prefix_recall, "legacy F2", prefix_f2)
        details = dict(
            split=config.split,
            step=step,
            tiou=tiou_thresholds.tolist(),
            mAP=mean_ap.tolist(),
            mean_mAP=float(mean_ap.mean()),
            per_class_AP={
                class_name: evaluator.ap[:, class_index].tolist()
                for class_name, class_index in class_indices.items()
            },
            prefix_recall=prefix_recall.tolist(),
            prefix_F2=prefix_f2.tolist(),
            video_accuracy=float(video_accuracy),
        )
        with open(
            os.path.join(config.output_path, "evaluation.jsonl"), "a", encoding="utf8"
        ) as evaluation_file:
            print(json.dumps(details, allow_nan=False), file=evaluation_file)

        for threshold_index in range(tiou_thresholds.shape[0]):
            logger.log_value(
                'acc/mAP@{:.2f}'.format(tiou_thresholds[threshold_index]), mean_ap[threshold_index], step
            )
            logger.log_value(
                'acc/Rc@{:.2f}'.format(tiou_thresholds[threshold_index]),
                prefix_recall[threshold_index],
                step,
            )

        logger.log_value('acc/Average mAP[0.1:0.3]', mean_ap[:5].mean(), step)
        if class_ap[0] is not None:
            logger.log_value('acc/Average nAP[0.1:0.3]', class_ap[0], step)
        if class_ap[1] is not None:
            logger.log_value('acc/Average pAP[0.1:0.3]', class_ap[1], step)

        test_info["step"].append(step)
        test_info["average_mAP[0.1:0.3]"].append(mean_ap[:5].mean())
        test_info["average_nAP[0.1:0.3]"].append(class_ap[0])
        test_info["average_pAP[0.1:0.3]"].append(class_ap[1])

        for threshold_index in range(tiou_thresholds.shape[0]):
            test_info["mAP@{:.2f}".format(tiou_thresholds[threshold_index])].append(
                mean_ap[threshold_index]
            )
            test_info["Rc@{:.2f}".format(tiou_thresholds[threshold_index])].append(
                prefix_recall[threshold_index]
            )
            test_info["F2@{:.2f}".format(tiou_thresholds[threshold_index])].append(
                prefix_f2[threshold_index]
            )

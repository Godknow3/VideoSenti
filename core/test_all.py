import torch
import torch.nn as nn
import numpy as np
import utils
import os
import json
from train import *
from eval.eval_detection import ANETdetection


def save_tensor(tensor, dir_name, vid_name, prefix, fmt="%.6f"):
    arr = tensor.detach().cpu().numpy()
    
    # 自动维度压缩 (移除批处理维度)
    if arr.ndim >= 3 and arr.shape[0] == 1:  # 假设首维为batch维度
        arr = arr.squeeze(0)
    if arr.ndim not in (1, 2):
        raise ValueError(f"不支持的张量维度 {arr.ndim}，期望1D或2D数据")
    os.makedirs(dir_name, exist_ok=True)
    save_path = os.path.join(dir_name, f"{vid_name}_{prefix}.txt")
    np.savetxt(save_path, arr, fmt=fmt)
    print(f"[{prefix}] 特征保存至 {save_path} (shape: {arr.shape})")
def test(net, config, logger, test_loader, test_info, step, model_file=None):
    # 推理/评估链：多模态特征 -> 网络时间响应 -> 视频级类别筛选
    # -> 两路多阈值候选 -> OIC 评分 -> 按类别 NMS -> 秒级区间 JSON。
    # 以下说明以当前源码为准；评估标签只用于统计，不送入 net(_data)。
    with torch.no_grad():
        # 关闭训练态 Dropout/BatchNorm 行为；no_grad 关闭梯度记录。
        net.eval()
        device = next(net.parameters()).device
        if model_file is not None:
            net.load_state_dict(torch.load(model_file, map_location=device, weights_only=True))

        final_res = {}
        final_res['version'] = 'VERSION 1.3'
        final_res['results'] = {}
        final_res['external_data'] = {'used': True, 'details': 'Features from I3D Network'}
        with open(os.path.join(config.data_path, 'fps_dict.json')) as f:
            fps_dict = json.load(f)
        num_correct = 0.
        num_total = 0.

        load_iter = iter(test_loader)

        for i in range(len(test_loader.dataset)):

            _, _data, _label, _, _, vid_name, vid_num_seg, _ = next(load_iter)
            # if ablation  update _data
            _data = [x.to(device) for x in _data]
            _label = _label.to(device)

            vid_num_seg = vid_num_seg[0].cpu().item()
            
            num_segments = _data[0].shape[1]

            # 测试加载器逐视频处理，B=1；T 是输入特征序列长度。
            # v_c: [1,C]，原始类别响应 Top-K 平均。
            # p_tilde: [1,T,C+1]，前 C 列已做背景抑制，末列为背景。
            # 第三个返回值为中间特征；g_sent 为 [1,T,1] 情感显著性。
            # 当前候选生成不使用中间特征或 g_sent，也不需要真实边界作为输入。
            v_c, p_tilde, _ ,g_sent= net(_data)

            if not torch.isfinite(p_tilde).all() or not torch.isfinite(v_c).all():
                raise FloatingPointError(f"Nonfinite scores for {vid_name[0]}")
            fps = float(fps_dict[vid_name[0]])
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid FPS for {vid_name[0]}: {fps}")
            #video_name = vid_name[0]
            #save_tensor(p_tilde, "CAS_test", video_name, "cas")
            # 分离两路定位信号：类别 CAS 回答“哪里像某类情感”；
            # agnostic_score=1-p_bg 回答“哪里像前景”，不区分正向/负向。
            agnostic_score = 1 - p_tilde[:,:,-1].unsqueeze(2) # B T  1-bkg
            p_tilde = p_tilde[:,:,:-1] # B T fg
            
            label_np = _label.cpu().data.numpy()
            score_np = v_c[0].cpu().data.numpy() # C

            # 这一段只统计视频级多标签分类是否完全正确，不决定时间边界。
            pred_np = np.zeros_like(score_np)
            pred_np[np.where(score_np < config.class_thresh)] = 0
            pred_np[np.where(score_np >= config.class_thresh)] = 1

            if pred_np.sum() == 0:
                pred_np[np.argmax(score_np)] = 1

            correct_pred = np.sum(label_np == pred_np, axis=1)

            num_correct += np.sum((correct_pred == config.num_classes).astype(np.float32))
            num_total += correct_pred.shape[0]

            cas = p_tilde
        
            # 类别筛选：默认阈值 0.5，可同时保留 n/p 两类。
            # 没有类别过阈值时强制保留最高分一类；这只是类别兜底，
            # 不保证后续一定有满足时间阈值的候选区域。
            pred = np.where(score_np >= config.class_thresh)[0]

            if len(pred) == 0:
                pred = np.array([np.argmax(score_np)])

            # 仅保留已选类别：[T,C_selected] -> [T,C_selected,1]。
            # pred 保存原始类别编号，后续必须用它映射回 n/p。
            cas_pred = cas[0].cpu().numpy()[:, pred]
            cas_pred = np.reshape(cas_pred, (num_segments, -1, 1)) # T, C, 1

            # 默认线性插值 24 倍，为阈值边界提供更细的时间网格。
            # 这不会增加原始视频信息；输出长度为 T*scale。
            cas_pred = utils.upgrade_resolution(cas_pred, config.scale)
            
            proposal_dict = {}

            # 同一条前景曲线复制到各类别。第二路因此可为不同情感类别
            # 提供相同的候选边界，但各类别仍用各自 CAS 评分。
            agnostic_score = agnostic_score.expand((-1, -1, config.num_classes))
            agnostic_score_np = agnostic_score[0].cpu().data.numpy()[:, pred]
            agnostic_score_np = np.reshape(agnostic_score_np, (num_segments, -1, 1))
            agnostic_score_np = utils.upgrade_resolution(agnostic_score_np, config.scale)

            # 路径一：按类别 CAS 生成候选。
            # 默认阈值为 0,0.025,...,0.225；每个阈值独立生成一组区域。
            # 低阈值通常覆盖更广，高阈值通常留下较集中的响应区域。
            for i in range(len(config.act_thresh_cas)):
                cas_temp = cas_pred.copy()

                # 小于阈值的值清零；随后取 >0 的位置，等于正阈值的值保留。
                zero_location = np.where(cas_temp[:, :, 0] < config.act_thresh_cas[i])
                cas_temp[zero_location] = 0

                # 此处只收集索引，尚未得到起止区间。
                # get_proposal_oic 内的 grouping 将连续索引分成片段，
                # 如 [2,3,4,8,9] -> [2,3,4] 和 [8,9]。
                seg_list = []
                for c in range(len(pred)):
                    pos = np.where(cas_temp[:, c, 0] > 0)
                    seg_list.append(pos)

                # 注意此路传入阈值清零后的 CAS 参与 OIC 内外评分，
                # 外侧均值可能因清零而降低；不是对原始 CAS 统一评分。
                proposals = utils.get_proposal_oic(seg_list, cas_temp, score_np, pred, config.scale, \
                                vid_num_seg, fps, num_segments)

                for i in range(len(proposals)):
                    class_id = proposals[i][0][0]

                    if class_id not in proposal_dict.keys():
                        proposal_dict[class_id] = []

                    proposal_dict[class_id] += proposals[i]
            # 路径二：按类别无关前景曲线生成候选，默认阈值
            # 为 0.4,0.425,...,0.725。候选按类别汇入同一个 proposal_dict。
            for i in range(len(config.act_thresh_agnostic)):
                # 此路 cas_temp 保留插值后的类别响应，不按前景阈值清零；
                # 阈值仅作用于 agnostic_score_np_temp，用来选择区域。
                # 因此边界来自前景曲线，OIC 评分仍来自各类别 CAS。
                cas_temp = cas_pred.copy()

                agnostic_score_np_temp = agnostic_score_np.copy()

                zero_location = np.where(agnostic_score_np_temp[:, :, 0] < config.act_thresh_agnostic[i])
                agnostic_score_np_temp[zero_location] = 0

                seg_list = []
                for c in range(len(pred)):
                    pos = np.where(agnostic_score_np_temp[:, c, 0] > 0)
                    seg_list.append(pos)

                proposals = utils.get_proposal_oic(seg_list, cas_temp, score_np, pred, config.scale, \
                                vid_num_seg, fps, num_segments)

                for i in range(len(proposals)):
                    class_id = proposals[i][0][0]

                    if class_id not in proposal_dict.keys():
                        proposal_dict[class_id] = []

                    proposal_dict[class_id] += proposals[i]

            # 多阈值、两条路径可能产生大量重叠候选。
            # 按类别独立 NMS：优先保留高分候选，抑制同类高度重叠候选；
            # 不同类别之间不会互相抑制，保留下来的区间也不会被合并。
            final_proposals = []
            for class_id in proposal_dict.keys():
                final_proposals.append(utils.nms(proposal_dict[class_id], thresh=0.5))

            final_proposals = [final_proposals[i][j] for i in range(len(final_proposals)) for j in range(len(final_proposals[i]))]

            # 每项为 label='n'/'p'、候选评分 score、秒级 segment=[start,end]。
            # OIC score 是排序分数，不是经过校准的概率。
            final_res['results'][vid_name[0]] = utils.result2json(final_proposals)

        test_acc = num_correct / num_total
        logger.log_value("acc/video_exact", test_acc, step)

        json_path = os.path.join(config.output_path, 'temp_result.json')
        with open(json_path, 'w') as f:
            json.dump(final_res, f)
            f.close()
        
        # 到这里预测已经完成。以下用 gt.json 计算检测指标并记录日志，
        # 真实标注不参与上述类别选择、阈值边界生成或 NMS。
        tIoU_thresh = np.linspace(0.1, 0.3, 5)
        anet_detection = ANETdetection(config.gt_path, json_path,
                                   subset=config.split, tiou_thresholds=tIoU_thresh,
                                   video_ids=test_loader.dataset.vid_list,
                                   verbose=False, check_status=False)
        mAP, _, info = anet_detection.evaluate()
        cAP, _, Rc, F2 = info
        index = anet_detection.activity_index
        cAP = [cAP[index[label]] if label in index else None for label in ('n', 'p')]
        print("mAP", mAP, "legacy mean prefix recall", Rc, "legacy F2", F2)
        details = dict(split=config.split, step=step, tiou=tIoU_thresh.tolist(),
                       mAP=mAP.tolist(), mean_mAP=float(mAP.mean()),
                       per_class_AP={k:anet_detection.ap[:,v].tolist() for k,v in index.items()},
                       prefix_recall=Rc.tolist(), prefix_F2=F2.tolist(), video_accuracy=float(test_acc))
        with open(os.path.join(config.output_path,"evaluation.jsonl"), "a", encoding="utf8") as f:
            print(json.dumps(details, allow_nan=False), file=f)

        for i in range(tIoU_thresh.shape[0]):
            logger.log_value('acc/mAP@{:.2f}'.format(tIoU_thresh[i]), mAP[i], step)
            logger.log_value('acc/Rc@{:.2f}'.format(tIoU_thresh[i]), Rc[i], step)

        logger.log_value('acc/Average mAP[0.1:0.3]', mAP[:5].mean(), step)
        if cAP[0] is not None:
            logger.log_value('acc/Average nAP[0.1:0.3]', cAP[0], step)
        if cAP[1] is not None:
            logger.log_value('acc/Average pAP[0.1:0.3]', cAP[1], step)

        test_info["step"].append(step)
        test_info["average_mAP[0.1:0.3]"].append(mAP[:5].mean())
        test_info["average_nAP[0.1:0.3]"].append(cAP[0])
        test_info["average_pAP[0.1:0.3]"].append(cAP[1])

        for i in range(tIoU_thresh.shape[0]):
            test_info["mAP@{:.2f}".format(tIoU_thresh[i])].append(mAP[i])
            test_info["Rc@{:.2f}".format(tIoU_thresh[i])].append(Rc[i])
            test_info["F2@{:.2f}".format(tIoU_thresh[i])].append(F2[i])


import torch
import torch.nn as nn
import utils
import torch.nn.functional as F
import numpy as np
from scipy import ndimage


class SoftMatch(nn.Module):
    def __init__(self, num_classes=3, T=0.5, n_sigma=2, momentum=0.999, per_class=False, lambda_u=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.T = T  # 温度参数
        self.lambda_u = lambda_u  # 无监督损失权重
        self.n_sigma = n_sigma
        self.momentum = momentum
        self.per_class = per_class

        # 初始化高斯分布参数
        if not self.per_class:
            self.prob_max_mu_t = torch.tensor(1.0 / self.num_classes)
            self.prob_max_var_t = torch.tensor(1.0)
        else:
            self.prob_max_mu_t = torch.ones((self.num_classes)) / self.num_classes
            self.prob_max_var_t = torch.ones((self.num_classes))

    @torch.no_grad()
    def update_gaussian_stats(self, probs_x_ulb):
        """按全局或类别更新最高预测概率的滑动均值与方差。"""
        max_probs, predicted_classes = probs_x_ulb.max(dim=-1)

        if not self.per_class:
            batch_mean = torch.mean(max_probs)
            batch_variance = torch.var(max_probs, unbiased=True)
            self.prob_max_mu_t = (
                self.momentum * self.prob_max_mu_t + (1 - self.momentum) * batch_mean.item()
            )
            self.prob_max_var_t = (
                self.momentum * self.prob_max_var_t + (1 - self.momentum) * batch_variance.item()
            )
        else:
            batch_mean = torch.zeros_like(self.prob_max_mu_t)
            batch_variance = torch.ones_like(self.prob_max_var_t)
            for class_index in range(self.num_classes):
                class_confidences = max_probs[predicted_classes == class_index]
                if len(class_confidences) > 1:
                    batch_mean[class_index] = torch.mean(class_confidences)
                    batch_variance[class_index] = torch.var(class_confidences, unbiased=True)
            self.prob_max_mu_t = self.momentum * self.prob_max_mu_t + (1 - self.momentum) * batch_mean
            self.prob_max_var_t = self.momentum * self.prob_max_var_t + (1 - self.momentum) * batch_variance

        return max_probs, predicted_classes

    def calculate_mask(self, probs_x_ulb):
        """置信度低于滑动均值时，按高斯曲线降低伪标签权重。"""
        if self.prob_max_mu_t.device != probs_x_ulb.device:
            self.prob_max_mu_t = self.prob_max_mu_t.to(probs_x_ulb.device)
            self.prob_max_var_t = self.prob_max_var_t.to(probs_x_ulb.device)

        max_probs, predicted_classes = self.update_gaussian_stats(probs_x_ulb)

        if not self.per_class:
            mean = self.prob_max_mu_t
            variance = self.prob_max_var_t
        else:
            mean = self.prob_max_mu_t[predicted_classes]
            variance = self.prob_max_var_t[predicted_classes]

        confidence_weights = torch.exp(
            -((torch.clamp(max_probs - mean, max=0.0) ** 2) / (2 * variance / (self.n_sigma**2)))
        )
        return confidence_weights

    def forward(self, logits_all, y, logits_ulb_s):
        """分别计算标注位置的交叉熵和未标注位置的加权伪标签损失。

        logits_all 和 y 按 [批次, 时间, 类别] 排列，标签全零的位置视为未标注。
        logits_ulb_s 可覆盖整个序列，也可只包含未标注位置的增强预测。
        """
        batch_size, time_steps, num_classes = logits_all.shape
        labeled_mask = y.sum(dim=-1) > 0
        unlabeled_mask = ~labeled_mask

        labeled_logits = logits_all[labeled_mask]
        labeled_classes = y[labeled_mask].argmax(dim=-1)
        supervised_loss = (
            F.cross_entropy(labeled_logits, labeled_classes, reduction='mean')
            if len(labeled_classes) > 0
            else torch.tensor(0.0).to(logits_all.device)
        )

        # 用弱增强预测生成伪标签，强增强预测负责计算梯度。
        if unlabeled_mask.any():
            with torch.no_grad():
                weak_logits = logits_all[unlabeled_mask]
                weak_probs = torch.softmax(weak_logits / self.T, dim=-1)

            # 若增强预测覆盖整段视频，先按相同的掩码取出未标注位置。
            if logits_ulb_s.shape != logits_all.shape:
                strong_logits = logits_ulb_s
            else:
                strong_logits = logits_ulb_s[unlabeled_mask]

            unlabeled_count = unlabeled_mask.sum()

            pseudo_labels = torch.argmax(weak_probs, dim=-1)

            confidence_weights = self.calculate_mask(weak_probs)

            per_sample_loss = F.cross_entropy(strong_logits, pseudo_labels, reduction='none')
            unsupervised_loss = (per_sample_loss * confidence_weights).mean()
        else:
            unsupervised_loss = torch.tensor(0.0).to(logits_all.device)

        total_loss = supervised_loss + self.lambda_u * unsupervised_loss

        return total_loss, supervised_loss, unsupervised_loss


class PaperFocal(nn.Module):
    def __init__(self, lambdas):
        super(PaperFocal, self).__init__()
        self.tau = 0.1
        self.sampling_size = 3
        self.lambdas = lambdas
        self.ce_criterion = nn.BCELoss(reduction='none')
        self.frame_ldl_criterion = nn.KLDivLoss(reduction='none')
        self.eps = 1e-8

    def forward(self, prediction, pseudo_labels):
        """按逐帧预测与伪标签的差异加权二元交叉熵，聚焦系数为 2。"""
        if prediction.shape != pseudo_labels.shape:
            raise ValueError("prediction and pseudo_labels must have the same shape")
        prediction = prediction.clamp(1e-7, 1 - 1e-7)
        focal_weight = ((1.0 - prediction) * pseudo_labels + prediction * (1.0 - pseudo_labels)).pow(2)
        return (focal_weight * self.ce_criterion(prediction, pseudo_labels)).mean()


class Focal(nn.Module):
    def __init__(self, lambdas, bspg_smoothing=True):
        super(Focal, self).__init__()
        self.bspg_smoothing = bspg_smoothing
        self.tau = 0.1
        self.sampling_size = 3
        self.lambdas = lambdas
        self.ce_criterion = nn.BCELoss(reduction='none')
        self.frame_ldl_criterion = nn.KLDivLoss(reduction='none')
        self.eps = 1e-8

    def forward(self, cas_sigmoid_fuse, point_anno):
        point_anno = torch.cat(
            (
                point_anno,
                torch.zeros((point_anno.shape[0], point_anno.shape[1], 1), device=point_anno.device),
            ),
            dim=2,
        )

        point_weights = point_anno.max(dim=2, keepdim=True)[0]
        point_mass = point_anno.max(dim=2)[0].sum(dim=1) + self.eps
        cas_sigmoid_fuse = torch.clamp(cas_sigmoid_fuse, min=1e-7, max=1 - 1e-7)
        # 标注点的预测误差越大，焦点损失赋予的权重越高。
        point_focal_weights = (1 - cas_sigmoid_fuse) * point_anno + cas_sigmoid_fuse * (1 - point_anno)
        point_focal_weights = point_focal_weights**2
        point_loss = (
            (
                (point_focal_weights * self.ce_criterion(cas_sigmoid_fuse, point_anno) * point_weights).sum(
                    dim=2
                )
            ).sum(dim=1)
            / point_mass
        ).mean()
        # 先根据类别响应选出前景和背景，再按配置平滑标注点附近的前景标签。
        foreground_seeds, background_seeds = utils.select_seed_act_score(
            cas_sigmoid_fuse.detach().cpu(), point_anno.detach().cpu()
        )
        if self.bspg_smoothing:
            foreground_seeds, background_seeds = utils.merge_bspg_foreground(
                foreground_seeds,
                background_seeds,
                point_anno.detach().cpu()[..., :-1],
                cas_sigmoid_fuse.detach().cpu(),
            )
        foreground_count = (foreground_seeds.max(dim=2)[0] > 0).int().sum(dim=1).to(point_anno.device)
        background_count = ((background_seeds > 0).int().sum()).to(point_anno.device)
        foreground_ratio = foreground_count / (background_count + self.eps)
        foreground_seeds = foreground_seeds.to(point_anno.device).clamp(0, 1)
        pseudo_weights = foreground_seeds
        pseudo_mass = foreground_seeds.max(dim=2)[0].sum(dim=1) + self.eps
        if pseudo_mass.sum() > self.eps:
            pseudo_focal_weights = (1 - cas_sigmoid_fuse) * (
                foreground_seeds > 0.5
            ).int() + cas_sigmoid_fuse * (foreground_seeds < 0.5).int()
            pseudo_focal_weights = pseudo_focal_weights**2
            pseudo_loss = (
                0.5
                * (
                    (
                        (
                            pseudo_focal_weights
                            * self.ce_criterion(cas_sigmoid_fuse, foreground_seeds)
                            * pseudo_weights
                        ).sum(dim=2)
                    ).sum(dim=1)
                    / pseudo_mass
                ).mean()
            )
        else:
            pseudo_loss = torch.tensor(0.0, device=point_anno.device)
        background_seeds = background_seeds.unsqueeze(-1).to(point_anno.device)
        background_targets = torch.zeros_like(point_anno, device=point_anno.device)
        background_targets[:, :, -1] = 1

        background_weights = background_seeds
        background_mass = background_seeds.sum(dim=1) + self.eps

        background_focal_weights = (1 - cas_sigmoid_fuse) * background_targets + cas_sigmoid_fuse * (
            1 - background_targets
        )
        background_focal_weights = background_focal_weights**2
        background_loss = (
            (
                (
                    background_focal_weights
                    * self.ce_criterion(cas_sigmoid_fuse, background_targets)
                    * background_weights
                ).sum(dim=2)
            ).sum(dim=1)
            / background_mass
        ).mean()
        frame_loss = self.lambdas[1] * (
            (1 - self.lambdas[2]) * point_loss + self.lambdas[2] * (background_loss + pseudo_loss)
        )
        return (
            frame_loss,
            point_loss,
            background_loss,
            pseudo_loss,
            foreground_ratio,
            foreground_count,
            background_count,
        )


class GeneralizedCE(nn.Module):
    def __init__(self, q=0.07):
        self.q = q
        super(GeneralizedCE, self).__init__()

    def forward(self, logits, cas, point):
        # 情感显著性按 [批次, 时间] 计算，类别响应和点标注还包含一个类别维度。
        if logits.ndim == 3 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        if logits.shape != cas.shape[:2]:
            raise ValueError("sentiness must have shape [B,T] or [B,T,1]")
        logits = logits.clamp(1e-7, 1 - 1e-7)
        point = point.max(dim=-1)[0]
        # 每个通道沿时间轴选取分数最高的约 1/8 位置，至少保留一个。
        k = max(1, cas.shape[1] // 8)
        topk_values, topk_indices = torch.topk(cas, k, dim=1)

        foreground_targets = torch.zeros_like(cas, dtype=torch.float)
        for batch_index in range(cas.shape[0]):
            for class_index in range(cas.shape[2]):
                foreground_targets[batch_index, topk_indices[batch_index, :, class_index], class_index] = 1
        # 任一通道入选的位置与人工标注点共同构成前景目标。
        foreground_targets = foreground_targets.sum(dim=-1) > 0
        foreground_targets = foreground_targets.float()
        foreground_targets = ((foreground_targets + point) > 0).float()
        positive_count = torch.sum(foreground_targets, dim=1) + 1e-7
        negative_count = torch.sum(1 - foreground_targets, dim=1) + 1e-7
        foreground_targets = foreground_targets.to(logits.device)
        positive_count = positive_count.to(logits.device)
        negative_count = negative_count.to(logits.device)
        positive_loss = torch.mean(
            torch.sum(((1 - (logits + 1e-7) ** self.q) / self.q) * foreground_targets, dim=1)
            / positive_count
        )
        negative_loss = torch.mean(
            torch.sum(((1 - (1 - logits + 1e-7) ** self.q) / self.q) * (1 - foreground_targets), dim=1)
            / negative_count
        )

        return positive_loss + negative_loss


class PSSCLoss(nn.Module):
    """根据点标注构建情感类别原型，计算类间对比损失。"""

    def __init__(self, topk_divisor=8):
        super().__init__()
        if topk_divisor <= 0:
            raise ValueError("topk_divisor must be positive")
        self.topk_divisor = topk_divisor

    def mine_positive_sets(self, sentiment_weight, features, point_labels):
        """用标注特征均值作类别原型，按显著性加权的相似度选取正样本。"""
        if features.ndim != 3 or point_labels.ndim != 3:
            raise ValueError("features and point_labels must be [B,T,D] and [B,T,C]")
        if features.shape[:2] != point_labels.shape[:2]:
            raise ValueError("features and point_labels must share batch/time dimensions")

        batch_size, time_steps, _ = features.shape
        if sentiment_weight.ndim == 3:
            sentiment_weight = sentiment_weight.squeeze(-1)
        if sentiment_weight.shape != (batch_size, time_steps):
            raise ValueError("sentiment_weight must have shape [B,T] or [B,T,1]")

        unit_features = F.normalize(features, p=2, dim=-1)
        # 点标注对目标类赋值 0.9，其余类别的 0.1 为平滑值。
        annotated_mask = point_labels.gt(0.5).any(dim=-1)
        requested_k = max(1, time_steps // self.topk_divisor)
        sets_by_video = []

        for batch_index in range(batch_size):
            class_sets = {}
            candidate_indices = torch.nonzero(~annotated_mask[batch_index], as_tuple=False).flatten()
            if candidate_indices.numel() == 0:
                sets_by_video.append(class_sets)
                continue

            for class_index in range(point_labels.shape[-1]):
                annotation_indices = torch.nonzero(
                    point_labels[batch_index, :, class_index] > 0.5,
                    as_tuple=False,
                ).flatten()
                if annotation_indices.numel() == 0:
                    continue

                # 对每个候选位置，累加它与该类所有标注点的余弦相似度。
                candidate_features = unit_features[batch_index, candidate_indices]
                annotation_features = unit_features[batch_index, annotation_indices]
                similarity_sums = (candidate_features @ annotation_features.transpose(0, 1)).sum(dim=1)

                # 用情感显著性 W_sent 加权相似度，再取分数最高的 K 个候选。
                weighted_similarities = sentiment_weight[batch_index, candidate_indices] * similarity_sums
                k = min(requested_k, candidate_indices.numel())
                selected_offsets = torch.topk(weighted_similarities, k=k).indices
                selected_indices = candidate_indices[selected_offsets]
                class_sets[class_index] = {
                    "prototype": features[batch_index, annotation_indices].mean(dim=0),
                    "indices": selected_indices,
                }
            sets_by_video.append(class_sets)
        return sets_by_video

    def forward(self, sentiment_weight, features, point_labels):
        sets_by_video = self.mine_positive_sets(sentiment_weight, features, point_labels)
        contrastive_terms = []

        for batch_index, class_sets in enumerate(sets_by_video):
            # 同一视频至少要有两个情感类别，才能从其他类别选出负样本。
            if len(class_sets) < 2:
                continue

            for class_index, class_set in class_sets.items():
                # 以当前类原型为锚点，与同类样本及其余类别样本分别计算内积。
                prototype = class_set["prototype"]
                positives = features[batch_index, class_set["indices"]]
                positive_logits = positives @ prototype
                negative_logits = [
                    features[batch_index, other_set["indices"]] @ prototype
                    for other_index, other_set in class_sets.items()
                    if other_index != class_index
                ]
                log_numerator = torch.logsumexp(positive_logits, dim=0)
                log_denominator = torch.logsumexp(
                    torch.cat([positive_logits, *negative_logits], dim=0), dim=0
                )
                contrastive_terms.append(log_denominator - log_numerator)

        if not contrastive_terms:
            return features.sum() * 0.0
        return torch.stack(contrastive_terms).mean()


class ContrastiveLoss(nn.Module):
    def __init__(self):
        super(ContrastiveLoss, self).__init__()
        self.ce_criterion = nn.CrossEntropyLoss()
        self.k_hard = 8
        self.k_easy = 32
        self.m = 10
        self.M = 20
        self.dropout = nn.Dropout(p=0.5)
        self.normalize = True

    def cosine_similarity_matrix(self, features, metric='cosine'):
        """计算同一视频内各时间步的相似度，输入 [B, T, D]，返回 [B, T, T]。

        余弦和点积直接表示相似度，距离度量取负值，使相近的特征得到更高分。
        """
        if metric == 'cosine':
            features = F.normalize(features, p=2, dim=2)
            return torch.bmm(features, features.transpose(1, 2))

        elif metric == 'dot':
            return torch.bmm(features, features.transpose(1, 2))

        elif metric == 'l2':
            squared_norms = (features**2).sum(dim=2, keepdim=True)
            transposed_norms = squared_norms.transpose(1, 2)
            distance = squared_norms + transposed_norms - 2 * torch.bmm(features, features.transpose(1, 2))
            distance = torch.clamp(distance, min=1e-6)
            return -distance

        elif metric == 'l1':
            distance = torch.abs(features.unsqueeze(2) - features.unsqueeze(1)).sum(dim=-1)
            return -distance
        elif metric == 'mse':
            batch_size, time_steps, feature_dim = features.shape
            similarities = torch.zeros(batch_size, time_steps, time_steps, device=features.device)
            # 按时间分块计算差值，限制中间张量占用的内存。
            chunk_size = 32

            for row_start in range(0, time_steps, chunk_size):
                for col_start in range(0, time_steps, chunk_size):
                    row_features = features[:, row_start : row_start + chunk_size]
                    col_features = features[:, col_start : col_start + chunk_size]
                    difference = row_features.unsqueeze(2) - col_features.unsqueeze(1)
                    similarities[
                        :, row_start : row_start + chunk_size, col_start : col_start + chunk_size
                    ] = -(difference**2).sum(dim=-1)
            return similarities

        else:
            raise ValueError(f"Unsupported similarity metric: {metric}")

    def NCE(self, q, k, neg, T=0.1):
        q = nn.functional.normalize(q, dim=1)
        k = nn.functional.normalize(k, dim=1)
        neg = neg.permute(0, 2, 1)
        neg = nn.functional.normalize(neg, dim=1)
        positive_logits = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        negative_logits = torch.einsum('nc,nck->nk', [q, neg])
        logits = torch.cat([positive_logits, negative_logits], dim=1)
        logits /= T
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = self.ce_criterion(logits, labels)
        return loss

    def NCE1(self, query, key, negatives, temperature=0.07):
        """先对多条查询取均值，再用正负样本与查询的相似度计算对比损失。"""
        if query.dim() == 3:
            query = torch.mean(query, dim=1)

        if self.normalize:
            query = F.normalize(query, p=2, dim=1)
            key = F.normalize(key, p=2, dim=2)
            negatives = F.normalize(negatives, p=2, dim=2)

        positive_logits = torch.bmm(key, query.unsqueeze(2)).squeeze(2) / temperature

        negative_logits = torch.bmm(negatives, query.unsqueeze(2)).squeeze(2) / temperature

        logits = torch.cat([positive_logits, negative_logits], dim=1)

        # 拼接后第 0 列是第一个正样本，交叉熵的目标索引固定为 0。
        labels = torch.zeros(logits.size(0), dtype=torch.long).to(query.device)

        loss = self.ce_criterion(logits, labels)
        return loss

    def select_topk_embeddings(self, scores, embeddings, k):
        assert scores.dim() == 2, f"scores 的形状应为 (B, T)，但实际是 {scores.shape}"
        _, sorted_indices = scores.sort(descending=True, dim=1)
        topk_indices = sorted_indices[:, :k]
        # 把每个时间索引广播到全部特征维度，按帧提取完整向量。
        topk_indices = topk_indices.unsqueeze(2)
        topk_indices = topk_indices.expand(-1, -1, embeddings.size(2))
        selected_embeddings = torch.gather(embeddings, 1, topk_indices)
        return selected_embeddings

    def easy_snippets_mining(self, actionness, embeddings, k_easy, k_hard):
        dropout_mask = torch.ones_like(actionness)
        dropout_mask = self.dropout(dropout_mask)
        inverted_scores = torch.max(actionness, dim=1, keepdim=True)[0] - actionness
        masked_scores = inverted_scores * dropout_mask
        easy_background = self.select_topk_embeddings(masked_scores, embeddings, k_easy)
        scores_array = actionness.cpu().detach().numpy()
        median_scores = np.median(scores_array, 1, keepdims=True)
        above_median = np.where(scores_array > median_scores, 1.0, 0.0)

        # 两种膨胀宽度的差集覆盖前景外沿，用于选取难区分的背景样本。
        narrow_dilation = ndimage.binary_dilation(above_median, structure=np.ones((1, self.m))).astype(
            scores_array.dtype
        )
        wide_dilation = ndimage.binary_dilation(above_median, structure=np.ones((1, self.M))).astype(
            scores_array.dtype
        )
        outer_mask = actionness.new_tensor(wide_dilation - narrow_dilation)
        outer_scores = actionness * outer_mask
        hard_background = self.select_topk_embeddings(outer_scores, embeddings, k_hard)

        return easy_background, hard_background

    def Inconsistency_snippets_mining1(self, actionness, embeddings, neighbor, act_seed, k_hard=20):
        batch_size, time_steps, num_classes = act_seed.shape

        k_hard = max(1, time_steps // self.k_hard)
        k_easy = max(1, time_steps // self.k_easy)
        scores_array = actionness.cpu().detach().numpy()
        median_scores = np.median(scores_array, 1, keepdims=True)
        above_median = np.where(scores_array > median_scores, 1.0, 0.0)
        above_median = torch.from_numpy(above_median).float()
        above_median = above_median.to(actionness.device)
        if not isinstance(act_seed, torch.Tensor):
            act_seed = torch.from_numpy(act_seed).float()
        device = actionness.device
        act_seed = act_seed.to(device)
        above_median = above_median.to(device)

        active_points = above_median * act_seed
        weighted_points = actionness * active_points
        # 按视频汇总每个目标位置与有效标注点的相似度，分开保留两类得分。
        neighbor_scores = torch.bmm(neighbor, active_points)
        class0_points = self.select_topk_embeddings(weighted_points[:, :, 0], embeddings, k_easy)
        class1_points = self.select_topk_embeddings(weighted_points[:, :, 1], embeddings, k_easy)
        class0_neighbors = self.select_topk_embeddings(neighbor_scores[:, :, 0], embeddings, k_hard)
        class1_neighbors = self.select_topk_embeddings(neighbor_scores[:, :, 1], embeddings, k_hard)
        easy_background, hard_background = self.easy_snippets_mining(
            1 - actionness.squeeze(-1), embeddings, k_easy, k_hard
        )
        # 沿用字典键名，S 和 N 分别保存标注点特征及邻域特征，p、n 对应通道 0、1。
        contrast_pairs = {
            "S_p": class0_points,
            "S_n": class1_points,
            "N_p": class0_neighbors,
            "N_n": class1_neighbors,
        }
        return contrast_pairs

    def forward(self, actionness, feature, point_lable):
        similarity_matrix = self.cosine_similarity_matrix(feature)
        contrast_pairs = self.Inconsistency_snippets_mining1(
            actionness, feature, similarity_matrix, point_lable, k_hard=20
        )

        def flatten_and_mean(tensor):
            batch_size, sample_count, feature_dim = tensor.shape
            return tensor.reshape(batch_size * sample_count, feature_dim)

        S_p = contrast_pairs['S_p']
        S_n = contrast_pairs['S_n']
        N_p = contrast_pairs['N_p']
        N_n = contrast_pairs['N_n']
        # 轮流以两个通道的邻域均值为查询，把另一通道的邻域特征作为负样本。
        class0_loss = self.NCE(
            torch.mean(contrast_pairs['N_p'], 1),
            torch.mean(contrast_pairs['S_p'], 1),
            contrast_pairs['N_n'],
        )

        class1_loss = self.NCE(
            torch.mean(contrast_pairs['N_n'], 1),
            torch.mean(contrast_pairs['S_n'], 1),
            contrast_pairs['N_p'],
        )
        loss = 0.5 * class0_loss + 0.5 * class1_loss
        return loss


class Total_loss(nn.Module):
    def __init__(self, lambdas, bspg_smoothing=True):
        super(Total_loss, self).__init__()
        self.tau = 0.1
        self.sampling_size = 3
        self.lambdas = lambdas
        self.ce_criterion = nn.BCELoss(reduction='none')
        self.frame_ldl_criterion = nn.KLDivLoss(reduction='none')
        self.ldl_criterion = nn.KLDivLoss(reduction='none')
        self.focal = Focal(lambdas, bspg_smoothing=bspg_smoothing)
        self.Lgce = GeneralizedCE()
        self.CL = ContrastiveLoss()

    def forward(
        self,
        vid_score,
        cas_sigmoid_fuse,
        cas_softmax_dis,
        vid_distribution,
        features,
        sentiness,
        stored_info,
        _label_distribution,
        label,
        point_anno,
        cpc_loss,
        step,
    ):
        metrics = {}
        distribution_loss = self.ldl_criterion(
            vid_distribution.clamp_min(torch.finfo(vid_distribution.dtype).tiny).log(), _label_distribution
        ).mean()
        saliency_loss = self.Lgce(sentiness, cas_sigmoid_fuse, point_anno)
        contrastive_loss = self.CL(sentiness, features, point_anno)
        if not torch.isfinite(cpc_loss).all():
            raise FloatingPointError(f"Nonfinite CPC objective at step {step}")
        (
            frame_loss,
            point_loss,
            background_loss,
            pseudo_loss,
            foreground_ratio,
            foreground_count,
            background_count,
        ) = self.focal(cas_sigmoid_fuse, point_anno)
        total_loss = (
            self.lambdas[3] * cpc_loss
            + self.lambdas[0] * distribution_loss
            + frame_loss
            + self.lambdas[1] * saliency_loss
            + self.lambdas[2] * contrastive_loss
        )
        # 各项损失使用固定的日志键，便于和已有训练记录对照。
        metrics['loss_recover_cpc'] = cpc_loss
        metrics["loss_vid_ldl"] = distribution_loss
        metrics["loss_frame"] = point_loss
        metrics["loss_frame_bkg"] = background_loss
        metrics["loss_sentiment"] = saliency_loss
        metrics["loss_total"] = total_loss
        metrics["loss_contrast"] = contrastive_loss
        metrics["loss_pseudo"] = pseudo_loss
        metrics["pos_neg_rage"] = foreground_ratio
        metrics["pos_num"] = foreground_count
        metrics["neg_num"] = background_count

        return total_loss, metrics


def train_all(net, config, loader_iter, optimizer, criterion, logger, step):
    net.train()
    device = next(net.parameters()).device

    batch_metrics = {}
    video_ids = []

    optimizer.zero_grad()

    for _sample_index in range(config.batch_size):

        _, inputs, video_labels, point_labels, stored_info, video_names, _, target_distribution = next(
            loader_iter
        )
        video_ids.extend(video_names)
        if hasattr(logger, "sample"):
            logger.sample(step, video_names[0], inputs[0].shape[1])
        inputs = [modality.to(device) for modality in inputs]
        video_labels = video_labels.to(device)
        target_distribution = target_distribution.to(device)
        point_labels = point_labels.to(device)
        # 网络同时返回视频级分数 v_c、逐帧响应 p_tilde 和情感显著性 g_sent。
        (
            video_scores,
            temporal_scores,
            temporal_distribution,
            features,
            video_distribution,
            saliency,
            cpc_loss,
            contrast_pairs,
        ) = net(inputs, video_labels)

        total_loss, sample_metrics = criterion(
            video_scores,
            temporal_scores,
            temporal_distribution,
            video_distribution,
            features,
            saliency,
            stored_info,
            target_distribution,
            video_labels,
            point_labels,
            cpc_loss,
            step,
        )

        # 每段视频单独反向传播，累积到一个批次后更新一次参数。
        if not torch.isfinite(total_loss).all():
            raise FloatingPointError('Nonfinite training objective; stopping before optimizer update')
        (total_loss / config.batch_size).backward()

        for key in sample_metrics.keys():
            if not (key in batch_metrics):
                batch_metrics[key] = []

            value = sample_metrics[key]
            batch_metrics[key].append(float(value.detach() if torch.is_tensor(value) else value))

    try:
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), float("inf"), error_if_nonfinite=True
        )
    except RuntimeError as exc:
        raise RuntimeError(f"Gradient check failed at step {step}, videos {video_ids}") from exc
    logger.log_value("train/gradient_norm", float(gradient_norm), step)
    optimizer.step()

    for key in batch_metrics.keys():
        logger.log_value("loss/" + key, sum(batch_metrics[key]) / config.batch_size, step)

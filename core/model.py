import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from transformer import FSD


def positionalencoding1d(d_model, length):
    """给每个时间步生成位置编码，偶数通道用正弦，奇数通道用余弦。"""
    encoding = torch.zeros(length, d_model)
    position = torch.arange(0, length).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float) * -(math.log(10000.0) / d_model)
    )
    encoding[:, 0::2] = torch.sin(position.float() * frequencies)
    encoding[:, 1::2] = torch.cos(position.float() * frequencies)
    return encoding


def time_mesh(T, device):
    """计算两两时间步的相对距离，并统一加上 0.5。"""
    column_steps = torch.arange(T).view(1, T).repeat(T, 1)
    row_steps = torch.arange(T).view(T, 1).repeat(1, T)
    distance_weights = 0.5 + (torch.abs(column_steps - row_steps) / T).to(device)
    return distance_weights


class CPC(nn.Module):
    """用三路拼接后的特征预测单个模态的特征，计算对比预测编码（CPC）损失。"""

    def __init__(self, x_size, y_size, num_layer=4, activation='ReLU'):
        super().__init__()
        self.x_size = x_size
        self.y_size = y_size
        self.activation = getattr(nn, activation)
        prediction_layers = []
        for _ in range(num_layer - 1):
            prediction_layers.append(nn.Conv1d(
                in_channels=self.y_size, out_channels=self.y_size, kernel_size=3,
                stride=1, padding=1
            ))
            prediction_layers.append(self.activation())
        prediction_layers.append(nn.Conv1d(
            in_channels=self.y_size, out_channels=self.x_size, kernel_size=3,
            stride=1, padding=1
        ))
        prediction_layers.append(self.activation())
        self.net = nn.Sequential(*prediction_layers)

    def forward(self, x, y):
        """用输入 y [B, D, T] 预测目标 x [B, T, d]，将同一视频同一时间步配为正样本。"""
        _num_steps = x.size(1)
        # 展平批次和时间维，每一行对应一个时间步。
        predictions = torch.flatten(
            self.net(y).permute(0, 2, 1), start_dim=0, end_dim=1
        ).contiguous()
        x = torch.flatten(x, start_dim=0, end_dim=1).contiguous()

        predictions = F.normalize(predictions, dim=-1)
        x = F.normalize(x, dim=-1)

        # 对角线是正样本相似度，分母包含批次内的所有候选。
        positive_scores = torch.sum(x * predictions, dim=-1)
        log_partition = torch.logsumexp(torch.matmul(x, predictions.t()), dim=-1)
        contrastive_loss = (log_partition - positive_scores).mean()
        return contrastive_loss


def audio_windows(audio, start, end, mode):
    """返回前一时刻、当前时刻和后一时刻的音频特征。

    连续模式跨分块取邻居，在视频首尾复制端点。循环模式在当前块内首尾相接。
    """
    current = audio[:, start:end]
    if mode == "legacy":
        return current.roll(1, 1), current, current.roll(-1, 1)
    left = audio[:, max(0, start - 1):max(0, end - 1)]
    right = audio[:, start + 1:end + 1]
    if start == 0:
        left = torch.cat((current[:, :1], left), dim=1)
    if end == audio.size(1):
        right = torch.cat((right, current[:, -1:]), dim=1)
    return left, current, right


class VideoSentiClassifier(nn.Module):
    """对齐三路特征，分别计算逐时间步的情感类别、标签分布和显著性。"""

    def __init__(self, len_feature, num_classes):
        super(VideoSentiClassifier, self).__init__()
        self.len_feature = len_feature

        # 缓存音频位置编码，序列超过 4000 步时按实际长度重建。
        self.audio_context = "continuous"
        self.register_buffer("tpe", positionalencoding1d(60, 4000).unsqueeze(0).unsqueeze(-2),
                             persistent=False)

        # 三级二维卷积与池化把相邻三个时刻的音频窗口编码为 512 维向量。
        audio_stage1 = [
            nn.Conv2d(1, 64, kernel_size=[7, 7], stride=(3, 2), padding=(3, 3)),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=[4, 4], stride=[4, 4]),
        ]
        audio_stage2 = [
            nn.Conv2d(64, 256, kernel_size=[3, 3], stride=(1, 1), padding=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=[1, 1], stride=(1, 1)),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(kernel_size=[2, 2], stride=[2, 2])
        ]
        audio_stage3 = [
            nn.Conv2d(256, 512, kernel_size=[3, 3], stride=(1, 1), padding=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=[1, 1], stride=(1, 1)),
            nn.ReLU(),
            nn.BatchNorm2d(512),
            nn.AvgPool2d(kernel_size=[4, 3])
        ]
        audio_layers = audio_stage1 + audio_stage2 + audio_stage3
        self.a_extractor = nn.Sequential(*audio_layers)

        # 视觉和人脸分支用一维卷积对齐到 512 维，保持序列长度。
        self.v_align = nn.Sequential(
            nn.Conv1d(in_channels=1024, out_channels=512, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU())
        self.f_align = nn.Sequential(
            nn.Conv1d(in_channels=256, out_channels=512, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU())

        # 拼接分支和交叉注意力分支分别输出 2048 维特征。
        self.neck = nn.Sequential(
            nn.Conv1d(in_channels=512 * 3, out_channels=2048, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU()
        )
        self.mulfuse = FSD()
        self.neck_mix = nn.Sequential(
            nn.Conv1d(in_channels=self.mulfuse.dim, out_channels=2048, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU()
        )

        self.rev_fa = CPC(512, 2048)
        self.rev_fv = CPC(512, 2048)
        self.rev_ff = CPC(512, 2048)

        # 每个时间步输出 C 个情感分数和一个背景分数。C=2 时依次为负向、正向、背景。
        self.classifier = nn.Sequential(
            nn.Conv1d(in_channels=2048, out_channels=num_classes + 1, kernel_size=1,
                      stride=1, padding=0, bias=False)
        )
        # 训练时用这个分支估计标签分布。
        self.distribution = nn.Sequential(
            nn.Conv1d(in_channels=2048, out_channels=num_classes + 1, kernel_size=1,
                      stride=1, padding=0, bias=False)
        )
        # 显著性分支输出与类别无关的分数。评测时另用 1 减去背景分数生成前景候选。
        self.senti = nn.Sequential(
            nn.Conv1d(in_channels=2048, out_channels=1, kernel_size=1,
                      stride=1, padding=0, bias=True)
        )
        self.drop_out = nn.Dropout(p=0.7)
        self.D = 2048
        self.gamma = 0.66

    def forward(self, x, istrain):
        """读取时间对齐的视觉 [B,T,1024]、音频 [B,T,32,60] 和人脸 [B,T,256] 特征。

        B 表示批大小，T 表示特征时间步数。返回拼接分支特征、分类分数、标签分布分数、
        显著性分数和对比预测损失。这三种分数均未归一化，推理时损失为 None。
        """
        cpc_loss = None
        visual_features, audio_features, face_features = x
        if audio_features.ndim != 4 or tuple(audio_features.shape[-2:]) != (32, 60):
            raise ValueError("VideoSenti audio features must have shape [B,T,32,60]")
        batch_size, num_steps, frames_per_step, mel_bins = audio_features.shape
        if num_steps > self.tpe.shape[1]:
            self.tpe = positionalencoding1d(60, num_steps)[None, :, None, :].to(audio_features)
        audio_features = audio_features + self.tpe[:, :num_steps]

        # 每块最多处理 600 步，沿音频帧维拼出 [B × 块长, 1, 96, 60] 的窗口。
        audio_chunks = []
        for chunk_start in range(0, num_steps, 600):
            chunk_length = min(600, num_steps - chunk_start)
            windows = audio_windows(
                audio_features, chunk_start, chunk_start + chunk_length, self.audio_context
            )
            encoded_chunk = self.a_extractor(torch.cat(
                [part.reshape(batch_size * chunk_length, 1, frames_per_step, mel_bins)
                 for part in windows], dim=2
            ))
            encoded_chunk = torch.flatten(encoded_chunk, start_dim=1).contiguous().view(
                batch_size, chunk_length, 512
            )
            audio_chunks.append(encoded_chunk)
        audio_features = torch.cat(audio_chunks, dim=1)

        # 一维卷积使用 [B,D,T]，融合前将三路特征统一为 [B,T,512]。
        visual_features = self.v_align(visual_features.permute(0, 2, 1)).permute(0, 2, 1)
        face_features = self.f_align(face_features.permute(0, 2, 1)).permute(0, 2, 1)
        fused_features = self.mulfuse(audio_features, visual_features, face_features)

        # 拼接分支用于显著性和对比预测，融合特征 Z_mix 用于分类和标签分布。
        x = torch.cat([audio_features, visual_features, face_features], dim=-1)
        context_features = x.permute(0, 2, 1)
        context_features = self.neck(context_features)
        fused_features = self.neck_mix(fused_features.permute(0, 2, 1))

        if istrain:
            audio_loss = self.rev_fa(audio_features, context_features)
            visual_loss = self.rev_fv(visual_features, context_features)
            face_loss = self.rev_ff(face_features, context_features)
            cpc_loss = audio_loss + visual_loss + face_loss
        features = context_features.permute(0, 2, 1)
        if torch.isnan(features).any():
            print("NaN detected in feat")
        if torch.isinf(features).any():
            print("Inf detected in feat")
        context_features = self.drop_out(context_features)
        class_logits = self.classifier(fused_features)
        saliency_logits = self.senti(context_features).permute(0, 2, 1)
        distribution_logits = self.distribution(fused_features)

        # 将时间维放在中间，方便后续按类别沿时间轴取高分位置。
        class_logits = class_logits.permute(0, 2, 1)
        distribution_logits = distribution_logits.permute(0, 2, 1)
        return features, class_logits, distribution_logits, saliency_logits, cpc_loss


class Model(nn.Module):
    """汇总视频级情感分数，保留逐时间步的响应供片段定位。"""

    def __init__(self, len_feature, num_classes, r_act=8):
        super(Model, self).__init__()
        self.len_feature = len_feature
        self.num_classes = num_classes
        self.r_act = r_act
        self.cls_module = VideoSentiClassifier(len_feature, num_classes)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x, vid_labels=None):
        """推理时返回视频分数 [B,C]、定位曲线 [B,T,C+1]、特征 [B,T,2048] 和显著性 [B,T,1]。

        传入视频标签时额外返回训练所需的标签分布、对比预测损失和样本对字典。
        推理前还需调用 eval() 切换随机失活和批归一化层的行为。
        """
        has_labels = vid_labels is not None
        num_segments = x[0].shape[1]
        if num_segments < 1 or self.r_act < 1:
            raise ValueError("Nonempty features and positive r_act are required")
        # 默认每个类别保留得分最高的约 1/8 时间步，短视频至少保留一步。
        top_count = max(1, num_segments // self.r_act)
        features, class_logits, distribution_logits, saliency, cpc_loss = self.cls_module(x, has_labels)
        saliency = torch.sigmoid(saliency)
        contrast_pairs = {}

        # 每个通道独立计算概率 p。定位时用 1 - p_bg 抑制背景位置的情感响应。
        class_probs = self.sigmoid(class_logits)
        temporal_scores = class_probs[:, :, :-1] * (1 - class_probs[:, :, -1].unsqueeze(2))
        # 定位曲线 p_tilde 的最后一列保留原始背景概率，供评测时生成前景候选。
        temporal_scores = torch.cat((temporal_scores, class_probs[:, :, -1].unsqueeze(2)), dim=2)

        # 标签分布分支单独排序，训练时用高分位置估计视频的标签分布。
        top_distribution_logits, _ = distribution_logits[:, :, :-1].sort(descending=True, dim=1)
        top_distribution_logits = top_distribution_logits[:, :top_count]

        # 沿时间轴分别排序每类的原始概率，保留定位曲线的时间顺序。
        sorted_probs, _ = class_probs.sort(descending=True, dim=1)
        top_scores = sorted_probs[:, :top_count, :-1]

        if vid_labels is None:
            # 视频分数 v_c 取所选时间步的均值。片段起止时间由 test_all.py 确定。
            video_scores = torch.mean(top_scores, dim=1)
            return video_scores, temporal_scores, features, saliency
        else:
            video_distribution = torch.softmax(torch.mean(top_distribution_logits, dim=1), dim=1)
            # 标签为 1 的类别只对高分位置取均值，标签为 0 的类别对全部时间步取均值。
            video_scores = (
                torch.mean(top_scores, dim=1) * vid_labels
                + torch.mean(class_probs[:, :, :-1], dim=1) * (1 - vid_labels)
            )
            temporal_distribution = torch.softmax(distribution_logits, dim=2)
            return (
                video_scores, temporal_scores, temporal_distribution, features,
                video_distribution, saliency, cpc_loss, contrast_pairs
            )

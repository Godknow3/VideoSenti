import torch.utils.data as data
import os
import csv
import json
import numpy as np
import torch
import pdb
import time
import random
import utils
import config
import math


def read_ids(path):
    with open(path, encoding="utf-8-sig") as split_file:
        video_ids = [line.strip() for line in split_file if line.strip()]
    if not video_ids or len(set(video_ids)) != len(video_ids):
        raise ValueError(f"Empty split or duplicate video IDs in {path}")
    return video_ids


class SentiFeature(data.Dataset):
    def __init__(
        self, data_path, mode, modal, feature_fps, num_segments, sampling, seed=-1, supervision='point'
    ):
        if seed >= 0:
            utils.set_seed(seed)

        self.mode = mode
        self.modal = modal
        self.feature_fps = feature_fps
        self.num_segments = num_segments
        self.sampling = sampling
        self.supervision = supervision
        self.data_path = data_path

        if self.modal == 'all':
            self.feature_path = []
            # 读取顺序与网络输入一致，依次为画面、音频和人脸。
            for modality in ['rgb', 'logmfcc', 'img']:
                self.feature_path.append(os.path.join(data_path, 'features', self.mode, modality))
        else:
            self.feature_path = os.path.join(data_path, 'features', self.mode, self.modal)

        split_path = os.path.join(data_path, 'split_{}.txt'.format(self.mode))
        self.vid_list = read_ids(split_path)

        if self.modal == 'all':
            missing = [
                video_id
                for video_id in self.vid_list
                if not all(
                    os.path.exists(os.path.join(path, video_id + '.npy')) for path in self.feature_path
                )
            ]
            if missing and self.mode == 'train':
                raise FileNotFoundError(f"Missing {self.mode} features: {missing}")
            if missing:
                print(
                    f"[Warning] Skipping {len(missing)} incomplete {self.mode} samples: {missing}",
                    flush=True,
                )
                missing_set = set(missing)
                self.vid_list = [video_id for video_id in self.vid_list if video_id not in missing_set]
                if not self.vid_list:
                    raise FileNotFoundError(f"Missing all {self.mode} features: {missing}")

        with open(os.path.join(data_path, 'fps_dict.json')) as handle:
            self.fps_dict = json.load(handle)

        annotation_path = os.path.join(data_path, 'gt.json')
        annotation_file = open(annotation_path, 'r')
        self.anno = json.load(annotation_file)
        annotation_file.close()

        self.class_name_to_idx = dict(
            (class_name, class_index) for class_index, class_name in config.class_dict.items()
        )
        self.num_classes = len(self.class_name_to_idx.keys())
        self.point_path = os.path.join(data_path, 'point_gaussian', 'train')

        if self.supervision == 'point' and self.mode == 'train':
            self.mix_video_points_label()

        self.stored_info_all = {
            'new_dense_anno': [-1] * len(self.vid_list),
            'sequence_score': [-1] * len(self.vid_list),
        }

    def __len__(self):
        return len(self.vid_list)

    def __getitem__(self, index):
        inputs, aligned_length, sample_indices = self.get_data(index)
        video_labels, point_labels, target_distribution = self.get_label(
            index, aligned_length, sample_indices
        )

        stored_info = {
            'new_dense_anno': self.stored_info_all['new_dense_anno'][index],
            'sequence_score': self.stored_info_all['sequence_score'][index],
        }

        return (
            index,
            inputs,
            video_labels,
            point_labels,
            stored_info,
            self.vid_list[index],
            aligned_length,
            target_distribution,
        )

    def downsample_and_align(
        self, rgb, mfcc, T_rgb, D_rgb, T_mfcc=None, D_mfcc=None, keep_last=True, step=16
    ):
        # 先将内存映射的特征复制为普通 NumPy 数组。
        if isinstance(rgb, np.memmap):
            rgb = np.array(rgb)
        if isinstance(mfcc, np.memmap):
            mfcc = np.array(mfcc)
        if T_mfcc is None or D_mfcc is None:
            T_mfcc, D_mfcc = mfcc.shape
        # 按步长划分完整块，每块取第一帧。
        full_blocks = T_rgb // step
        sampled_rgb = rgb[: full_blocks * step].reshape(full_blocks, step, D_rgb)[:, 0, :]

        # 保留尾块时追加最后一帧。
        if keep_last and T_rgb % step != 0:
            sampled_rgb = np.vstack([sampled_rgb, rgb[-1:]])

        # 音频沿用相同步长，索引范围限制在有效音频长度内。
        audio_indices = np.arange(0, min(full_blocks * step, T_mfcc), step)
        sampled_audio = mfcc[audio_indices]

        # 若画面补了尾帧且音频更短，追加最后一个有效音频位置。
        if keep_last and T_rgb % step != 0 and len(sampled_audio) < len(sampled_rgb):
            last_audio_index = min(T_mfcc - 1, len(mfcc) - 1)
            sampled_audio = np.vstack([sampled_audio, mfcc[last_audio_index : last_audio_index + 1]])
        return sampled_rgb, sampled_audio

    def get_data(self, index):
        video_id = self.vid_list[index]

        aligned_length = 0

        if self.modal == 'all':
            rgb_path = os.path.join(self.feature_path[0], video_id + '.npy')
            if not os.path.exists(rgb_path):
                raise FileNotFoundError(f"RGB feature file not found: {rgb_path}")
            rgb_features = np.load(rgb_path).astype(np.float32)

            audio_path = os.path.join(self.feature_path[1], video_id + '.npy')
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"MFCC feature file not found: {audio_path}")
            audio_features = np.load(audio_path).astype(np.float32)

            face_path = os.path.join(self.feature_path[2], video_id + '.npy')
            face_features = np.load(face_path).astype(np.float32)

            modalities = [rgb_features, audio_features, face_features]
            feature_dims = tuple(array.shape[1] if array.ndim == 2 else None for array in modalities)
            if feature_dims != (1024, 60, 256):
                raise ValueError(
                    f"{video_id}: unsupported feature dimensions {feature_dims}; this loader "
                    "requires the VideoSenti layout (1024, 60, 256)."
                )
            sequence_lengths = tuple(len(array) for array in modalities)
            # 32 个音频帧对应一个特征步。取三路共有的完整步数，截去各自多余的尾部。
            aligned_length = min(sequence_lengths[0], sequence_lengths[1] // 32, sequence_lengths[2])
            if not aligned_length:
                raise ValueError(f"{video_id}: inconsistent temporal lengths {sequence_lengths}")
            if not all(np.isfinite(array).all() for array in modalities):
                raise ValueError(f"{video_id}: non-finite feature values")
            rgb_features = rgb_features[:aligned_length]
            face_features = face_features[:aligned_length]
            audio_features = audio_features[: aligned_length * 32].reshape(aligned_length, 32, 60)
            audio_features = (audio_features + 50.0) / 80.0
            # 三路特征共用采样索引，保证同一位置对应同一时间步。
            if self.sampling == 'random':
                sample_indices = self.random_perturb(aligned_length)
            elif self.sampling == 'uniform':
                sample_indices = self.uniform_sampling(aligned_length)
            else:
                raise AssertionError('Not supported sampling !')

            rgb_features = rgb_features[sample_indices]
            audio_features = audio_features[sample_indices]
            face_features = face_features[sample_indices]
            sampled_features = [rgb_features, audio_features, face_features]
            return (
                [
                    torch.from_numpy(sampled_features[0]),
                    torch.from_numpy(sampled_features[1]),
                    torch.from_numpy(sampled_features[2]),
                ],
                aligned_length,
                sample_indices,
            )
        elif self.modal == 'rgb':
            single_modality = np.load(os.path.join(self.feature_path, video_id + '.npy')).astype(np.float32)

            aligned_length = single_modality.shape[0]

            if self.sampling == 'random':
                sample_indices = self.random_perturb(aligned_length)
            elif self.sampling == 'uniform':
                sample_indices = self.uniform_sampling(aligned_length)
            else:
                raise AssertionError('Not supported sampling !')

            single_modality = single_modality[sample_indices]

            return torch.from_numpy(single_modality), aligned_length, sample_indices

        elif self.modal == 'audio':
            single_modality = np.load(os.path.join(self.feature_path, video_id + '.npy')).astype(np.float32)
            audio_steps = int(single_modality.shape[0] / 32)
            single_modality = single_modality[: audio_steps * 32].reshape(audio_steps, 32, 60)
            # 单独读取音频时沿用多模态输入的归一化方式。
            single_modality = (single_modality + 50) / 80
            aligned_length = single_modality.shape[0]

            if self.sampling == 'random':
                sample_indices = self.random_perturb(aligned_length)
            elif self.sampling == 'uniform':
                sample_indices = self.uniform_sampling(aligned_length)
            else:
                raise AssertionError('Not supported sampling !')

            single_modality = single_modality[sample_indices]

            return torch.from_numpy(single_modality), aligned_length, sample_indices

    def get_label(self, index, vid_num_seg, sample_idx):
        video_id = self.vid_list[index]
        video_labels = np.zeros(self.num_classes, dtype=np.float32)
        class_distribution = np.zeros(self.num_classes, dtype=np.float32)
        point_labels = np.zeros((vid_num_seg, self.num_classes), dtype=np.float32)
        if self.mode != 'train' or self.supervision == 'video':
            for annotation in self.anno['database'][video_id]['annotations']:
                class_index = self.class_name_to_idx[annotation['label']]
                video_labels[class_index] = 1
                class_distribution[class_index] += 1
        elif self.supervision == 'point':
            point_rows = self.point_anno.get(video_id, [])
            if not point_rows:
                raise ValueError(f"{video_id}: no training point annotations")
            for row in point_rows:
                frame_index = float(row['point'])
                class_index = int(row['class_index'])
                if (
                    not np.isfinite(frame_index)
                    or frame_index < 0
                    or not 0 <= class_index < self.num_classes
                ):
                    raise ValueError(f"{video_id}: invalid point annotation {row}")
                step_index = int(frame_index / 16)
                if step_index >= vid_num_seg:
                    raise ValueError(
                        f"{video_id}: point {frame_index} maps to {step_index}, outside "
                        f"{vid_num_seg} feature steps; restore feature coverage before training"
                    )
                # 训练按标注点对应的特征步赋值，目标类为 0.9，其他类的初始值为 0.1。
                if not point_labels[step_index].any():
                    point_labels[step_index] = 0.1
                point_labels[step_index, class_index] = 0.9
                video_labels[class_index] = 1
                class_distribution[class_index] += 1
        else:
            raise ValueError(f"Unsupported supervision: {self.supervision}")
        annotation_count = class_distribution.sum()
        if annotation_count:
            class_distribution /= annotation_count
        return video_labels, torch.from_numpy(point_labels[sample_idx]), class_distribution

    def mix_video_points_label(self, n=0):
        self.point_anno = {}
        with open(os.path.join(self.data_path, 'point_label.csv'), newline='') as handle:
            reader = csv.DictReader(handle)
            required = {'video_id', 'point', 'class_index'}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"point_label.csv requires columns {sorted(required)}")
            for row in reader:
                self.point_anno.setdefault(row['video_id'], []).append(row)

    def random_perturb(self, length):
        if self.num_segments == length or self.num_segments == -1:
            return np.arange(length).astype(int)
        sample_indices = np.arange(self.num_segments) * length / self.num_segments
        for bin_index in range(self.num_segments):
            if bin_index < self.num_segments - 1:
                if int(sample_indices[bin_index]) != int(sample_indices[bin_index + 1]):
                    sample_indices[bin_index] = np.random.choice(
                        range(int(sample_indices[bin_index]), int(sample_indices[bin_index + 1]) + 1)
                    )
                else:
                    sample_indices[bin_index] = int(sample_indices[bin_index])
            else:
                if int(sample_indices[bin_index]) < length - 1:
                    sample_indices[bin_index] = np.random.choice(
                        range(int(sample_indices[bin_index]), length)
                    )
                else:
                    sample_indices[bin_index] = int(sample_indices[bin_index])
        return sample_indices.astype(int)

    def uniform_sampling(self, length):
        if length <= self.num_segments or self.num_segments == -1:
            return np.arange(length).astype(int)
        sample_indices = np.arange(self.num_segments) * length / self.num_segments
        sample_indices = np.floor(sample_indices)
        return sample_indices.astype(int)

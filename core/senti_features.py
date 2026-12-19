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
    with open(path, encoding="utf-8-sig") as f:
        ids = [line.strip() for line in f if line.strip()]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"Empty split or duplicate video IDs in {path}")
    return ids


class SentiFeature(data.Dataset):
    def __init__(self, data_path, mode, modal, feature_fps, num_segments, sampling, seed=-1, supervision='point'):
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
            for _modal in ['rgb', 'logmfcc','img']: #use other modal features 
                self.feature_path.append(os.path.join(data_path, 'features', self.mode, _modal))
        else:
            self.feature_path = os.path.join(data_path, 'features', self.mode, self.modal)

        split_path = os.path.join(data_path, 'split_{}.txt'.format(self.mode))
        self.vid_list = read_ids(split_path)

        if self.modal == 'all':
            missing = [
                vid_name for vid_name in self.vid_list
                if not all(os.path.exists(os.path.join(path, vid_name + '.npy')) for path in self.feature_path)
            ]
            if missing and self.mode == 'train':
                raise FileNotFoundError(f"Missing {self.mode} features: {missing}")
            if missing:
                print(f"[Warning] Skipping {len(missing)} incomplete {self.mode} samples: {missing}", flush=True)
                missing_set = set(missing)
                self.vid_list = [vid_name for vid_name in self.vid_list if vid_name not in missing_set]
                if not self.vid_list:
                    raise FileNotFoundError(f"Missing all {self.mode} features: {missing}")

        with open(os.path.join(data_path, 'fps_dict.json')) as handle:
            self.fps_dict = json.load(handle)

        anno_path = os.path.join(data_path, 'gt.json')
        anno_file = open(anno_path, 'r')
        self.anno = json.load(anno_file)
        anno_file.close()
        
        self.class_name_to_idx = dict((v, k) for k, v in config.class_dict.items())        
        self.num_classes = len(self.class_name_to_idx.keys())
        self.point_path = os.path.join(data_path, 'point_gaussian', 'train')
        
        if self.supervision == 'point' and self.mode == 'train':
            self.mix_video_points_label()
            
            
        self.stored_info_all = {'new_dense_anno': [-1] * len(self.vid_list), 'sequence_score': [-1] * len(self.vid_list)}

    def __len__(self):
        return len(self.vid_list)

    def __getitem__(self, index):
        data, vid_num_seg, sample_idx = self.get_data(index)
        label, point_anno, label_distribution = self.get_label(index, vid_num_seg, sample_idx)

        stored_info = {'new_dense_anno': self.stored_info_all['new_dense_anno'][index], 'sequence_score': self.stored_info_all['sequence_score'][index]}

        return index, data, label, point_anno, stored_info, self.vid_list[index], vid_num_seg, label_distribution

    def downsample_and_align(self,rgb, mfcc, T_rgb, D_rgb, T_mfcc=None, D_mfcc=None, keep_last=True, step=16):
        # 确保输入是numpy数组而不是内存视图
        if isinstance(rgb, np.memmap):
            rgb = np.array(rgb)
        if isinstance(mfcc, np.memmap):
            mfcc = np.array(mfcc)
        if T_mfcc is None or D_mfcc is None:
            T_mfcc, D_mfcc = mfcc.shape
        # 计算下采样后的块数
        n_blocks = T_rgb // step
        rgb_down = rgb[:n_blocks*step].reshape(n_blocks, step, D_rgb)[:, 0, :]
        
        # 处理最后一帧
        if keep_last and T_rgb % step != 0:
            rgb_down = np.vstack([rgb_down, rgb[-1:]])
        
        # 对齐MFCC特征
        # 确保索引不超过MFCC的长度
        indices = np.arange(0, min(n_blocks*step, T_mfcc), step)
        mfcc_down = mfcc[indices]
        
        # 处理最后一帧
        if keep_last and T_rgb % step != 0 and len(mfcc_down) < len(rgb_down):
            # 确保不会越界
            last_idx = min(T_mfcc - 1, len(mfcc) - 1)
            mfcc_down = np.vstack([mfcc_down, mfcc[last_idx:last_idx+1]])
        return rgb_down, mfcc_down
       

    def get_data(self, index):
        vid_name = self.vid_list[index]

        vid_num_seg = 0

        if self.modal == 'all':
            rgb_feature_path = os.path.join(self.feature_path[0], vid_name + '.npy')
            if not os.path.exists(rgb_feature_path):
                raise FileNotFoundError(f"RGB feature file not found: {rgb_feature_path}")
            rgb_feature = np.load(rgb_feature_path).astype(np.float32)

            # 检查并加载 MFCC 特征
            mfcc_feature_path = os.path.join(self.feature_path[1], vid_name + '.npy')
            if not os.path.exists(mfcc_feature_path):
                raise FileNotFoundError(f"MFCC feature file not found: {mfcc_feature_path}")
            mfcc_feature = np.load(mfcc_feature_path).astype(np.float32)

            # 检查并加载图像特征
            img_feature_path = os.path.join(self.feature_path[2], vid_name + '.npy')
            img_feature = np.load(img_feature_path).astype(np.float32)

            features = [rgb_feature, mfcc_feature, img_feature]
            dims = tuple(f.shape[1] if f.ndim == 2 else None for f in features)
            if dims != (1024, 60, 256):
                raise ValueError(
                    f"{vid_name}: unsupported feature dimensions {dims}; this loader "
                    "requires the VideoSenti layout (1024, 60, 256)."
                )
            lengths = tuple(len(f) for f in features)
            vid_num_seg = min(lengths[0], lengths[1] // 32, lengths[2])
            if not vid_num_seg:
                raise ValueError(f"{vid_name}: inconsistent temporal lengths {lengths}")
            if not all(np.isfinite(f).all() for f in features):
                raise ValueError(f"{vid_name}: non-finite feature values")
            rgb_feature = rgb_feature[:vid_num_seg]
            img_feature = img_feature[:vid_num_seg]
            mfcc_feature = mfcc_feature[:vid_num_seg * 32].reshape(vid_num_seg, 32, 60)
            mfcc_feature = (mfcc_feature + 50.0) / 80.0
            # print(rgb_feature.shape[0],mfcc_feature.shape[0],img_feature.shape[0])
            if self.sampling == 'random':
                sample_idx = self.random_perturb(vid_num_seg)
            elif self.sampling == 'uniform':
                sample_idx = self.uniform_sampling(vid_num_seg)
            else:
                raise AssertionError('Not supported sampling !')

            rgb_feature = rgb_feature[sample_idx]
            mfcc_feature = mfcc_feature[sample_idx]
            img_feature=img_feature[sample_idx]
            # 
            # print(rgb_feature.shape,mfcc_feature.shape,img_feature.shape)
            feature = [rgb_feature, mfcc_feature,img_feature]
            return [torch.from_numpy(feature[0]),torch.from_numpy(feature[1]),torch.from_numpy(feature[2])], vid_num_seg, sample_idx
        elif self.modal == 'rgb':
            feature = np.load(os.path.join(self.feature_path,
                                    vid_name + '.npy')).astype(np.float32)

            vid_num_seg = feature.shape[0]

            if self.sampling == 'random':
                sample_idx = self.random_perturb(vid_num_seg)
            elif self.sampling == 'uniform':
                sample_idx = self.uniform_sampling(vid_num_seg)
            else:
                raise AssertionError('Not supported sampling !')

            feature = feature[sample_idx]

            return torch.from_numpy(feature), vid_num_seg, sample_idx

        elif self.modal == 'audio':
            feature = np.load(os.path.join(self.feature_path,
                                    vid_name + '.npy')).astype(np.float32)
            T = int(feature.shape[0]/32)
            feature = feature[:T*32].reshape(T,32,60)
            # transform
            feature = (feature+50)/80
            vid_num_seg = feature.shape[0]

            if self.sampling == 'random':
                sample_idx = self.random_perturb(vid_num_seg)
            elif self.sampling == 'uniform':
                sample_idx = self.uniform_sampling(vid_num_seg)
            else:
                raise AssertionError('Not supported sampling !')

            feature = feature[sample_idx]

            return torch.from_numpy(feature), vid_num_seg, sample_idx

    def get_label(self, index, vid_num_seg, sample_idx):
        vid_name = self.vid_list[index]
        label = np.zeros(self.num_classes, dtype=np.float32)
        distribution = np.zeros(self.num_classes, dtype=np.float32)
        point_label = np.zeros((vid_num_seg, self.num_classes), dtype=np.float32)
        if self.mode != 'train' or self.supervision == 'video':
            for anno in self.anno['database'][vid_name]['annotations']:
                cls = self.class_name_to_idx[anno['label']]
                label[cls] = 1
                distribution[cls] += 1
        elif self.supervision == 'point':
            rows = self.point_anno.get(vid_name, [])
            if not rows:
                raise ValueError(f"{vid_name}: no training point annotations")
            for row in rows:
                point = float(row['point'])
                cls = int(row['class_index'])
                if not np.isfinite(point) or point < 0 or not 0 <= cls < self.num_classes:
                    raise ValueError(f"{vid_name}: invalid point annotation {row}")
                position = int(point / 16)
                if position >= vid_num_seg:
                    raise ValueError(
                        f"{vid_name}: point {point} maps to {position}, outside "
                        f"{vid_num_seg} feature steps; restore feature coverage before training"
                    )
                # Only annotated points supply supervision; true boundaries are not read.
                if not point_label[position].any():
                    point_label[position] = 0.1
                point_label[position, cls] = 0.9
                label[cls] = 1
                distribution[cls] += 1
        else:
            raise ValueError(f"Unsupported supervision: {self.supervision}")
        total = distribution.sum()
        if total:
            distribution /= total
        return label, torch.from_numpy(point_label[sample_idx]), distribution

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
        samples = np.arange(self.num_segments) * length / self.num_segments
        for i in range(self.num_segments):
            if i < self.num_segments - 1:
                if int(samples[i]) != int(samples[i + 1]):
                    samples[i] = np.random.choice(range(int(samples[i]), int(samples[i + 1]) + 1))
                else:
                    samples[i] = int(samples[i])
            else:
                if int(samples[i]) < length - 1:
                    samples[i] = np.random.choice(range(int(samples[i]), length))
                else:
                    samples[i] = int(samples[i])
        return samples.astype(int)


    def uniform_sampling(self, length):
        if length <= self.num_segments or self.num_segments == -1:
            return np.arange(length).astype(int)
        samples = np.arange(self.num_segments) * length / self.num_segments
        samples = np.floor(samples)
        return samples.astype(int)

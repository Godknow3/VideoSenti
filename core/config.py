import numpy as np
import os


class Config(object):
    def __init__(self, args):
        self.lr = args.lr
        self.num_iters = args.steps
        self.num_classes = 2
        self.modal = 'all'
        self.len_feature = 1024
        self.batch_size = args.batch_size
        self.data_path = args.data_path
        self.output_path = args.output_path
        self.num_workers = args.num_workers
        self.lambdas = args.lambdas
        self.bspg_smoothing = bool(args.bspg_smoothing)
        self.early_stop_start = args.early_stop_start
        self.r_act = args.r_act
        # 候选区间分别按类别响应和前景分数扫描阈值。
        self.class_thresh = args.class_th
        self.act_thresh_cas = np.arange(0, 0.25, 0.025)
        self.act_thresh_agnostic = np.arange(0.4, 0.75, 0.025)
        self.scale = args.scale
        self.audio_context = args.audio_context
        self.split_seed = args.split_seed
        self.split = getattr(args, "split", "val")
        self.gt_path = os.path.join(self.data_path, 'gt.json')
        self.model_file = args.model_file
        self.seed = args.seed
        self.feature_fps = 25

    def __str__(self):
        settings = vars(self)
        setting_names = sorted(settings.keys())
        return '\n'.join("- %s: %s" % (name, settings[name]) for name in setting_names)


class_dict = {0: 'n', 1: 'p'}

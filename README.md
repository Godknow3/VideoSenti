# VideoSenti

VideoSenti 用视频画面、音频和人脸三路特征定位正向与负向情感片段。模型按时间步估计情感响应，解码后输出类别、起止秒数和置信度。页面支持查看预测时间轴、关联原始视频和导出 CSV。

## 仓库内容

- `core/` 包含特征对齐、融合网络、训练损失、候选区间解码和评测程序。
- `tools/` 包含本地推理服务、图表、消融实验和参数敏感性分析脚本。
- `tests/` 包含单元测试与小规模 CPU 冒烟测试。
- 根目录与 `data/` 下共 11 个 Notebook，保留可执行单元，清除了历史运行输出。优先使用 `01_Prepare.ipynb`、`02_Audit.ipynb`、`03_Train.ipynb`。
- `VideoSenti.html` 可离线查看已内嵌的测试预测。同步回放需要相应视频。

当前代码快照独立于训练文件。模型文件按下表目录保存在单独的私有模型仓库。原始视频、特征、论文、实验存档和本机环境未放入本仓库。

## 运行环境与检查

使用已有 Python 环境。核心依赖见 [core/requirements.txt](core/requirements.txt)。数据准备和画图还使用 requests、matplotlib。下面的检查不依赖实际训练权重。

```bash
python -B -m unittest discover -s tests
python -B tests/smoke.py cpu
```

## 特征与模型

将 `split_train.txt`、`split_test.txt`、`point_label.csv`、`fps_dict.json`、`gt.json` 放在 `data/`。特征路径为 `data/features/{train,test}/{rgb,logmfcc,img}/视频ID.npy`。项目使用 [固定版本的数据集](https://huggingface.co/datasets/Cerilong/Sentiment_Localization/tree/1ebbbbf910c34053df4faa3535c2db54e14b766c)。保留的辅助脚本 `data/fetch_selected.py` 另需分卷目录缓存 `data/index.bin`。

| 模型目录 | 音频取邻 | 局部平滑 | 最佳步数 | 运行参数 |
|---|---|---|---:|---|
| `legacy-smooth` | 循环 | 开 | 280 | `--audio_context legacy --bspg_smoothing 1` |
| `continuous-smooth` | 连续 | 开 | 600 | `--audio_context continuous --bspg_smoothing 1` |
| `continuous-raw` | 连续 | 关 | 280 | `--audio_context continuous --bspg_smoothing 0` |
| `legacy-raw` | 循环 | 关 | 280 | `--audio_context legacy --bspg_smoothing 0` |

为每种配置使用单独的目录。推理使用 `model_seed_123.pkl` 以及同名 JSON 配置。继续训练使用 `latest.pt`，其中还包含优化器和随机数状态。请先校验 SHA-256，只加载可信来源的断点。续训时使用与原训练相同的配置和数据划分，将步数设为高于断点步数的目标值。程序会向断点所在目录写入结果，建议在工作副本中恢复。

以下命令假定已将连续取邻、开启平滑的最佳权重和配置放在 `weights/continuous-smooth/`，并按上述结构放好特征。

```bash
python -B core/main_eval.py --data_path data --model_file weights/continuous-smooth/model_seed_123.pkl --split test --device auto --audio_context continuous --bspg_smoothing 1
python -B tools/serve_demo.py --weights weights/continuous-smooth/model_seed_123.pkl --data data --device auto --port 8765 --open
```

原始 MP4 推理还需要 OpenCV、FFmpeg 与 FFprobe、`third_party/i3d/pytorch_i3d.py`、`weights/rgb_imagenet.pt` 和 `weights/ResEmoteNetBS32.pth`。这条路径在本地重建特征，正式评测使用已有特征。

## 参考

三路特征融合与点监督方法见 [Face-Guided Sentiment Boundary Enhancement for Weakly-Supervised Temporal Sentiment Localization](https://arxiv.org/abs/2603.14750)。评测代码保留 ActivityNet 的来源注释。原始数据、外部模型和第三方实现遵循各自的使用条件。

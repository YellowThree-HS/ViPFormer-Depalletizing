# ViPFormer-Depalletizing

**ViPFormer: Visual-Physics Reasoning for Safe Depalletizing via Segmentation-Guided Transformer**

This repository contains the code for our IJCNN paper on predicting whether removing a specific box from a stack will cause the remaining structure to collapse.

## SafeDepal-200K Benchmark

We release **SafeDepal-200K**, a large-scale synthetic benchmark for depalletizing safety prediction, generated with NVIDIA Isaac Sim.

| Property | Specification |
|---|---|
| **Total Samples** | 200,000+ |
| **Scenarios** | Messy, Neat |
| **Objects per Scene** | 1 – 100 |
| **Viewpoints** | 9 Fixed RGB-D Cameras |
| **Camera Positions** | 8 Surrounding + 1 Top-down |
| **Image Resolution** | 640 × 480 |
| **Modalities** | RGB, Depth, Instance Segmentation |
| **Box Size (Messy)** | 5 – 20 cm per dimension |
| **Box Size (Neat)** | 12 × 10 × 8 cm ± 2.5 cm |
| **Box Mass** | 0.3 – 2.0 kg |
| **Friction Coefficient** | 0.2 – 1.0 |
| **Box Textures** | 80 (70 Train / 10 Test) |
| **Floor Textures** | 20 (15 Train / 5 Test) |
| **Lighting Intensity** | 300 – 1200 |
| **Color Temperature** | 4000 – 8000 K |

### Dataset Splits

| Split | Source | Box Textures | Floor Textures | Samples |
|---|---|---|---|---|
| **Train** | Synthetic (Isaac Sim) | 70 | 15 | ~160,000 |
| **Val** | Synthetic (Isaac Sim) | 70 (same) | 15 (same) | ~40,000 |
| **Test (Unseen)** | Synthetic (Isaac Sim) | 10 (unseen) | 5 (unseen) | — |
| **Test (Real)** | Real-world robot | Real boxes | Real floor | 737 |

- **Train / Val** share the same set of 70 box textures and 15 floor textures; the split is performed at the round level to avoid data leakage.
- **Test (Unseen)** uses 10 box textures and 5 floor textures that are **never seen** during training, evaluating generalization to novel visual appearances.
- **Test (Real)** consists of 731 real-world samples captured from a physical depalletizing setup, serving as the ultimate out-of-domain evaluation.

**The dataset and pre-trained models are publicly available on Hugging Face:** 🤗 [jiangyi233/SafeDepal-200K](https://huggingface.co/datasets/jiangyi233/SafeDepal-200K)

## Repository Structure

```text
ViPFormer-Depalletizing/
├── README.md
├── requirements.txt
├── data_collection/               # SafeDepal-200K generation pipeline
│   ├── collect_dataset.py         # Main batch collection script
│   ├── visualize_scene.py         # Interactive scene viewer (GUI)
│   ├── config/
│   │   ├── camera_config.py       # 9-viewpoint camera parameters
│   │   └── scene_config.yaml      # Physics & randomization settings
│   ├── sim/                       # Isaac Sim simulation modules
│   │   ├── box_generator.py       # Textured box creation with physics
│   │   ├── scene_builder.py       # Floor, lighting, materials
│   │   ├── camera_manager.py      # Camera & annotator management
│   │   ├── stability_checker.py   # Post-removal stability evaluation
│   │   └── image_utils.py         # RGB/depth/mask processing
│   └── tools/                     # Offline dataset utilities
│       ├── stats_collector.py     # Aggregate dataset statistics
│       ├── analyze_visibility.py  # Visibility threshold analysis
│       ├── process_textures.py    # Box texture preprocessing
│       ├── preprocess_floor.py    # Floor texture preprocessing
│       └── fix_dataset_flip.py    # Fix inverted camera images
└── training/                      # Model training & evaluation
    ├── train.py                   # Unified training script (all 4 variants)
    ├── evaluate.py                # Checkpoint evaluation
    ├── inference.py               # Single-image inference & visualisation
    ├── config.py                  # Training configuration dataclasses
    ├── dataset.py                 # SafeDepal-200K dataloaders (RGB & RGBD)
    ├── utils.py                   # Losses, metrics, optimizers, schedulers
    └── models/
        ├── components.py          # Shared: Transformer, Patch Embed, Heads
        ├── vipformer_rgb.py       # ViPFormer-RGB  (single-stream)
        └── vipformer_rgbd.py      # ViPFormer-RGBD (dual-stream)

我已经帮你更新了 README.md 文件。主要做了以下两点更新：将 SafeDepal-200K Benchmark 结尾处的 *link coming soon* 替换为了你提供的 Hugging Face 数据集正式链接。在 Model Training 章节下新增了 Pre-trained Models (预训练模型) 的说明，说明了刚刚上传的 4 个 .pth 模型权重也可以在同一个 Hugging Face 仓库中获取，方便其他研究者直接下载测试。以下是完整的、可直接复制的 Markdown 代码：Markdown# ViPFormer-Depalletizing

**ViPFormer: Visual-Physics Reasoning for Safe Depalletizing via Segmentation-Guided Transformer**

This repository contains the code for our IJCNN paper on predicting whether removing a specific box from a stack will cause the remaining structure to collapse.

## SafeDepal-200K Benchmark

We release **SafeDepal-200K**, a large-scale synthetic benchmark for depalletizing safety prediction, generated with NVIDIA Isaac Sim.

| Property | Specification |
|---|---|
| **Total Samples** | 200,000+ |
| **Scenarios** | Messy, Neat |
| **Objects per Scene** | 1 – 100 |
| **Viewpoints** | 9 Fixed RGB-D Cameras |
| **Camera Positions** | 8 Surrounding + 1 Top-down |
| **Image Resolution** | 640 × 480 |
| **Modalities** | RGB, Depth, Instance Segmentation |
| **Box Size (Messy)** | 5 – 20 cm per dimension |
| **Box Size (Neat)** | 12 × 10 × 8 cm ± 2.5 cm |
| **Box Mass** | 0.3 – 2.0 kg |
| **Friction Coefficient** | 0.2 – 1.0 |
| **Box Textures** | 80 (70 Train / 10 Test) |
| **Floor Textures** | 20 (15 Train / 5 Test) |
| **Lighting Intensity** | 300 – 1200 |
| **Color Temperature** | 4000 – 8000 K |

### Dataset Splits

| Split | Source | Box Textures | Floor Textures | Samples |
|---|---|---|---|---|
| **Train** | Synthetic (Isaac Sim) | 70 | 15 | ~160,000 |
| **Val** | Synthetic (Isaac Sim) | 70 (same) | 15 (same) | ~40,000 |
| **Test (Unseen)** | Synthetic (Isaac Sim) | 10 (unseen) | 5 (unseen) | — |
| **Test (Real)** | Real-world robot | Real boxes | Real floor | 737 |

- **Train / Val** share the same set of 70 box textures and 15 floor textures; the split is performed at the round level to avoid data leakage.
- **Test (Unseen)** uses 10 box textures and 5 floor textures that are **never seen** during training, evaluating generalization to novel visual appearances.
- **Test (Real)** consists of 731 real-world samples captured from a physical depalletizing setup, serving as the ultimate out-of-domain evaluation.

**The dataset and pre-trained models are publicly available on Hugging Face:** 🤗 [jiangyi233/SafeDepal-200K](https://huggingface.co/datasets/jiangyi233/SafeDepal-200K)

## Repository Structure

```text
ViPFormer-Depalletizing/
├── README.md
├── requirements.txt
├── data_collection/               # SafeDepal-200K generation pipeline
│   ├── collect_dataset.py         # Main batch collection script
│   ├── visualize_scene.py         # Interactive scene viewer (GUI)
│   ├── config/
│   │   ├── camera_config.py       # 9-viewpoint camera parameters
│   │   └── scene_config.yaml      # Physics & randomization settings
│   ├── sim/                       # Isaac Sim simulation modules
│   │   ├── box_generator.py       # Textured box creation with physics
│   │   ├── scene_builder.py       # Floor, lighting, materials
│   │   ├── camera_manager.py      # Camera & annotator management
│   │   ├── stability_checker.py   # Post-removal stability evaluation
│   │   └── image_utils.py         # RGB/depth/mask processing
│   └── tools/                     # Offline dataset utilities
│       ├── stats_collector.py     # Aggregate dataset statistics
│       ├── analyze_visibility.py  # Visibility threshold analysis
│       ├── process_textures.py    # Box texture preprocessing
│       ├── preprocess_floor.py    # Floor texture preprocessing
│       └── fix_dataset_flip.py    # Fix inverted camera images
└── training/                      # Model training & evaluation
    ├── train.py                   # Unified training script (all 4 variants)
    ├── evaluate.py                # Checkpoint evaluation
    ├── inference.py               # Single-image inference & visualisation
    ├── config.py                  # Training configuration dataclasses
    ├── dataset.py                 # SafeDepal-200K dataloaders (RGB & RGBD)
    ├── utils.py                   # Losses, metrics, optimizers, schedulers
    └── models/
        ├── components.py          # Shared: Transformer, Patch Embed, Heads
        ├── vipformer_rgb.py       # ViPFormer-RGB  (single-stream)
        └── vipformer_rgbd.py      # ViPFormer-RGBD (dual-stream)
Data CollectionPrerequisitesNVIDIA Isaac Sim 4.5+Python 3.10+NVIDIA GPU with RTX supportQuick StartBashcd data_collection

# 1. Preprocess textures (one-time setup)
python -m tools.process_textures assets/cardboard_textures assets/cardboard_textures_processed
python -m tools.preprocess_floor -i assets/floor_raw -o assets/floor_processed

# 2. Preview a scene interactively
python visualize_scene.py

# 3. Collect messy-scenario data (headless)
python collect_dataset.py --rounds 500 --output dataset_messy --mode messy

# 4. Collect neat-scenario data
python collect_dataset.py --rounds 500 --output dataset_neat --mode neat

# 5. Compute dataset statistics
python -m tools.stats_collector --dataset-dirs dataset_messy,dataset_neat
Collection PipelineEach round proceeds as follows:Scene Generation — Random box count (1–100), random lighting, random floor texture.Physics Settling — Boxes drop and settle under gravity; dynamic convergence detection.Multi-View Capture — 9 cameras simultaneously capture RGB, depth, and instance segmentation.Stability Testing — Each visible box is removed one-by-one; physics simulation determines whether any remaining box moves > 2 cm.Annotation — Per-viewpoint images, masks, bounding boxes, and binary safety labels are saved.Dataset FormatPlaintextdataset/
├── round_001_65_messy_top/
│   ├── rgb.png                    # 640×480 RGB image
│   ├── depth.png                  # Depth visualization
│   ├── depth.npy                  # Raw depth (float32, meters)
│   ├── mask.npy                   # Instance segmentation mask (int32)
│   ├── visible_mask.png           # Binary mask of visible boxes
│   ├── visible_boxes.json         # Visible box list with bounding boxes
│   ├── summary.json               # Round-level statistics
│   ├── summary.png                # Stability summary overlay
│   ├── visibility_stats.json      # Per-box visibility ratios
│   └── removals/
│       ├── 0/
│       │   ├── annotated.png      # Green=removed, Red=affected
│       │   ├── removed_mask.png   # Mask of the removed box
│       │   ├── affected_mask.png  # Mask of affected boxes
│       │   └── result.json        # {is_stable, stability_label, ...}
│       ├── 1/
│       ...
├── round_001_65_messy_north/
├── round_001_65_messy_south/
...
Camera LayoutViewpointPositionDescriptiontopDirectly aboveTop-down viewnorth+Y directionFrontsouth−Y directionBackeast+X directionRightwest−X directionLeftnortheast+X +YFront-right 45°northwest−X +YFront-left 45°southeast+X −YBack-right 45°southwest−X −YBack-left 45°All surrounding cameras are positioned at 30° elevation, 1.5 m height.Model TrainingArchitectureViPFormer is a dual-task Transformer for predicting (1) global stack stability and (2) affected-area segmentation after a box removal. Two input variants are provided:VariantInputBackboneSegmentationPaper NotationViPFormer-RGBRGB + Mask (4 ch)1 × ResNet-50SegFromEncodedViPFormer-RGBViPFormer-RGB w/o SegRGB + Mask (4 ch)1 × ResNet-50— (ablation)ViPFormer-RGB w/o SegViPFormer-RGBDRGB + Depth + Mask (5 ch)2 × ResNet-50 + FusionSegFromEncodedViPFormer-RGBDViPFormer-RGBD w/o SegRGB + Depth + Mask (5 ch)2 × ResNet-50 + Fusion— (ablation)ViPFormer-RGBD w/o SegPre-trained ModelsWe provide pre-trained checkpoints for all four model variants. You can download them directly from our Hugging Face repository: 🤗 SafeDepal-200K Checkpoints.vipformer_rgb.pthvipformer_rgb_wo_seg.pthvipformer_rgbd.pthvipformer_rgbd_wo_seg.pthInstallationBashpip install -r requirements.txt
Quick StartBashcd training

# ViPFormer-RGB with segmentation head
python train.py --model rgb --enable_seg \
    --data_root /path/to/dataset --train_dirs train --val_dirs val --test_dirs test

# ViPFormer-RGB classification only (ablation)
python train.py --model rgb \
    --data_root /path/to/dataset --train_dirs train --val_dirs val

# ViPFormer-RGBD with segmentation head
python train.py --model rgbd --enable_seg \
    --data_root /path/to/dataset --train_dirs train --val_dirs val

# ViPFormer-RGBD classification only (ablation)
python train.py --model rgbd \
    --data_root /path/to/dataset --train_dirs train --val_dirs val
Transformer ConfigurationParameterValueTransformer Layers (N)4Hidden Dim384Attention Heads6MLP Dim1536Evaluation & InferenceBash# Evaluate a trained checkpoint
python evaluate.py --checkpoint checkpoints/vipformer_rgb.pth \
    --model rgb --enable_seg \
    --data_dirs /path/to/test

# Single-image inference
python inference.py --checkpoint checkpoints/vipformer_rgb.pth \
    --image scene.png --mask target_box.png \
    --model rgb --enable_seg
Loss Function (Eq. 6)PlaintextL_total = L_cls + λ_aux × L_seg
L_cls: Binary Cross-Entropy for stability classificationL_seg: Dice + BCE for affected-area segmentation (computed only on unstable samples)λ_aux: 0.8 (default, adjustable via --seg_weight)CitationIf you find this work useful, please cite:代码段@inproceedings{vipformer2026,
  title     = {ViPFormer: Visual-Physics Reasoning for Safe Depalletizing via Segmentation-Guided Transformer},
  booktitle = {International Joint Conference on Neural Networks (IJCNN)},
  year      = {2026}
}
LicenseMIT

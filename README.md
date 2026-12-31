# Comparative Baselines for HA-DenseVLN

[![GitHub Main Repo](https://img.shields.io/badge/GitHub-MeanFlowVLN-181717?logo=github)](https://github.com/jackmei1314/MeanFlowVLN)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Baseline%20Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Jackmei1314/MeanFlowVLN-Baselines)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-HA--DenseVLN%20Dataset-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/Jackmei1314/MeanFlowVLNDataset)

Standalone implementations, unified training/evaluation launch scripts (`run.sh`), and released checkpoints for all comparative baselines evaluated on **HA-DenseVLN** in *Object-Centric Action Dynamics with MeanFlow for High-Altitude UAV Navigation*.

---

## Directory Structure

```text
<workspace>/
├── datasets/
└── compared_methods/
    ├── README.md
    ├── weights/
    │   ├── pretrained_weights/
    │   ├── AVDN-TF/
    │   ├── AVDN-LSTM/
    │   ├── TG-GAT/
    │   ├── AerialVLN/
    │   ├── HETT/
    │   ├── SatNav/
    │   ├── UrbanNav/
    │   └── TravelUAV/
    ├── AVDN-TF/
    ├── AVDN-LSTM/
    ├── TG-GAT/
    ├── AerialVLN/
    ├── HETT/
    ├── SatNav/
    ├── UrbanNav/
    ├── TravelUAV/
    └── PromptVLMVLN/
```

---

## Pretrained Weights & Dataset Download

```bash
# Download HA-DenseVLN dataset -> ../../datasets
hf download Jackmei1314/MeanFlowVLNDataset \
    --repo-type dataset \
    --local-dir ../datasets

# Download all baseline checkpoints & shared backbones -> ./weights
hf download Jackmei1314/MeanFlowVLN-Baselines \
    --local-dir ./weights
```

---

## Quick Overview (Model Architectures & Adaptations)

| Method | Visual Encoder | Text Encoder | Multimodal Fusion / Policy | Action Space | Key Adaptation on HA-DenseVLN |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AVDN-LSTM** | YOLOv3 / Darknet-53 (xView) | BERT | LSTM | Continuous 3D Waypoint | Human-attention supervision removed; teacher-student alternating supervision |
| **AVDN-TF** | YOLOv3 / Darknet-53 (xView) | BERT | Causal Transformer | Continuous 3D Waypoint | Human-attention supervision removed; teacher-student alternating supervision |
| **TG-GAT** | YOLOv5x (xView) | RoBERTa | Graph-Aware Transformer | Continuous 3D Waypoint | Graph attention retained; target-object grounding loss removed |
| **AerialVLN** | ResNet-50 | BERT | GRU | Discrete 8-way → Continuous 3D Waypoint | Visual encoder fine-tuned; adapted to continuous 3D waypoints |
| **HETT** | YOLOv3 / Darknet-53 (xView) | BERT | Two-Stage History-Enhanced Transformer | Continuous 3D Waypoint | Added altitude prediction head; landmark contour map removed |
| **SatNav (SwiftVLN)** | Qwen2.5-VL-3B Vision | Qwen2.5-VL-3B LLM | Qwen2.5-VL-3B (LoRA) | Discrete 7-action (`satnav7`) | Added 2 vertical-adjustment actions and 5× forward movement candidate |
| **UrbanNav** | DINOv2 (ViT-L/14) | CLIP (ViT-B/32) | FiLM + Transformer | Continuous 3D Waypoint | FiLM injection retained; multi-frame future supervision removed |
| **TravelUAV (L3)** | EVA-ViT-G | LLaMA-VID (Vicuna-7B) | LLaMA-VID (LoRA) + Trajectory Head | Discrete 8-way → Continuous 3D Waypoint | Assisted (L1) → Autonomous (L3) navigation; continuous 3D waypoints |
| **PromptVLMVLN** | API VLM Vision | API VLM LLM | Zero-Shot Prompting | Discrete (8 directions × 3 altitude modes × 3 movement distances) | Unified prompting with current + 4 historical views (DeepSeek / Qwen) |

---

## Inference Launch Commands

All `run.sh` scripts use relative paths (`DATASET_DIR=../../datasets`, `../weights/<method>/...`) and accept `GPU_ID`, `DATASET_DIR`, and `EVAL_SPLITS` overrides.

### 1. Classic Aerial VLN Baselines (`AVDN-TF`, `AVDN-LSTM`, `TG-GAT`, `AerialVLN`)
```bash
conda activate Detectron2
cd compared_methods/<METHOD>   # AVDN-TF | AVDN-LSTM | TG-GAT | AerialVLN

# Evaluate on val_seen, val_unseen, and t_unseen (default)
GPU_ID=0 bash run.sh eval

# Evaluate on a specific split or custom checkpoint
GPU_ID=0 EVAL_SPLITS=val_unseen bash run.sh eval ../weights/<METHOD>/best_val_unseen
```

### 2. HETT
```bash
conda activate Detectron2
cd compared_methods/HETT

GPU_ID=0 bash run.sh eval
```

### 3. SatNav (SwiftVLN)
```bash
conda activate swiftvln-runner
cd compared_methods/SatNav

# Set SPLIT to val_seen, val_unseen, or t_unseen
GPU_ID=0 SPLIT=val_unseen bash run.sh eval ../weights/SatNav/checkpoint-7584
```

### 4. UrbanNav
```bash
conda activate Detectron2
cd compared_methods/UrbanNav

GPU_ID=0 bash run.sh eval
```

### 5. TravelUAV (L3)
```bash
conda activate llamauav
cd compared_methods/TravelUAV

GPU_ID=0 bash run.sh eval
```

### 6. PromptVLMVLN (Zero-Shot DeepSeek / Qwen API Setup & Launch)

All API keys have been removed from the codebase (`PromptVLMVLN/PromptVLMBase.py` leaves `API_KEYS` empty). Configure your own API key via environment variables (recommended) or `--vlm_api_key` before running evaluation:

- **DeepSeek (`deepseek`)**:
  ```bash
  export DEEPSEEK_API_KEY="your_deepseek_api_key"
  ```
- **Qwen (`qwen`)** — supports both DashScope and QwenCloud (`sk-ws-...` keys automatically route to the QwenCloud endpoint):
  ```bash
  export DASHSCOPE_API_KEY="your_dashscope_api_key"
  # or for QwenCloud:
  export QWENCLOUD_API_KEY="your_qwencloud_api_key"
  ```
- **Run evaluation**:
  ```bash
  conda activate Detectron2
  cd compared_methods/PromptVLMVLN

  VLM_SPLIT=val_unseen bash run.sh eval deepseek
  VLM_SPLIT=val_unseen bash run.sh eval qwen
  # Or pass the key explicitly on the command line:
  VLM_SPLIT=val_unseen bash run.sh eval deepseek --vlm_api_key "your_key"
  ```

---

## Training Launch & Core Hyperparameters

Every trainable baseline can be launched from its own directory via `GPU_ID=0 bash run.sh train` (using the corresponding conda environment listed above).

| Method | Epochs | Batch Size | Optimizer | Peak LR / Min LR | Warmup | `max_action_len` | `iou_thresheld` | Core Hyperparameter Configuration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **AVDN-TF** | 150 | 4 | AdamW | `1e-5` / `1e-6` | 10 epochs | 10 | 0.6 | `demb=768`, `vision_demb=512`, `encoder_heads=12`, `encoder_layers=2`, `dropout=0.1`, `feedback=student`, `ml_weight=0.2`, `nss_w=0.1` |
| **AVDN-LSTM** | 150 | 4 | AdamW | `1e-5` / `1e-6` | 10 epochs | 10 | 0.6 | `demb=768`, `vision_demb=512`, `encoder_heads=12`, `dropout=0.1`, `feedback=student`, `ml_weight=0.2`, `nss_w=0.1` |
| **TG-GAT** | 150 | 4 | AdamW | `1e-5` / `1e-6` | 10 epochs | 10 | 0.6 | `demb=768`, `vision_demb=512`, `encoder_heads=12`, `encoder_layers=2`, `dropout=0.1`, `feedback=student`, `ml_weight=0.2` |
| **AerialVLN** | 150 | 4 | AdamW | `1e-5` / `1e-6` | 10 epochs | 10 | 0.6 | `demb=256`, `vision_demb=512`, `encoder_heads=12`, `dropout=0.1`, `feedback=student`, `ml_weight=0.2` |
| **HETT** | 50 | 2 | AdamW | `1e-4` | — | 20 | 0.6 | `map_size=240`, `grid_size=5`, `move_iteration=10`, `--predict_altitude`, `altitude_loss_weight=0.1`, `landmark_mode=none`, `feedback=student` |
| **SatNav (SwiftVLN)** | 10 | 8 | AdamW | `1e-4` (cosine) | 3% | 120 (discrete) | 0.6 | `env_type=satnav7`, LoRA (`rank=64`, `alpha=128`, `dropout=0.05`, `target_modules=all-linear`), `freeze_vit=true` |
| **UrbanNav** | 60 | 4 | AdamW | `1e-5` / `1e-6` | 10 epochs | 10 | 0.6 | `demb=768`, `vision_demb=512`, `dropout=0.1`, `feedback=student`, `ml_weight=0.2`, `nss_w=0.1` |
| **TravelUAV (L3)** | 20 | 1 | AdamW | `1e-5` / `1e-6` | 10 epochs | 10 | 0.6 | LoRA (`r=2`, `lora_alpha=8`, `lora_dropout=0.1`), `demb=768`, `vision_demb=512`, `dropout=0.1`, `feedback=teacher`, `ml_weight=0.2`, `nss_w=0.1` |

---

## Reference Results on HA-DenseVLN

### Overall Navigation Performance

| Method | Val Seen SPL (%) | Val Seen SR (%) | Val Seen GP (m) | Val Unseen SPL (%) | Val Unseen SR (%) | Val Unseen GP (m) | Test Unseen SPL (%) | Test Unseen SR (%) | Test Unseen GP (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeekV4-Flash** | 0.72 | 3.02 | 12.15 | 0.67 | 4.16 | 2.04 | 0.81 | 3.63 | 7.62 |
| **Qwen3.8-Flash** | 0.66 | 2.08 | -5.04 | 0.36 | 1.49 | -25.21 | 0.51 | 1.79 | 4.47 |
| **AVDN-LSTM** | 19.08 | 19.69 | 229.36 | 16.05 | 16.65 | 226.77 | 12.37 | 12.82 | 231.34 |
| **AVDN-TF** | 22.46 | 23.33 | 239.38 | 18.00 | 18.68 | 229.45 | 12.20 | 12.59 | 234.48 |
| **TG-GAT** | 24.04 | 24.79 | 242.81 | 16.66 | 17.81 | 224.41 | 11.05 | 11.43 | 224.54 |
| **AerialVLN** | 17.72 | 18.23 | 237.70 | 16.19 | 16.76 | 222.89 | 9.51 | 9.87 | 225.55 |
| **TravelUAV (L3)** | 0.60 | 0.60 | -62.35 | 0.32 | 0.32 | -53.96 | 0.06 | 0.06 | -46.40 |
| **UrbanNav** | 1.38 | 1.46 | -24.55 | 1.73 | 1.81 | -19.23 | 1.08 | 1.15 | -16.90 |
| **HETT** | 2.44 | 4.79 | 212.25 | 2.73 | 5.02 | 209.17 | 2.64 | 4.79 | 219.38 |
| **SatNav (SwiftVLN)** | 12.47 | 12.81 | 184.01 | 13.37 | 13.77 | 180.73 | 9.06 | 9.35 | 191.63 |
| **Ours ([MeanFlowVLN](https://github.com/jackmei1314/MeanFlowVLN))** | **39.70** | **42.60** | **252.60** | **30.81** | **33.30** | **232.66** | **22.38** | **23.96** | **233.58** |

### Difficulty-Stratified Performance on `t_unseen` (`endpoint_same_ratio`)

| Method | Easy SPL (%) | Easy SR (%) | Easy GP (m) | Medium SPL (%) | Medium SR (%) | Medium GP (m) | Hard SPL (%) | Hard SR (%) | Hard GP (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeekV4-Flash** | 0.66 | 3.81 | 0.69 | 1.27 | 5.20 | 40.58 | 0.51 | 1.90 | -18.36 |
| **Qwen3.8-Flash** | 0.75 | 2.25 | 4.41 | 0.66 | 2.43 | 13.34 | 0.12 | 0.69 | -4.32 |
| **AVDN-LSTM** | 13.03 | 13.53 | 228.92 | 15.40 | 15.94 | 241.21 | 8.69 | 9.00 | 223.90 |
| **AVDN-TF** | 14.86 | 15.27 | 228.97 | 13.77 | 14.21 | 251.88 | 7.98 | 8.30 | 222.61 |
| **TG-GAT** | 12.25 | 12.65 | 222.65 | 13.05 | 13.52 | 246.76 | 7.86 | 8.13 | 204.25 |
| **AerialVLN** | 9.98 | 10.38 | 221.31 | 11.54 | 11.96 | 240.18 | 7.01 | 7.27 | 215.18 |
| **TravelUAV (L3)** | 0.18 | 0.18 | -44.50 | 0.00 | 0.00 | -46.57 | 0.00 | 0.00 | -48.13 |
| **UrbanNav** | 1.10 | 1.19 | -17.56 | 1.79 | 1.91 | -15.56 | 0.35 | 0.35 | -17.58 |
| **HETT** | 2.93 | 5.37 | 214.43 | 2.19 | 3.99 | 223.22 | 2.78 | 5.02 | 220.51 |
| **SatNav (SwiftVLN)** | 9.73 | 10.05 | 188.31 | 9.75 | 10.05 | 203.11 | 7.69 | 7.96 | 183.49 |
| **Ours ([MeanFlowVLN](https://github.com/jackmei1314/MeanFlowVLN))** | **28.70** | **30.50** | **231.51** | **26.43** | **28.42** | **254.23** | **12.03** | **12.98** | **215.04** |

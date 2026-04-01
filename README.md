# FAS-VLM: Face Anti-Spoofing with Vision Language Model

Sistem klasifikasi Face Anti-Spoofing (FAS) 6-kelas menggunakan CLIP sebagai
backbone dengan **Prompt Learning** (CoOp/CoCoOp-style) dan **Tip-Adapter**
untuk fine-tuning yang efisien.

## Arsitektur

```
Input Image
    │
CLIP Visual Encoder  (🔒 frozen)
    │
Visual Features f_v ──────────────────────┐
    │                                      │
MetaNet (optional) → ctx conditioning     │  ← Tip-Adapter Cache
    │                                      │     [few-shot features]
Learnable Context Tokens [v₁..vₙ] + class│
    │                                      │
CLIP Text Encoder  (🔒 frozen)            │
    │                                      │
Text Features f_t → CLIP logits  ◄────────┘
                         │
                   + adapter logits
                         │
                   Final logits (6 classes)
```

**Parameter yang dilatih:**
- `prompt_learner.ctx` — context vectors (16 × 512 = 8K params)
- `prompt_learner.meta_net` — MetaNet MLP (~131K params)
- `tip_adapter.cache_keys/values` — few-shot cache
- `logit_scale` — temperature

Total trainable: ~140K — jauh lebih efisien dari full fine-tuning!

## Struktur Folder

```
fas_vlm/
├── configs/
│   └── config.yaml           ← SEMUA hyperparameter di sini
├── data/
│   └── dataset.py            ← Dataset, augmentation, dataloader
├── models/
│   ├── fas_vlm.py            ← FASVLMModel, PromptLearner, TipAdapter
│   └── cache_builder.py      ← Tip-Adapter cache extraction
├── trainers/
│   └── trainer.py            ← Training loop, metrics, checkpointing
├── prompts/
│   └── fas_prompts.py        ← Prompt engineering per class
├── utils/
│   └── utils.py              ← Config, seeding, logging utils
├── scripts/
│   └── zero_shot_eval.py     ← Zero-shot benchmark
├── train.py                  ← Entry point training
├── infer.py                  ← Inference script
└── requirements.txt
```

## Setup Data

```
data/
└── train/
    ├── realperson/
    │   ├── img001.jpg
    │   └── ...
    ├── fake_printed/
    ├── fake_mask/
    ├── fake_screen/
    ├── fake_mannequin/
    └── fake_unknown/
```

## Instalasi

```bash
pip install -r requirements.txt
```

## Training

```bash
# Training dasar
python train.py --config configs/config.yaml

# Override parameter dari CLI
python train.py --config configs/config.yaml \
    training.epochs=50 \
    training.batch_size=64 \
    prompt.n_ctx=32 \
    tip_adapter.mode=finetune

# Resume dari checkpoint
python train.py --config configs/config.yaml \
    training.resume=checkpoints/checkpoint_epoch10.pth
```

## Zero-Shot Evaluation (tanpa fine-tuning)

```bash
python scripts/zero_shot_eval.py \
    --config configs/config.yaml \
    --data_dir data/val
```

## Inference

```bash
# Single image
python infer.py \
    --checkpoint checkpoints/best_model.pth \
    --image path/to/face.jpg

# Folder
python infer.py \
    --checkpoint checkpoints/best_model.pth \
    --image_dir path/to/images/ \
    --output results.csv

# Zero-shot (tanpa checkpoint)
python infer.py --zero_shot --image path/to/face.jpg
```

## Modifikasi Utama via `config.yaml`

### Ganti Backbone CLIP
```yaml
model:
  backbone: "ViT-L/14"   # lebih besar, lebih akurat
```

### Context Token
```yaml
prompt:
  n_ctx: 32              # lebih banyak token = lebih ekspresif
  csc: true              # context per-class (lebih banyak params)
  ctx_init: "a face anti-spoofing sample of a"  # warm start
```

### Tip-Adapter Mode
```yaml
tip_adapter:
  mode: "training_free"  # atau "finetune"
  cache_shots: 32        # shots per class
  alpha: 1.0             # bobot adapter
  beta: 5.5              # sharpness similarity
```

### Augmentasi FAS-Spesifik
```yaml
augmentation:
  train:
    jpeg_compression: true
    jpeg_quality: [50, 85]   # lebih agresif
    random_noise: true
    noise_std: 0.03
```

## 6 Label & Prompt Engineering

| Label            | Deskripsi                    | Cues Visual                          |
|------------------|------------------------------|--------------------------------------|
| `realperson`     | Wajah asli manusia           | Skin texture, depth, micro-expression|
| `fake_printed`   | Foto cetak / print           | Moiré, flat depth, paper texture     |
| `fake_mask`      | Masker silikon/kertas        | Unnatural edges, rigid material      |
| `fake_screen`    | Replay via layar digital     | Screen glow, pixel grid, bezel       |
| `fake_mannequin` | Kepala manekin / boneka      | Hard plastic, no pore detail         |
| `fake_unknown`   | Serangan tak dikenal         | Anomalous presentation               |

Setiap kelas memiliki 20–30 prompt template dari 4 kategori:
1. Generic templates
2. FAS task-specific templates  
3. Attribute-rich templates (dengan visual cue spesifik)
4. Liveness/spoof contrastive templates

## Referensi

- [CLIP](https://arxiv.org/abs/2103.00020) - Radford et al., 2021
- [CoOp](https://arxiv.org/abs/2109.01134) - Zhou et al., 2022
- [CoCoOp](https://arxiv.org/abs/2203.05557) - Zhou et al., 2022
- [Tip-Adapter](https://arxiv.org/abs/2207.09519) - Zhang et al., 2022

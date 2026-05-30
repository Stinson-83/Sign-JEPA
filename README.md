# Sign-JEPA: Indian Sign Language → English Translation

Two-stage video-language model that translates Indian Sign Language (ISL) videos into English text using frozen V-JEPA2.1 embeddings, a Q-Former bridge, and a pretrained mT5 language model.

---

## Background

A prior phase of this project showed that frozen V-JEPA2.1 embeddings are excellent for sign-language *retrieval* (99.03% Top-5% on iSign) but poor for *translation* — a from-scratch BERT+GPT decoder over those embeddings reached only BLEU-4 = 1.04.

The hypothesis here: **the bottleneck is cross-modal alignment, not the visual encoder.** This project fixes that by (a) building explicit video-text alignment via a Q-Former bridge, (b) keeping a JEPA-style latent-prediction objective during Stage 1, and (c) generating with a pretrained mT5 language model in Stage 2.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA FLOW                                │
│                                                                 │
│  .pt file on disk                                               │
│  [N_clips, N_patches, 1408]                                     │
│         │                                                       │
│         │  SpatialPooler (mean over patches, offline)           │
│         ▼                                                       │
│  [N_clips, 1408]          ← one vector per clip                 │
│         │                                                       │
│         │  collate_fn (pad to batch max + build mask)           │
│         ▼                                                       │
│  [B, N_max, 1408]  +  mask [B, N_max]                          │
│         │                                                       │
│         │  temporal_pos_embed added                             │
│         ▼                                                       │
│  SignLanguageVideoQFormer  (32 learned query tokens)            │
│    ├── 28 temporal queries  ┐                                   │
│    └──  4 summary  queries  ┘  cross-attend into clip sequence  │
│         │                                                       │
│         ▼                                                       │
│  [B, 32, 768]             ← fixed size regardless of N_clips    │
│         │                                                       │
│    ┌────┴───────────────────────────────────────┐               │
│    │  STAGE 1                  STAGE 2           │               │
│    │                                             │               │
│    │  VTC ──► InfoNCE loss     ProjectionLayer π │               │
│    │  VTM ──► BCE loss         [B, 32, 768]       │               │
│    │  VTG ──► CE  loss              │             │               │
│    │  JEPA──► MSE/cosine loss   mT5 encoder       │               │
│    │          ψ predicts             │             │               │
│    │          text embedding     mT5 decoder       │               │
│    │                                 │             │               │
│    │                             English text      │               │
│    └────────────────────────────────────────────┘               │
└─────────────────────────────────────────────────────────────────┘
```

### Components

| Module | Trainable | Description |
|--------|-----------|-------------|
| `SignLanguageVideoQFormer` | ✅ Stage 1 + 2 | BLIP-2 Q-Former with temporal MoE FFN experts. 28 temporal + 4 summary queries cross-attend into clip sequence. |
| `JEPAPredictor` ψ | ✅ Stage 1 only | MLP mapping Q-Former output → text embedding space for the JEPA loss. |
| `vtm_head` | ✅ Stage 1 only | Linear 768→2, binary video-text matching classifier. |
| `lm_head` | ✅ Stage 1 only | Linear 768→vocab, video-grounded text generation within Q-Former. |
| `ProjectionLayer` π | ✅ Stage 2 only | Token-wise linear bridge from Q-Former (768) to mT5 input space (768). |
| `FrozenTextEncoder` | ❌ Frozen | mT5 shared embedding table + mean pooling. Produces JEPA targets and VTC anchors. |
| `MT5ForConditionalGeneration` | ❌ Frozen | Pretrained mT5-base. Takes projected Q-Former output as encoder, decodes English. |
| V-JEPA2.1 | ❌ Not in codebase | Embeddings precomputed offline. Never trained. |

---

## Stage 1 — Alignment Training

Trains the Q-Former to align video representations with text using four joint losses:

| Loss | Description |
|------|-------------|
| **VTC** | Symmetric InfoNCE between mean-pooled summary queries and frozen text embeddings. Temperature τ is learnable. |
| **VTM** | Binary classification of matched vs. mismatched (video, text) pairs. Hard negatives mined from VTC similarity scores. Bidirectional attention mask. |
| **VTG** | Autoregressive cross-entropy over BERT tokens, causal attention mask on text side. |
| **JEPA** | MSE (or cosine) regression: predictor ψ maps Q-Former output toward the frozen text encoder embedding of the target transcript. |

Combined: `L = λ_vtc·VTC + λ_vtm·VTM + λ_vtg·VTG + λ_jepa·JEPA`

**Saves:** `checkpoints/stage1/best.pt` — Q-Former weights, predictor, task heads, VTC temperature.

---

## Stage 2 — Generation Training

Loads Stage-1 Q-Former weights. Adds a projection layer π connecting Q-Former output to the frozen mT5 LM. Trains Q-Former (lower LR) and projection (higher LR) jointly via autoregressive cross-entropy.

```
Q-Former [B,32,768] → Projection π [B,32,768] → mT5 encoder → mT5 decoder → English
```

**Saves:** `checkpoints/stage2/best.pt` — Q-Former (continued), projection. mT5 base weights are never saved (always reloaded from HuggingFace since they're frozen).

---

## Repository Structure

```
sign-translation/
├── configs/
│   ├── data.yaml          # dataset paths, batch size, spatial pool type
│   ├── model.yaml         # Q-Former, predictor, text encoder, LM config
│   ├── stage1.yaml        # loss weights, optimizer, schedule, logging
│   └── stage2.yaml        # LRs, LM config, generation settings
│
├── src/
│   ├── data/
│   │   ├── isign_dataset.py     # Dataset: loads .pt files, returns [N,1408]
│   │   ├── collate.py           # Pads batch to [B,N_max,1408], builds mask
│   │   ├── tokenizer.py         # QFormerTokenizer (BERT) + LMTokenizer (mT5)
│   │   ├── hard_negatives.py    # In-batch hard negative mining for VTM
│   │   └── spatial_pooling.py   # SpatialPooler: [N,P,D] → [N,D]
│   │
│   ├── models/
│   │   ├── qformer.py           # SignLanguageVideoQFormer (temporal MoE)
│   │   ├── predictor.py         # JEPAPredictor ψ
│   │   ├── text_encoder.py      # FrozenTextEncoder (mT5 embedding table)
│   │   ├── projection.py        # ProjectionLayer π (Stage 2 bridge)
│   │   ├── attention_masks.py   # VTM (bidirectional) + VTG (causal) masks
│   │   └── pipeline.py          # Stage1Pipeline + Stage2Pipeline
│   │
│   ├── losses/
│   │   ├── vtc.py               # InfoNCE contrastive loss
│   │   ├── vtm.py               # Binary matching loss
│   │   ├── vtg.py               # Causal LM cross-entropy
│   │   ├── jepa.py              # MSE / cosine JEPA loss
│   │   └── combined.py          # Weighted sum of Stage-1 losses
│   │
│   ├── training/
│   │   ├── stage1_trainer.py    # Training loop, eval, checkpointing
│   │   └── stage2_trainer.py    # Same + two LR groups + BLEU eval
│   │
│   ├── evaluation/
│   │   ├── beam_search.py       # beam_search_decode() using mT5.generate()
│   │   └── translation_eval.py  # compute_bleu() via sacrebleu
│   │
│   └── utils/
│       ├── config.py            # load_config(): merges YAMLs → SimpleNamespace
│       ├── logging.py           # Logger: console + optional wandb
│       └── seed.py              # set_seed()
│
├── scripts/
│   ├── precompute_spatial_pooling.py    # [N,P,D] → [N,D], run once
│   ├── precompute_text_embeddings.py    # cache text embeddings, run once
│   ├── train_stage1.py                  # Stage 1 entry point
│   ├── train_stage2.py                  # Stage 2 entry point
│   └── eval_translation.py              # Evaluation entry point
│
├── data/
│   ├── embeddings/        # pooled .pt files [N_clips, 1408]
│   ├── train.csv          # columns: embedding_id, transcript
│   ├── val.csv
│   └── test.csv
│
├── checkpoints/
│   ├── stage1/            # best.pt, last.pt, final.pt
│   └── stage2/            # best.pt, last.pt, final.pt
│
└── outputs/
    └── predictions/       # hypothesis and reference .txt files
```

---

## Setup

```bash
pip install torch torchvision transformers sentence-transformers
pip install sacrebleu pandas numpy pyyaml
pip install wandb          # optional, for experiment tracking
pip install peft           # only needed if lm_use_lora: true in model.yaml
```

---

## Data Format

**CSVs** — two required columns (names configurable in `configs/data.yaml`):

```
embedding_id,transcript
vid_001,a man is signing hello
vid_002,the boy plays football
```

**Embeddings** — one `.pt` file per video in `data/embeddings/`:
- After spatial pooling: `[N_clips, 1408]` float32
- Filename must match the `embedding_id` column in the CSV

---

## Commands

### 0. Verify a single module works

Every source file has a self-test. Run any of them directly:

```bash
cd sign-translation

python -m src.data.isign_dataset          # dataset loading
python -m src.data.collate                # batch padding + masking
python -m src.data.spatial_pooling        # SpatialPooler shapes
python -m src.models.qformer              # Q-Former forward pass
python -m src.models.predictor            # JEPA predictor
python -m src.models.text_encoder         # frozen text encoder
python -m src.models.projection           # projection layer
python -m src.models.attention_masks      # VTM + VTG mask shapes
python -m src.losses.vtc                  # VTC loss
python -m src.losses.vtm                  # VTM loss
python -m src.losses.vtg                  # VTG loss
python -m src.losses.jepa                 # JEPA loss
python -m src.losses.combined             # combined weighted loss
python -m src.evaluation.translation_eval # BLEU scoring
```

---

### 1. Precompute spatial pooling (mandatory if embeddings are 3D)

Run this once if your V-JEPA embeddings are raw patch tokens `[N_clips, N_patches, 1408]`.

```bash
# Dry-run first — check shapes without writing anything
python scripts/precompute_spatial_pooling.py \
    --input_dir data/embeddings_raw \
    --dry_run

# Pool and save to data/embeddings/
python scripts/precompute_spatial_pooling.py \
    --input_dir  data/embeddings_raw \
    --output_dir data/embeddings \
    --config_dir configs
```

Output: `data/embeddings/` — same filenames, shape `[N_clips, 1408]`.

---

### 2. Precompute text embeddings (optional speed-up)

Caches all frozen text encoder outputs to disk. Not yet wired into training — the pipeline still calls the text encoder live each step. Run this now so the cache is ready.

```bash
python scripts/precompute_text_embeddings.py \
    --batch_size 128 \
    --device cuda
```

Output: `data/text_embeddings.pt` — dict `{sample_id: tensor[768]}`.

---

### 3. Train Stage 1

```bash
# Recommended: initialise Q-Former from BLIP-2 pretrained weights
python scripts/train_stage1.py \
    --pretrained \
    --device cuda \
    --seed 42

# From scratch (random Q-Former init, not recommended)
python scripts/train_stage1.py --device cuda
```

Key config knobs in `configs/stage1.yaml`:

```yaml
loss_weights:
  vtc: 1.0
  vtm: 1.0
  vtg: 1.0
  jepa: 1.0    # set to 0.0 to ablate the JEPA objective

vtc:
  temperature: 0.07

optimizer:
  lr: 1.0e-4

epochs: 20
mixed_precision: "bf16"
save_dir: "checkpoints/stage1"
wandb_project: "sign-translation"
```

Checkpoints saved to `checkpoints/stage1/best.pt` and `last.pt`.

---

### 4. Train Stage 2

Reads `checkpoints/stage1/best.pt` automatically (path set in `stage2.yaml`).

```bash
python scripts/train_stage2.py \
    --device cuda \
    --seed 42

# Evaluate BLEU on 10 val batches during training
python scripts/train_stage2.py \
    --device cuda \
    --bleu_eval_batches 10

# Resume an interrupted Stage-2 run
python scripts/train_stage2.py \
    --device cuda \
    --resume checkpoints/stage2/last.pt
```

Key config knobs in `configs/stage2.yaml`:

```yaml
stage1_checkpoint: "checkpoints/stage1/best.pt"

qformer_lr: 1.0e-5      # lower — Q-Former already trained
projection_lr: 1.0e-4   # higher — projection is freshly initialised

jepa_aux_weight: 0.0    # JEPA aux disabled in Stage 2 (LM loss is stronger)

generation:
  beam_width: 4
  max_new_tokens: 64

epochs: 15
save_dir: "checkpoints/stage2"
```

Checkpoints saved to `checkpoints/stage2/best.pt` and `last.pt`.

---

### 5. Evaluate

```bash
# Evaluate on test split (default)
python scripts/eval_translation.py \
    --checkpoint checkpoints/stage2/best.pt \
    --device cuda

# Evaluate on val split
python scripts/eval_translation.py \
    --checkpoint checkpoints/stage2/best.pt \
    --split val \
    --device cuda

# Larger decode batch for speed
python scripts/eval_translation.py \
    --checkpoint checkpoints/stage2/best.pt \
    --batch_size 32 \
    --device cuda
```

Prints BLEU-1..4 and chrF. Saves predictions to:
```
outputs/predictions/best_test_hypotheses.txt
outputs/predictions/best_test_references.txt
outputs/predictions/best_test_ids.txt
```

---

## Full Training Run (all steps in order)

```bash
cd sign-translation

# 1. Pool raw embeddings
python scripts/precompute_spatial_pooling.py \
    --input_dir data/embeddings_raw \
    --output_dir data/embeddings

# 2. Cache text embeddings (optional)
python scripts/precompute_text_embeddings.py --device cuda

# 3. Stage 1
python scripts/train_stage1.py --pretrained --device cuda

# 4. Stage 2
python scripts/train_stage2.py --device cuda

# 5. Evaluate
python scripts/eval_translation.py \
    --checkpoint checkpoints/stage2/best.pt \
    --device cuda
```

---

## Config Files

All hyperparameters live in `configs/`. Never hard-coded in Python.

| File | Controls |
|------|---------|
| `data.yaml` | CSV paths, embedding dir, batch size, max sequence length, spatial pool type |
| `model.yaml` | Q-Former architecture, predictor settings, text encoder, projection dims, LM name and LoRA settings |
| `stage1.yaml` | Loss weights, VTC temperature, VTM hard negative settings, optimizer, LR schedule, logging |
| `stage2.yaml` | Stage-1 checkpoint path, per-module LRs, JEPA aux weight, generation settings, logging |

---

## Ablations

Control via `configs/stage1.yaml` loss weights:

```yaml
# BLIP-2 baseline (no JEPA)
loss_weights:
  vtc: 1.0
  vtm: 1.0
  vtg: 1.0
  jepa: 0.0

# JEPA only (no VTM/VTG)
loss_weights:
  vtc: 1.0
  vtm: 0.0
  vtg: 0.0
  jepa: 1.0

# Full model
loss_weights:
  vtc: 1.0
  vtm: 1.0
  vtg: 1.0
  jepa: 1.0
```

---

## Checkpoint Contents

**Stage 1** `checkpoints/stage1/best.pt`:
```
epoch, qformer, predictor, vtm_head, lm_head, vtc_loss_fn, optimizer (optional)
```

**Stage 2** `checkpoints/stage2/best.pt`:
```
epoch, qformer, projection, optimizer (optional)
```
mT5 base weights are not saved — they are always reloaded from HuggingFace (frozen, never change).

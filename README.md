# Sign-JEPA: Indian Sign Language → English Translation

Two-stage video-language model that translates Indian Sign Language (ISL) videos into English text using frozen V-JEPA2.1 embeddings, a custom Q-Former bridge, and a LoRA-tuned flan-t5-base language model.

---

## Background

A prior phase of this project showed that frozen V-JEPA2.1 embeddings are excellent for sign-language *retrieval* (99.03% Top-5% on iSign) but poor for *translation* — a from-scratch BERT+GPT decoder over those embeddings reached only BLEU-4 = 1.04.

The hypothesis here: **the bottleneck is cross-modal alignment, not the visual encoder.** This project fixes that by (a) building explicit video-text alignment via a Q-Former bridge, (b) keeping a JEPA-style latent-prediction objective during Stage 1, and (c) generating with a LoRA-tuned flan-t5-base language model in Stage 2.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                          DATA FLOW                                   │
│                                                                      │
│  .pt file on disk                                                    │
│  [N_clips, 1408]            ← V-JEPA2.1 clip embeddings             │
│         │                                                            │
│         │  collate_fn (pad to batch max + build mask)                │
│         ▼                                                            │
│  [B, N_max, 1408]  +  mask [B, N_max]                               │
│         │                                                            │
│         │  temporal_pos_embed added (in 1408-dim space)              │
│         │  vis_proj: Linear(1408 → 1408) or Identity()              │
│         ▼                                                            │
│  SignLanguageVideoQFormer  (32 learned query tokens)                 │
│    ├── 28 temporal queries  ┐  cross-attend into projected clips     │
│    └──  4 summary  queries  ┘  MoE FFN: separate experts per group  │
│         │                                                            │
│         ▼                                                            │
│  [B, 32, 768]              ← fixed size regardless of N_clips       │
│         │                                                            │
│    ┌────┴───────────────────────────────────────────────┐            │
│    │  STAGE 1                        STAGE 2             │            │
│    │                                                     │            │
│    │  VTC ──► InfoNCE loss           ProjectionLayer π   │            │
│    │  VTM ──► BCE loss               + LayerNorm         │            │
│    │     cat(video,text) → 2-class   [B, 32, 768]        │            │
│    │  VTG ──► CE loss                     │              │            │
│    │     word_embeds + visual_ctx    flan-t5-base encoder │            │
│    │  JEPA──► cosine loss            (LoRA q,v r=16)     │            │
│    │     ψ predicts text embedding        │              │            │
│    │                                 flan-t5-base decoder │            │
│    │                                  (LoRA q,v r=16)     │            │
│    │                                      │              │            │
│    │                                 English text         │            │
│    └─────────────────────────────────────────────────────┘            │
└──────────────────────────────────────────────────────────────────────┘
```

### Components

| Module | Trainable | Description |
|--------|-----------|-------------|
| `SignLanguageVideoQFormer` | ✅ Stage 1 + 2 | From-scratch Q-Former (6 layers, 8 heads, 1536 intermediate). Includes `vis_proj` (Identity when `vjepa_dim == encoder_hidden_size`, else learned linear) and temporal MoE FFN experts. 28 temporal + 4 summary queries cross-attend into clip sequence. |
| `JEPAPredictor` ψ | ✅ Stage 1 only | MLP mapping Q-Former queries (all 32, via `pool_source: "all"`) → text embedding space for the JEPA cosine loss. |
| `vtm_head` | ✅ Stage 1 only | Linear(2×768 → 2). Classifies concatenated `[video_embed; text_embed]` as matched/mismatched. |
| `word_embeddings` | ✅ Stage 1 only | Fresh `nn.Embedding(vocab, 768)` trained from scratch. Used by VTG to look up text token embeddings. |
| `lm_head` | ✅ Stage 1 only | Linear(768 → vocab). Predicts text tokens from visually-conditioned embeddings in VTG. |
| `ProjectionLayer` π | ✅ Stage 2 only | Token-wise `Linear(768, 768) + LayerNorm` bridge from Q-Former to flan-t5 input space. |
| `FrozenTextEncoder` | ❌ Frozen | Full flan-t5-base encoder stack + mean-pooled `last_hidden_state`. Produces contextual JEPA targets and VTC anchors. Bypassed during training when precomputed embeddings are available via `text_embed_cache`. |
| `flan-t5-base` | ✅ LoRA only | Instruction-tuned T5 (English-only). Base weights frozen; LoRA adapters (r=16) on q,v attention matrices are trainable. |
| V-JEPA2.1 | ❌ Not in codebase | Embeddings precomputed offline. Never trained. |

---

## Stage 1 — Alignment Training

Trains the Q-Former to align video representations with text using four joint losses:

| Loss | Weight | Description |
|------|--------|-------------|
| **VTC** | 0.5 | Symmetric InfoNCE between mean-pooled summary queries and frozen text embeddings. Temperature τ is learnable. |
| **VTM** | 0.5 | Binary classification: `cat([pool_visual(Q), text_embed])` → `Linear(2D, 2)`. Hard negatives mined from VTC similarity scores (after epoch 2). Does NOT use the Q-Former text branch (removed in HF API ≥4.44). |
| **VTG** | 1.0 | Visually-conditioned token prediction: `lm_head(word_embeds(tokens) + query_output.mean())` → CE loss. Fresh `word_embeddings` table trained from scratch. Gradient flows to Q-Former via `query_output.mean()`. |
| **JEPA** | 2.0 | Cosine regression: predictor ψ mean-pools all 32 query tokens and maps toward the frozen flan-t5 contextual embedding of the target transcript. |

Combined: `L = 0.5·VTC + 0.5·VTM + 1.0·VTG + 2.0·JEPA`

> **O1 ablation rationale:** JEPA weight doubled and VTC/VTM halved compared to the equal-weight baseline. This ensures temporal queries receive strong gradient from the JEPA predictive objective, rather than being dominated by the discriminative VTC/VTM losses on summary queries.

**Saves:** `checkpoints/stage1_o1/best.pt` — Q-Former weights, predictor, VTM head, word embeddings, LM head, VTC temperature.

---

## Stage 2 — Generation Training

Loads Stage-1 Q-Former weights. Adds a projection layer π (with LayerNorm) connecting Q-Former output to the LoRA-tuned flan-t5-base LM. Uses three LR groups: Q-Former (1e-5), projection (1e-5), LoRA adapters (1e-4).

```
Q-Former [B,32,768] → Projection π [B,32,768] → flan-t5-base encoder → flan-t5-base decoder → English
                                                   (LoRA q,v r=16)       (LoRA q,v r=16)
```

**Why flan-t5-base over mt5-base:** mt5-base's span-corruption pretraining hard-wired an unconditional prior (`<pad>` → `<extra_id_0>`), which could not be overcome with 24K samples + LoRA. Generation always collapsed to `<extra_id_0>` followed by multilingual noise. flan-t5-base's instruction-tuning on 1800+ NLP tasks gives it a strong English generation prior, and being English-only eliminates multilingual vocabulary noise.

**Saves:** `checkpoints/stage2_o1/best.pt` — Q-Former (continued), projection. LoRA adapters are saved within the pipeline. flan-t5 base weights are never saved (always reloaded from HuggingFace since they're frozen).

---

## Repository Structure

```
sign-translation/
├── configs/
│   ├── data.yaml          # dataset paths, batch size, embedding dim, text embed cache
│   ├── model.yaml         # Q-Former architecture, vis_proj, predictor, text encoder,
│   │                      # projection dims, LM name, LoRA settings
│   ├── stage1.yaml        # loss weights (O1 ablation), optimizer, schedule, logging
│   └── stage2.yaml        # 3 LR groups, LM config, generation settings
│
├── src/
│   ├── data/
│   │   ├── isign_dataset.py     # Dataset: loads .pt files, returns [N, D]
│   │   ├── collate.py           # Pads batch to [B, N_max, D], builds mask
│   │   ├── tokenizer.py         # LMTokenizer (flan-t5 tokenizer wrapper)
│   │   ├── hard_negatives.py    # In-batch hard negative mining for VTM
│   │   └── spatial_pooling.py   # SpatialPooler: [N, P, D] → [N, D] (offline)
│   │
│   ├── models/
│   │   ├── qformer.py           # SignLanguageVideoQFormer (from-scratch config,
│   │   │                        # vis_proj, temporal MoE, BERT/BLIP-2 init options)
│   │   ├── predictor.py         # JEPAPredictor ψ (MLP + attention/mean pooling)
│   │   ├── text_encoder.py      # FrozenTextEncoder (full flan-t5-base contextual encoder)
│   │   ├── projection.py        # ProjectionLayer π (Linear + LayerNorm, Stage 2)
│   │   ├── attention_masks.py   # Causal/bidirectional mask builders for VTG/VTM
│   │   └── pipeline.py          # Stage1Pipeline + Stage2Pipeline
│   │
│   ├── losses/
│   │   ├── vtc.py               # InfoNCE contrastive loss (learnable τ)
│   │   ├── vtm.py               # Binary matching loss (BCE)
│   │   ├── vtg.py               # Cross-entropy LM loss
│   │   ├── jepa.py              # Cosine / MSE JEPA loss
│   │   └── combined.py          # Weighted sum of Stage-1 losses
│   │
│   ├── training/
│   │   ├── stage1_trainer.py    # Training loop, eval, checkpointing
│   │   └── stage2_trainer.py    # 3 LR groups, BLEU eval, dual best-checkpoint
│   │                            # (best_loss.pt + best.pt by BLEU)
│   │
│   ├── evaluation/
│   │   ├── beam_search.py       # beam_search_decode() with bad_words_ids for extra_id
│   │   └── translation_eval.py  # compute_bleu() via sacrebleu
│   │
│   └── utils/
│       ├── config.py            # load_config(): merges YAMLs → SimpleNamespace
│       ├── logging.py           # Logger: console + optional wandb
│       └── seed.py              # set_seed()
│
├── scripts/
│   ├── precompute_spatial_pooling.py    # [N, P, D] → [N, D], run once
│   ├── precompute_text_embeddings.py    # cache flan-t5 contextual embeddings, run once
│   ├── train_stage1.py                  # Stage 1 entry point
│   ├── train_stage2.py                  # Stage 2 entry point
│   └── eval_translation.py             # Evaluation entry point
│
├── data/
│   ├── embeddings/        # pooled .pt files [N_clips, 1408]
│   ├── text_embeddings.pt # precomputed flan-t5 text embeddings {uid: [768]}
│   ├── train.csv          # columns: uid, text
│   ├── val.csv
│   └── test.csv
│
├── checkpoints/
│   ├── stage1_o1/         # best.pt, last.pt, final.pt
│   └── stage2_o1/         # best.pt, best_loss.pt, last.pt, final.pt
│
├── outputs/
│   └── predictions/       # hypothesis and reference .txt files
│
└── EXPERIMENT_LOG.md      # Running record of architecture decisions & experiment results
```

---

## Setup

```bash
pip install torch torchvision transformers
pip install sacrebleu pandas numpy pyyaml
pip install wandb          # optional, for experiment tracking
pip install peft           # required for LoRA in Stage 2
```

---

## Data Format

**CSVs** — two required columns (names configurable in `configs/data.yaml`):

```
uid,text
vid_001,a man is signing hello
vid_002,the boy plays football
```

**Embeddings** — one `.pt` file per video in `data/embeddings/`:
- Shape: `[N_clips, 1024]` float32 (after spatial pooling if applicable)
- Filename must match the `uid` column in the CSV

**Precomputed text embeddings** (recommended) — run `scripts/precompute_text_embeddings.py` once to build `data/text_embeddings.pt`. This caches flan-t5-base contextual embeddings so the full encoder is never run during training.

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
python -m src.models.attention_masks      # causal/bidirectional masks
python -m src.losses.vtc                  # VTC loss
python -m src.losses.vtm                  # VTM loss
python -m src.losses.vtg                  # VTG loss
python -m src.losses.jepa                 # JEPA loss
python -m src.losses.combined             # combined weighted loss
python -m src.evaluation.translation_eval # BLEU scoring
```

---

### 1. Precompute spatial pooling (if embeddings are 3D)

Run this once if your V-JEPA embeddings are raw patch tokens `[N_clips, N_patches, D]`.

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

Output: `data/embeddings/` — same filenames, shape `[N_clips, D]`.

---

### 2. Precompute text embeddings

Caches all frozen flan-t5-base contextual encoder outputs to disk. Set `text_embed_cache` in `data.yaml` to point to the output file. The training pipeline will load from cache and skip the live encoder.

```bash
python scripts/precompute_text_embeddings.py \
    --batch_size 128 \
    --device cuda
```

Output: `data/text_embeddings.pt` — dict `{sample_id: tensor[768]}`.

> **Important:** Ensure the cache is built with the correct encoder (flan-t5-base). A stale cache from mt5-base also produces 768-dim vectors and will fail silently.

---

### 3. Train Stage 1

```bash
# Default: from-scratch Q-Former init (recommended for this dataset)
python scripts/train_stage1.py --device cuda --seed 42

# With BERT self-attention init (~440 MB download, good for small datasets)
python scripts/train_stage1.py --bert_init --device cuda --seed 42

# With full BLIP-2 pretrained init (~5 GB download)
python scripts/train_stage1.py --pretrained --device cuda --seed 42
```

Key config knobs in `configs/stage1.yaml`:

```yaml
loss_weights:
  vtc: 0.5       # halved (O1 ablation)
  vtm: 0.5       # halved (O1 ablation)
  vtg: 1.0
  jepa: 2.0      # doubled — ensures temporal queries get JEPA gradient

vtc:
  temperature: 0.07

jepa:
  loss_type: "cosine"     # scale-invariant; matches contextual target space

optimizer:
  lr: 1.0e-4

schedule:
  warmup_steps: 300
  total_steps: 9000       # 12 epochs × ~750 steps

epochs: 12
mixed_precision: "bf16"
save_dir: "checkpoints/stage1_o1"
wandb_project: "sign-translation"
```

Checkpoints saved to `checkpoints/stage1_o1/best.pt` and `last.pt`.

---

### 4. Train Stage 2

Reads `checkpoints/stage1_o1/best.pt` automatically (path set in `stage2.yaml`).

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
    --resume checkpoints/stage2_o1/last.pt
```

Key config knobs in `configs/stage2.yaml`:

```yaml
stage1_checkpoint: "checkpoints/stage1_o1/best.pt"

qformer_lr: 1.0e-5      # lower — Q-Former already trained
projection_lr: 1.0e-5   # linear + LayerNorm bridge
lora_lr: 1.0e-4         # LoRA adapters start at zero, need fast warmup

jepa_aux_weight: 0.0    # JEPA aux disabled in Stage 2 (LM loss is stronger)

generation:
  beam_width: 1            # greedy — beam length_penalty broken with inputs_embeds (B14)
  length_penalty: 0.6
  max_new_tokens: 64

epochs: 15
grad_accum_steps: 2
save_dir: "checkpoints/stage2_o1"
```

Checkpoints saved to `checkpoints/stage2_o1/best.pt` (by BLEU-4) and `best_loss.pt` (by val LM loss).

---

### 5. Evaluate

```bash
# Evaluate on test split (default)
python scripts/eval_translation.py \
    --checkpoint checkpoints/stage2_o1/best.pt \
    --device cuda

# Evaluate on val split
python scripts/eval_translation.py \
    --checkpoint checkpoints/stage2_o1/best.pt \
    --split val \
    --device cuda

# Larger decode batch for speed
python scripts/eval_translation.py \
    --checkpoint checkpoints/stage2_o1/best.pt \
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

# 1. Pool raw embeddings (skip if already [N_clips, D])
python scripts/precompute_spatial_pooling.py \
    --input_dir data/embeddings_raw \
    --output_dir data/embeddings

# 2. Cache text embeddings (strongly recommended)
python scripts/precompute_text_embeddings.py --device cuda

# 3. Stage 1
python scripts/train_stage1.py --device cuda

# 4. Stage 2
python scripts/train_stage2.py --device cuda --bleu_eval_batches 5

# 5. Evaluate
python scripts/eval_translation.py \
    --checkpoint checkpoints/stage2_o1/best.pt \
    --device cuda
```

---

## Config Files

All hyperparameters live in `configs/`. Never hard-coded in Python.

| File | Controls |
|------|---------| 
| `data.yaml` | CSV paths, embedding dir, `embedding_dim` (1408), batch size, max sequence length, spatial pool type, `text_embed_cache` path |
| `model.yaml` | Q-Former architecture (`vjepa_dim: 1408`, 6 layers, 8 heads, `encoder_hidden_size: 1408`, cross-attn freq), predictor (`pool_source: "all"`, cosine loss), text encoder, projection dims, flan-t5-base + LoRA settings |
| `stage1.yaml` | Loss weights (O1: vtc=0.5, vtm=0.5, vtg=1.0, jepa=2.0), VTC temperature, VTM hard negative settings, optimizer, LR schedule (300 warmup / 9K total), logging |
| `stage2.yaml` | Stage-1 checkpoint path, 3 LR groups (qformer/projection/lora), JEPA aux weight, generation settings (greedy), logging |

---

## Q-Former Architecture Details

The Q-Former is built **from scratch** using `Blip2QFormerConfig` with custom parameters — no HuggingFace model download required at init time. Key design choices:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `hidden_size` | 768 | Q-Former internal dim (matches flan-t5) |
| `num_hidden_layers` | 6 | Reduced from BLIP-2's 12 for ~30K dataset |
| `num_attention_heads` | 8 | |
| `intermediate_size` | 1536 | FFN hidden dim |
| `encoder_hidden_size` | 1408 | Cross-attention KV dim; `vis_proj` maps `vjepa_dim` → this |
| `cross_attention_frequency` | 2 | Cross-attn every other layer |
| `vjepa_dim` | 1408 | V-JEPA2.1 ViT-Giant native dim; `vis_proj` is `Identity()` when equal to `encoder_hidden_size` |
| Total queries | 32 | 28 temporal + 4 summary, with MoE routing |

**Initialisation options:**
- Default: random (from-scratch)
- `--bert_init`: `bert-base-uncased` self-attention + FFN weights (~440 MB)
- `--pretrained`: full BLIP-2 weights with MoE distribution (~5 GB)

---

## Key Design Decisions

### Text Encoder — Full Contextual Encoder (A11)

`FrozenTextEncoder` uses the full flan-t5-base encoder stack with mean-pooled `last_hidden_state`, not just the embedding table. This means JEPA targets are context-sensitive (encode word order and sentence semantics), and the target space matches the Stage-2 generation model exactly.

### Predictor — All Queries (D2)

The JEPA predictor pools **all 32 query tokens** (`pool_source: "all"`), not just the 4 summary queries. This ensures JEPA gradient reaches the 28 temporal queries — the only training signal that shapes them for temporal reasoning.

### JEPA Loss — Cosine (D2)

With full contextual encoder targets (large and variable magnitude), cosine loss is scale-invariant and consistent with how VTC treats the same normalized text embeddings. MSE was noisy and scale-dominated.

### Loss Reweighting — O1 Ablation

The baseline run showed VTC+VTM discriminative pressure crowding out JEPA's predictive signal, causing JEPA loss to *worsen* during training. The current O1 config doubles JEPA weight and halves VTC/VTM to prioritize temporal-query alignment.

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

# O1 ablation (current config)
loss_weights:
  vtc: 0.5
  vtm: 0.5
  vtg: 1.0
  jepa: 2.0
```

---

## Experiment Results

### Stage 1 — Baseline (equal weights, 20 epochs, 1024-dim)

| Loss | Final | Random baseline | Notes |
|------|-------|----------------|-------|
| VTC | 0.995 | ln(32) ≈ 3.47 | Strong; summary queries well-aligned |
| VTM | 0.559 | ln(2) ≈ 0.693 | Converged correctly |
| VTG | 4.654 | ln(30522) ≈ 10.33 | Decent vocabulary statistics |
| JEPA | 11.17 | — | Degraded from 7.79 at step 400 — VTC dominated |

Best checkpoint at epoch 11/20. JEPA degradation was the primary bottleneck for Stage 2 quality.

### Stage 2 — Baseline (mT5-base → failed, flan-t5-base → working)

| Run | LM | BLEU-1 | BLEU-4 | chrF | Notes |
|-----|-----|--------|--------|------|-------|
| mT5-base | mt5-base | — | 0.28 | 11.95 | BLEU peaked at step 2000; outputs were `<extra_id_0>` + multilingual noise |
| flan-t5-base | flan-t5-base | 3.13 | 0.04 | 9.12 | With no_repeat_ngram=3 + rep_penalty=1.3. Real English output. |

### O1 Ablation — Structural fixes + loss reweighting

Three structural fixes bundled with O1 loss reweighting (`vtc: 0.5, vtm: 0.5, vtg: 1.0, jepa: 2.0`):
1. **Predictor pools all 32 queries** (`pool_source: "all"`) — JEPA gradient now reaches temporal queries
2. **Cosine JEPA loss** — scale-invariant; matches contextual target space
3. **Full flan-t5-base contextual JEPA targets** — context-sensitive, matches Stage-2 LM

| Run | JEPA (Stage 1) | BLEU-1 | BLEU-4 | chrF | Notes |
|-----|----------------|--------|--------|------|-------|
| O1a (mt5 targets, beam=4) | 0.227 | 3.28 | 0.03 | **12.99** | First meaningful JEPA convergence; Cyrillic artifacts from target mismatch |
| O1b (flan-t5 targets, greedy) | 0.361 | 3.31 | **0.06** | 9.52 | Best BLEU-4; no Cyrillic; some `.` collapses |
| O1c (1408-dim, in progress) | — | — | — | — | Native ViT-Giant dim; eliminates 1024→1408 upsampling bottleneck |

Current focus: **O1c** — full pipeline with 1408-dim V-JEPA2.1 ViT-Giant embeddings. All structural fixes in place. See `EXPERIMENT_LOG.md` for detailed training dynamics.

---

## Checkpoint Contents

**Stage 1** `checkpoints/stage1_o1/best.pt`:
```
epoch, qformer, predictor, vtm_head, word_embeddings, lm_head, vtc_loss_fn, optimizer (optional)
```

**Stage 2** `checkpoints/stage2_o1/best.pt`:
```
epoch, qformer, projection, predictor (if JEPA aux > 0), optimizer (optional)
```
flan-t5-base weights and LoRA adapters are managed by the pipeline. Base weights are always reloaded from HuggingFace (frozen, never change).

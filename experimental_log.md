# Sign-JEPA Experimental Log

> **Dataset boundary:** Runs 1+ use **How2Sign (ASL)**. All prior runs (before this log) used the **ISL (iSign 1.0)** dataset. Results across these two groups are **not comparable** — different language, vocabulary size, signer diversity, and sentence length distribution.

---

## Run 1 — Stage 1 Baseline (O1 Ablation, 1408-dim embeddings)

**Date:** 2026-06-08
**W&B run:** `stage1_o1_jepa2_1408`
**W&B project:** `sign-translation`

### Setup

| Parameter | Value |
|-----------|-------|
| Dataset | How2Sign (ASL) — 24,372 train / 3,046 val / 3,048 test |
| Video embeddings | V-JEPA2.1 ViT-Giant, spatially pooled → 1408-dim `.pt` files |
| Text encoder | `google/flan-t5-base` (frozen), 768-dim contextual targets |
| Q-Former | 6 layers, 8 heads, 1536 intermediate, 32 queries (28 temporal + 4 summary) |
| Predictor pool | `all` queries, mean pooling |
| JEPA loss | cosine (scale-invariant vs flan-t5 targets) |
| Mixed precision | bf16 |
| Optimizer | AdamW lr=1e-4, wd=0.05, betas=(0.9, 0.98) |
| Schedule | cosine_with_warmup, 300 warmup steps, 9000 total steps |
| Epochs | 12 |
| Batch size | 32 |
| Loss weights | VTC×0.5, VTM×0.5, VTG×1.0, JEPA×2.0 |

### Final W&B Summary

| Loss | Raw | Weighted |
|------|-----|----------|
| VTC | 1.4144 | 0.7072 |
| VTM | 0.5603 | 0.2802 |
| VTG | 3.9512 | 3.9512 |
| JEPA | 0.2777 | 0.5555 |
| **Total** | — | **5.4940** |

### Notes

- JEPA loss is well-converged (0.28 cosine loss ≈ decent alignment).
- VTG (generative) dominates total loss at 3.95 — largest room for improvement.
- VTM near 0.56 (random = 0.69) — some cross-modal matching signal learned.
- VTC at 1.41 — still high; contrastive alignment has room to improve.
- Next: run Stage 2 or ablate VTG weight reduction / longer training.

---

## Run 2 — Stage 2 (flan-t5-base + LoRA, loaded from Run 1 Stage 1)

**Date:** 2026-06-08
**W&B run:** `stage2_o1_flant5_1408`
**W&B project:** `sign-translation`
**Stage 1 checkpoint:** `checkpoints/stage1_o1/best.pt` (BERT-init Q-Former)

### Setup

| Parameter | Value |
|-----------|-------|
| LM | `google/flan-t5-base` + LoRA (rank 16, q/v matrices) |
| Q-Former | trainable, lr=1e-5 |
| LoRA lr | 1e-4 |
| Epochs | 15 |
| Batch size | 32, grad_accum=2 (effective=64) |
| Schedule | cosine_with_warmup, 200 warmup steps, 6000 total |
| Generation | greedy (beam=1), max_new_tokens=64 |
| JEPA aux | disabled (weight=0.0) |

### Epoch-by-Epoch Results

| Epoch | loss_lm | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ChrF |
|-------|---------|--------|--------|--------|--------|------|
| 2 | 3.1745 | 18.70 | 6.67 | 2.85 | 1.35 | 17.53 |
| 15 (final) | 3.1857 | 19.94 | 7.00 | 2.95 | 1.40 | 18.98 |

### Notes

- Model largely plateaued after epoch 2 — BLEU-4 gained only 0.05 over 13 more epochs, suggesting the Stage 1 Q-Former alignment is the bottleneck, not Stage 2 training duration.
- BLEU-1 at 19.94 shows reasonable unigram recall; steep BLEU-1→4 drop indicates word order and phrase-level generation are still weak.
- val loss_lm slightly increased (3.1745 → 3.1857) while BLEU improved — likely an artefact of greedy decoding vs cross-entropy training objective.
- Next: rerun Stage 1 with random Q-Former init (no --bert_init) to see if better alignment improves Stage 2 ceiling.

---

## Run 3 — Stage 1 Random Init (no --bert_init)

**Date:** 2026-06-09

### Stage 1 Result

Stage 1 losses converged to nearly identical values as Run 1 (BERT init) — alignment losses look the same on the surface.

### Stage 2 Result (epoch 2)

| Metric | BERT init (Run 2) | Random init (Run 4) | Δ |
|--------|-------------------|----------------------|---|
| loss_lm | 3.1745 | 3.3038 | +0.13 |
| BLEU-1 | 18.70 | 12.89 | -5.81 |
| BLEU-4 | 1.35 | 0.14 | -1.21 |
| ChrF | 17.53 | 10.48 | -7.05 |

### Notes

- Despite near-identical Stage 1 alignment losses, Stage 2 BLEU-4 is ~10× worse without BERT init.
- Conclusion: BERT init matters significantly for generation quality even though Stage 1 metrics don't reveal it — BERT's self-attention priors produce more language-compatible query representations that Stage 2 can decode more effectively.
- **BERT init is the correct default going forward.** Stage 1 loss is not a reliable proxy for Stage 2 generation quality.

---

## Run 4 — Stage 1 (O2: flan-t5-large encoder + VTG vocab fix + rebalanced weights)

**Date:** 2026-06-09
**Changes from Run 1:**

| Component | Before | After |
|-----------|--------|-------|
| Text encoder (JEPA targets) | flan-t5-base (768-dim) | flan-t5-large (1024-dim) |
| VTG vocabulary | BERT (30,522 tokens) | flan-t5-large (32,128 tokens) |
| Stage 2 LM | flan-t5-base | flan-t5-large |
| Projection output | 768 | 1024 |
| Loss weights | VTC=0.5, VTM=0.5, VTG=1.0, JEPA=2.0 | VTC=0.5, VTM=0.3, VTG=0.3, JEPA=4.0 |
| VTM random negatives | 1 | 0 (hard only after epoch 2) |
| Predictor pooling | mean | attention (learnable query over 32 tokens) |

**Rationale:** VTG was pulling Q-Former temporal queries toward BERT vocab space while Stage 2 uses flan-t5. Both JEPA and VTG now target flan-t5-large's representation space. Larger model gives richer 1024-dim targets. JEPA weight increased to overcome VTG's structural gradient advantage on temporal queries.

---

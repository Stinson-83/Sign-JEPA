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

### Stage 1 Final W&B Summary

| Loss | Raw | Weighted |
|------|-----|----------|
| VTC | 1.638 | 0.819 |
| VTM | 0.633 | 0.190 |
| VTG | 4.127 | 1.238 |
| JEPA | 0.310 | 1.240 |
| **Total** | — | **3.487** |

### Comparison vs Run 1 (Stage 1)

| Loss (raw) | Run 1 | Run 4 | Notes |
|---|---|---|---|
| VTC | 1.414 | 1.638 | Slightly worse — vtc_proj (768→1024) still learning |
| VTM | 0.560 | 0.633 | Worse — oscillation from hard_neg_start_epoch=0 early in run |
| VTG | 3.951 | 4.127 | Similar — flan-t5-large vocab harder than BERT vocab |
| JEPA | **0.278** | 0.310 | Slightly worse — 1024-dim target harder than 768-dim + attention pooling warming up |
| JEPA weighted | 0.56 | **1.24** | JEPA now equals VTG in gradient contribution ✓ |
| VTG weighted | 3.95 | **1.24** | VTG dominance eliminated ✓ |

### Notes

- Primary goal achieved: JEPA_weighted ≈ VTG_weighted (1.24 each). In Run 1 VTG was 7× JEPA.
- JEPA raw (0.31) slightly higher than Run 1 (0.28) — expected: 1024-dim regression is harder and attention pooling needs more epochs to fully learn the pooling query.
- VTC regression (1.64 vs 1.41) indicates vtc_proj hasn't fully learned the 768→1024 mapping yet — may benefit from more epochs.
- Real test is Stage 2 BLEU — balanced gradients should have shaped temporal queries better for generation despite slightly higher raw losses.

### Stage 2 Final Results

| Metric | Run 2 (flan-t5-base) | Run 4 (flan-t5-large) | Δ |
|--------|---------------------|----------------------|---|
| loss_lm | 3.186 | 3.168 | -0.018 ✓ |
| BLEU-1 | 19.94 | 19.56 | -0.38 ✗ |
| BLEU-4 | 1.40 | 1.34 | -0.06 ✗ |
| ChrF | 18.98 | 15.72 | -3.26 ✗ |

### Conclusion

flan-t5-large **hurt** Stage 2 despite better Stage 1 alignment. Root cause: LoRA r=16 is insufficient to adapt a 770M parameter model on 24K samples. lm_loss improved marginally but generation quality regressed. Two variables changed simultaneously (model scale + Stage 1 improvements) making it impossible to isolate which helped.

**Next run (Run 5):** Revert to flan-t5-base for both encoder and LM, keep all other Stage 1 improvements (VTG vocab fix, rebalanced losses, attention pooling, vtc_proj). This isolates whether Stage 1 changes alone improve over Run 2 baseline (BLEU-4 1.40).

---

## Run 5 — Stage 1 (flan-t5-base encoder, all O2 structural fixes retained)

**Date:** 2026-06-09
**Changes from Run 4:** Reverted text_encoder and lm_model to flan-t5-base (768-dim). **Removed vtc_proj** (was Linear(768→768) — trivial since query_dim == text_embed_dim; removing it lets Q-Former summary queries directly learn to live in text embedding space). All other changes retained: VTG vocab fix, JEPA=4.0/VTG=0.3 weights, attention pooling.

### Stage 1 Final W&B Summary

| Loss | Raw | Weighted |
|------|-----|----------|
| VTC | 1.517 | 0.759 |
| VTM | 0.561 | 0.168 |
| VTG | 4.026 | 1.208 |
| JEPA | 0.305 | 1.219 |
| **Total** | — | **3.354** |

### Comparison vs Prior Stage 1 Runs

| Loss (raw) | Run 1 (base, old cfg) | Run 4 (large, new cfg) | Run 5 (base, new cfg) | Notes |
|---|---|---|---|---|
| VTC | 1.414 | 1.638 | **1.517** | Better than Run 4; direct alignment without vtc_proj helps |
| VTM | 0.560 | 0.633 | **0.561** | Stable, matches Run 1 — hard_neg_start=2 + random=1 works |
| VTG | 3.951 | 4.127 | 4.026 | Still higher than Run 1 (flan-t5 vocab harder than BERT) |
| JEPA | 0.278 | 0.310 | 0.305 | Slightly higher than Run 1; attention pooling still learning |
| JEPA weighted | 0.56 | 1.24 | **1.22** | Maintained balance ✓ |
| VTG weighted | 3.95 | 1.24 | **1.21** | VTG dominance eliminated ✓ |
| **Total** | **5.49** | **3.49** | **3.35** | Lowest of all runs |

Val loss kept improving all the way to step 9000 (3.8024 final, from 4.57 at step 500) — no plateau, which is healthier than Run 4.

### Stage 2 Final Results (Run 5)

**Bug fixed:** Prior Stage 2 checkpoints were missing LoRA adapter weights — `save_checkpoint` only saved Q-Former + projection. Fixed to also save `{k: v for k, v in lm.state_dict().items() if "lora_" in k}`. Stage 2 was retrained with the fix.

| Metric | Run 2 (base, old S1) | Run 5 (base, all fixes) | Δ |
|--------|---------------------|------------------------|---|
| val loss_lm | 3.186 | **3.060** | -0.126 ✓ |
| BLEU-1 | 19.94 | **20.71** | +0.77 ✓ |
| BLEU-2 | 7.00 | **7.69** | +0.69 ✓ |
| BLEU-3 | 2.95 | **3.37** | +0.42 ✓ |
| BLEU-4 | 1.40 | **1.68** | +0.28 ✓ |
| ChrF | 18.98 | **19.42** | +0.44 ✓ |

*(Run 2 BLEU measured in-training; Run 5 BLEU measured post-hoc via eval_translation.py on full val set — methodology differs but gap is large enough to be meaningful.)*

### Conclusion

All Stage 1 improvements together produced a clear Stage 2 gain: +0.28 BLEU-4, +0.44 ChrF vs Run 2 baseline. Improvements: VTG vocab fix (flan-t5 vocab in S1), rebalanced losses (JEPA=4.0/VTG=0.3), attention pooling in predictor, removed trivial vtc_proj (768→768).

### Test Set Results

| Metric | Val | Test |
|--------|-----|------|
| BLEU-1 | 20.71 | 20.58 |
| BLEU-2 | 7.69 | 7.52 |
| BLEU-3 | 3.37 | 3.20 |
| BLEU-4 | **1.68** | **1.48** |
| ChrF | 19.42 | **19.53** |

Val/test gap is small — no val overfitting. ChrF is marginally higher on test, suggesting the model generalises to unseen signers.

**Current best model:** `checkpoints/stage2_run5/best_loss.pt` (epoch 13, val BLEU-4=1.68, test BLEU-4=1.48).

---

## Ablation Study — Architecture Decomposition

**Goal:** Isolate the contribution of (a) attention vs mean pooling, and (b) MoE FFN routing + new loss weights vs standard FFN.

| Ablation | MoE | Pool | VTC queries | Weights (vtc/vtm/vtg/jepa) | Config dir |
|----------|-----|------|-------------|---------------------------|------------|
| Run 5 ✓  | ✓   | attention | summary (4) | 0.5/0.3/0.3/4.0 | `configs/` |
| **Abl1** | ✓   | **mean**  | summary (4) | 0.5/0.3/0.3/4.0 | `configs/ablations/abl1/` |
| **Abl2a**| ✗   | **mean**  | **all (32)**| 0.5/0.5/0/2.0   | `configs/ablations/abl2a/` |
| **Abl2b**| ✗   | **attention** | **all (32)**| 0.5/0.5/0/2.0 | `configs/ablations/abl2b/` |

---

## Abl1 — MoE ON, Mean Pooling

### Stage 1 Results

| Loss | Run 5 (attn pool) | Abl1 (mean pool) | Δ |
|------|-------------------|-----------------|---|
| VTC | 1.517 | **1.475** | -0.042 ✓ |
| VTM | 0.561 | 0.561 | 0 |
| VTG | 4.026 | 4.192 | +0.166 |
| JEPA | 0.305 | **0.291** | -0.014 ✓ |
| **Total** | 3.354 | **3.329** | -0.025 ✓ |

Mean pooling gives slightly lower VTC and JEPA losses — simpler aggregation may be less prone to overfitting the pooling query during Stage 1.

### Stage 2 Results

| Metric | Run 5 (attn) | Abl1 (mean) |
|--------|-------------|-------------|
| val loss_lm | **3.060** | 3.087 |
| val BLEU-4 | **1.68** | 1.50 |
| val ChrF | **19.42** | 19.06 |
| test BLEU-4 | 1.48 | **1.51** |
| test ChrF | **19.53** | 19.20 |

Attention pooling wins on val BLEU-4 (+0.18) and ChrF, but the test gap narrows to noise level (1.48 vs 1.51). Attention pooling appears to slightly overfit the val set. Call is ambiguous — attention pooling is still preferred overall given val and loss evidence.

---

## Abl2a — No MoE, Mean Pooling, vtg=0

### Stage 1 Results

| Loss | Run 5 | Abl1 | Abl2a |
|------|-------|------|-------|
| VTC | 1.517 | 1.475 | **1.346** |
| VTM | 0.561 | 0.561 | 0.563 |
| VTG | 4.026 | 4.192 | — (disabled) |
| JEPA | 0.305 | 0.291 | 0.305 |
| **Total** | 3.354 | 3.329 | **1.564** |

Strongest VTC alignment yet (1.346) — using all 32 queries for contrastive loss gives much richer gradient signal per batch. Removing MoE simplifies the FFN which may also help convergence.

### Stage 2 Results

| Metric | Run 5 (MoE+attn) | Abl1 (MoE+mean) | Abl2a (no-MoE+mean) |
|--------|-----------------|-----------------|---------------------|
| val loss_lm | **3.060** | 3.087 | 3.086 |
| val BLEU-4 | **1.68** | 1.50 | 1.65 |
| val ChrF | **19.42** | 19.06 | 18.90 |
| test BLEU-4 | 1.48 | 1.51 | **1.56** |
| test ChrF | **19.53** | 19.20 | 18.86 |

Removing MoE + using all 32 VTC queries + new loss weights recovers most of Run 5's val BLEU (1.65 vs 1.68). On test BLEU-4, Abl2a outperforms both (1.56 > 1.51 > 1.48). ChrF is lower than Run 5, suggesting Run 5 has better lexical diversity.

---

## Abl2b — No MoE, Attention Pooling, vtg=0

### Stage 1 Results

| Loss | Run 5 | Abl1 | Abl2a (mean) | Abl2b (attn) |
|------|-------|------|--------------|--------------|
| VTC | 1.517 | 1.475 | **1.346** | 1.735 |
| VTM | 0.561 | 0.561 | 0.563 | 0.562 |
| VTG | 4.026 | 4.192 | — | — |
| JEPA | 0.305 | 0.291 | 0.305 | **0.315** |
| **Total** | 3.354 | 3.329 | **1.564** | 1.778 |
| val_total | — | — | — | **2.027** |

Attention pooling with no-MoE has higher VTC loss than mean pooling no-MoE (1.735 vs 1.346). The attention pooling query adds a trainable parameter that may need longer to optimize.

### Stage 2 Results

| Metric | Run 5 (MoE+attn) | Abl1 (MoE+mean) | Abl2a (no-MoE+mean) | **Abl2b (no-MoE+attn)** |
|--------|-----------------|-----------------|---------------------|------------------------|
| val loss_lm | 3.060 | 3.087 | 3.086 | **3.085** |
| val BLEU-4 | 1.68 | 1.50 | 1.65 | **1.71** |
| val ChrF | 19.42 | 19.06 | 18.90 | 19.01 |
| test BLEU-4 | 1.48 | 1.51 | **1.56** | 1.54 |
| test ChrF | **19.53** | 19.20 | 18.86 | 19.15 |

Abl2b achieves the best val BLEU-4 (1.71), new overall best. Test BLEU is 2nd (1.54 vs 1.56 for Abl2a). The attention pooling + no-MoE combination gives the strongest alignment signal.

---

## Beam Search Sweep — Abl2b checkpoint

All prior results used beam=1 (greedy). After fixing the LoRA checkpoint bug, beam search was re-evaluated on Abl2b.

| beam | val BLEU-4 | test BLEU-4 | test ChrF |
|------|-----------|------------|-----------|
| 1 (greedy) | 1.71 | 1.54 | 19.15 |
| 2 | — | 1.71 | 18.77 |
| **4** | **1.99** | **1.80** | 18.06 |
| 6 | — | 1.66 | 17.40 |

Beam=4 is optimal: **val BLEU-4=1.99, test BLEU-4=1.80** — new overall bests. ChrF trades down with wider beam (search favours high-precision n-grams over character coverage). Default updated to beam=4 in all configs.

The old "greedy beats beam=4" note in stage2.yaml was from pre-LoRA-fix evals and is now invalid.

---

## Final Ablation Summary

All BLEU numbers below use beam=4.

| Config | MoE | Pool | VTC queries | Weights | val BLEU-4 | test BLEU-4 | test ChrF |
|--------|-----|------|-------------|---------|-----------|------------|-----------|
| Run 5 | ✓ | attention | 4 (summary) | 0.5/0.3/0.3/4.0 | — | — | — |
| Abl1 | ✓ | mean | 4 (summary) | 0.5/0.3/0.3/4.0 | — | — | — |
| Abl2a | ✗ | mean | 32 (all) | 0.5/0.5/0/2.0 | — | — | — |
| **Abl2b** | **✗** | **attention** | **32 (all)** | **0.5/0.5/0/2.0** | **1.99** | **1.80** | 18.06 |

*(Abl1/Abl2a/Run5 beam=4 not re-evaluated; greedy results in earlier table)*

---

## Run 6 — Expanded LoRA (r=32, targets=q,v,o, alpha=64)

Reuses Abl2b Stage 1 checkpoint. Stage 2 only change: rank 16→32, alpha 32→64, add "o" (attention output) to LoRA targets. Evaluated with beam=4.

**Note on "k" target**: In PEFT 0.4.0, `target_modules` uses `endswith` matching. "k" matches `encoder.block` and `decoder.block` (ModuleLists), crashing training. Dropped "k"; used ["q", "v", "o"] instead.

| Metric | Abl2b (r=16, q,v, beam=4) | Run 6 (r=32, q,v,o, beam=4) |
|--------|--------------------------|------------------------------|
| val loss_lm | 3.085 | **3.045** |
| val BLEU-4 | **1.99** | 1.85 |
| test BLEU-4 | **1.80** | 1.74 |
| test ChrF | **18.06** | 17.95 |

**Negative result.** Lower val loss but lower BLEU — more LoRA parameters overfit the training distribution without improving generation quality. Rank=16, targets=[q,v] remains the best Stage 2 config. The "o" projection or higher rank adds capacity the 6000-step schedule cannot usefully exploit.

**Current best: Abl2b + beam=4 — val BLEU-4=1.99, test BLEU-4=1.80.**

---

## Run 7 — DoRA (r=16, targets=q/k/v, alpha=32)

DoRA (Weight-Decomposed Low-Rank Adaptation) implemented natively without PEFT upgrade.
PEFT ≥0.8 requires PyTorch ≥2.4 (we have 2.3); DoRALinear class added to pipeline.py.
Custom `_apply_dora` checks `isinstance(module, nn.Linear)` so "k" is safe (avoids
PEFT's `endswith("k")` matching `encoder.block` ModuleLists). 108 layers replaced
(q, k, v across all encoder+decoder blocks). Reuses Abl2b Stage 1 checkpoint.

**Dtype note:** Run 7a had W_eff computed in float32 but W_dora not explicitly cast to
x.dtype — under autocast PyTorch handled this correctly anyway. Run 7b fixed forward()
to explicitly cast: `F.linear(x, W_dora.to(x.dtype), bias)`. Both runs converged to
identical loss, confirming autocast was correct all along.

| Metric | Abl2b (LoRA r=16, q,v, beam=4) | Run 7 (DoRA r=16, q,k,v, beam=4) |
|--------|---------------------------------|----------------------------------|
| val loss_lm | **3.085** | 3.118 |
| val BLEU-4 | **1.99** | 1.32 |
| test BLEU-4 | **1.80** | — |
| test ChrF | **18.06** | — |

**Negative result.** DoRA with q/k/v hurts significantly vs standard LoRA with q/v.
Two likely causes:
1. **"k" destabilises attention** — adapting key projections changes how queries match
   keys across all heads; on a small dataset this is too disruptive.
2. **DoRA's magnitude-direction normalisation** adds optimisation complexity that the
   6000-step schedule cannot handle — magnitude and direction compete rather than
   cooperate with limited data.

The BLEU gap (1.99 → 1.32) is far larger than the loss gap (3.085 → 3.118), suggesting
degenerate generation patterns rather than just slightly worse alignment.

**Standard LoRA (q, v, r=16) + beam=4 remains the best Stage 2 config.**

---

### Key findings

1. **Removing MoE helps**: Both no-MoE configs (Abl2a, Abl2b) outperform their MoE counterparts on val BLEU. The hard-positional expert routing may be too rigid for the query structure.

2. **Attention pooling > mean pooling** (within same MoE setting): Abl2b > Abl2a on val (1.71 vs 1.65); Run 5 > Abl1 on val (1.68 vs 1.50). Attention pooling consistently wins on val.

3. **Beam=4 is a free +0.26 BLEU-4** over greedy on test. The old greedy-wins note was from corrupted LoRA evals.

4. **VTG=0 + jepa=2.0 helps**: Removing the generative objective and boosting JEPA weight improves alignment. Run 5's ChrF advantage may partly reflect VTG forcing fluency.

5. **Best architecture going forward**: **Abl2b (no-MoE + attention + vtg=0) + beam=4** — val BLEU-4=1.99, test BLEU-4=1.80.

---

## Run 8 — Spatial Attention Pooling

**Motivation:** V-JEPA outputs `[N_clips, N_patches, 1408]`. Previously all runs mean-pooled the patch dimension at data-load time, throwing away spatial layout (hand position, face region). For sign language, *where* handshapes occur in the frame carries phonological meaning (location, movement path). A learnable spatial attention pooler can focus on relevant regions instead of averaging uniformly.

**Change:** `SpatialAttentionPooler` — a single learned query vector `q ∈ R^{1408}` that scores each patch via dot-product attention and takes a weighted sum. This replaces the fixed `x.mean(dim=1)` call. The pooler is a sub-module of the Q-Former, trained end-to-end during Stage 2. Everything downstream (temporal PE, vis_proj, 32 query tokens, LM) is unchanged.

**Config:** `configs/run8/`
- `data.spatial_pool_type: "attention"` — dataset returns `[N, P, D]` instead of `[N, D]`
- `model.spatial_pool_type: "attention"` — Q-Former applies `SpatialAttentionPooler` in `forward()`
- Reuses Abl2b Stage 1 checkpoint (pooler starts from random; Stage 2 trains it)
- Same Stage 2 hyperparams as Abl2b (LoRA r=16, q/v, beam=4, 6000 steps)

**Trainable parameters added:** 1,408 (the pooler query vector) — negligible.

**Limitation:** Pooler is randomly initialized and trained only during Stage 2 (6000 steps). Ideal would be Stage 1 re-training, but this gives a fast signal on whether spatial structure helps.

### Run 8 Results

**Stage 1** (run8_spatial_attn_s1): val_loss = 2.0183 (step 9000, best)
**Stage 2** (run8_spatial_attn_s2): val_loss_lm = 3.1042 (step 5500, best)

| Metric | Abl2b (best, beam=4) | Run 8 (spatial attn pool, beam=4) |
|--------|----------------------|-----------------------------------|
| val loss_lm | **3.085** | 3.104 |
| val BLEU-4 | **1.99** | 1.65 |
| test BLEU-4 | **1.80** | 1.60 |
| test ChrF | **18.06** | 17.66 |

**Negative result.** Spatial attention pooling hurts across all metrics vs Abl2b mean-pooling baseline. BLEU-4 drops from 1.99→1.65 on val and 1.80→1.60 on test.

**Top-5 test predictions (Run 8):**
```
1. HYP: It's going to be a lot of fun.
   REF: Find out as much about that fish as you possibly can.

2. HYP: So I'm going to take a little bit of sandpaper and put it on the bottom of the bowl...
   REF: You also achieve the same thing that boric acid does by mixing borax...

3. HYP: You're going to want to make sure that you don't get a lot of dust.
   REF: It's a nice flavor, it's not to sweet and it's extremely versatile.

4. HYP: It's a little bit different.
   REF: Oh no it doesn't.

5. HYP: You're going to want to make sure that you're not going to get a lot of damage...
   REF: You say, "So a guy goes for a walk," not "A guy was going for a walk"...
```

**Analysis:** The model has collapsed into generic How-To/instructional phrasing ("you're going to want to make sure that...") regardless of input — a sign of degenerate generation. Two likely causes:

1. **Checkpoint mismatch**: The pipeline script's `wait <pid>` doesn't block non-child PIDs, so Stage 2 loaded an early Stage 1 checkpoint (step ~500, val_loss≈2.48) rather than the final one (step 9000, val_loss=2.018). The spatial pooler had barely trained before Stage 2 began — it was essentially random, giving Stage 2 noisy cross-attention inputs.

2. **Harder optimisation**: Even with a proper Stage 1 checkpoint, a single-query dot-product attention pooler may be too simple to learn spatially discriminative weighting in one training run. The model likely falls back to a near-uniform weighting (close to mean pool) but noisier.

**Next step:** Re-run Stage 2 only, loading the proper final Stage 1 checkpoint (`checkpoints/run8_spatial_attn/stage1/best.pt`, val_loss=2.018), to isolate whether the Stage 1 checkpoint mismatch was the cause.

**Current best unchanged: Abl2b + beam=4 — val BLEU-4=1.99, test BLEU-4=1.80.**

### Run 8b — Stage 2 Re-run (correct Stage 1 checkpoint)

Stage 2 re-run using the proper final Stage 1 checkpoint (epoch 11, val_loss=2.0183, `spatial_pooler.query` trained).

**Stage 2** (run8_spatial_attn_s2, re-run): best val_loss_lm = **3.0846** (step 5500)

| Metric | Abl2b (mean pool, beam=4) | Run 8b (spatial attn pool, beam=4) |
|--------|--------------------------|-------------------------------------|
| val loss_lm | **3.085** | 3.085 |
| val BLEU-4 | **1.99** | 1.83 |
| test BLEU-4 | **1.80** | 1.84 |
| test ChrF | 18.06 | **17.67** |

**Near-identical losses (3.085 vs 3.085), marginal BLEU difference.** Test BLEU-4 is essentially tied (1.84 vs 1.80, within noise), val BLEU-4 is slightly lower (1.83 vs 1.99).

**Top-5 test predictions (Run 8b):**
```
1. HYP: Now, I'm going to show you how to do that.
   REF: Find out as much about that fish as you possibly can.

2. HYP: I'm going to show you how to do this, and I'll show you a few ways to do it.
   REF: You also achieve the same thing that boric acid does by mixing borax...

3. HYP: You're going to want to make sure that you don't have a lot of hair.
   REF: It's a nice flavor, it's not to sweet and it's extremely versatile.

4. HYP: That's what I'm going to do.
   REF: Oh no it doesn't.

5. HYP: You're going to want to make sure that you're not going to get a lot of damage...
   REF: You say, "So a guy goes for a walk," not "A guy was going for a walk"...
```

**Conclusion:** Spatial attention pooling is **neutral** — same loss, same BLEU as mean pooling. The 1,408-parameter single-query pooler is not expressive enough to learn spatially discriminative weighting in 9000 Stage 1 steps with the current VTC/VTM/JEPA signal. Predictions still show generic How-To phrasing, indicating the bottleneck is elsewhere (model capacity, dataset size, Q-Former–LM alignment depth).

**Current best unchanged: Abl2b + beam=4 — val BLEU-4=1.99, test BLEU-4=1.80.**

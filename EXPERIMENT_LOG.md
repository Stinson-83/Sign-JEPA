# Sign-JEPA Experiment & Design Decision Log

Running record of architectural choices, ablations, and implementation decisions.
Intended for use in the paper/report. Append new entries as experiments run.

---

## Architecture Decisions

### A1 — Spatial queries removed from Q-Former
**Decision:** The Q-Former has no spatial query tokens — only temporal (28) and summary (4) queries.  
**Reason:** V-JEPA2.1 embeddings are already spatially aggregated at the encoder level. Each clip vector `[N_clips, 1408]` already encodes spatial structure. Adding a spatial query layer would be redundant and waste capacity.  
**Impact:** Cleaner architecture, fewer parameters, faster forward pass. The Q-Former focuses entirely on temporal reasoning and video-text alignment.

### A2 — MoE FFN inside Q-Former layers
**Decision:** Each Q-Former layer replaces the standard FFN with two parallel experts: one for temporal queries (28 tokens), one for summary queries (4 tokens).  
**Reason:** Temporal and summary queries serve fundamentally different roles — temporal queries should specialise in fine-grained clip-level reasoning while summary queries aggregate semantics for VTC. A shared FFN forces a compromise.  
**Implementation:** `QueryMoEIntermediate` and `QueryMoEOutput` — routing is positional (first 28 tokens → temporal expert, last 4 → summary expert), not learned gating.

### A3 — Visual input projection (vis_proj)
**Decision:** Added `vis_proj = nn.Linear(vjepa_dim, encoder_hidden_size, bias=False)` inside the Q-Former.  
**Reason:** V-JEPA variants output different embedding dims (1024 or 1408). The BLIP-2 Q-Former's cross-attention expects a fixed `encoder_hidden_size=1408`. Rather than enforcing a single input dim, a trainable projection bridges the gap. When `vjepa_dim == encoder_hidden_size`, `vis_proj` becomes `nn.Identity()` (zero overhead).  
**Impact:** The same codebase handles both 1024-dim and 1408-dim V-JEPA embeddings by changing one config value (`vjepa_dim`). The `project_embeddings.py` offline script (fixed random projection) was made redundant by this — the learned projection is strictly better.

### A4 — Temporal positional embeddings in vjepa_dim space
**Decision:** Temporal pos embeds are added to `s_v` *before* `vis_proj`, keeping them in the original `vjepa_dim` space.  
**Reason:** Positional information is a property of the input sequence, not of the Q-Former's internal representation. Applying it before projection is conceptually cleaner and avoids learning positional structure at a different scale.

### A5 — Q-Former trained fully from scratch (no BLIP-2 init)
**Decision:** Default training uses randomly initialised Q-Former weights (`Blip2QFormerConfig` built from YAML, no HuggingFace download).  
**Reason:** The cross-attention layers in BLIP-2 attend to image patch tokens, not temporal clip sequences. Pretrained BLIP-2 cross-attention weights encode spatial image-query relationships that may not transfer to temporal sign-language sequences.  
**Alternatives available in codebase:**
- `--bert_init`: loads `bert-base-uncased` self-attention + FFN weights (~440 MB). Cross-attention stays random. Good for small datasets.
- `--pretrained`: loads full BLIP-2 weights, distributes to MoE experts (~5 GB download).  
**Current run:** scratch init with reduced model (see T3).

### A6 — VTM redesigned to not use Q-Former text branch
**Decision:** VTM takes `cat([pool_visual(query_output), text_embed])` → `Linear(2×D, 2)` binary head. No text goes through the Q-Former.  
**Reason:** The newer transformers API (≥4.44) removed the text branch from `Blip2QFormerModel` entirely. The model is now purely a visual cross-attention bridge. Running text tokens through it is no longer possible without reimplementing the architecture.  
**Previous design (pre-API break):** Q-Former processed joint [query+text] tokens; first query output → `Linear(D, 2)`.  
**Gradient path:** CE loss → vtm_head → `[video_embed, text_embed]` → `pool_visual(query_output)` → Q-Former (visual side). The Q-Former still receives gradient from VTM.

### A7 — VTG redesigned using word_embeddings + visual context injection
**Decision:** VTG uses `self.word_embeddings` (fresh `nn.Embedding`, trained in Stage 1) + mean-pooled visual context: `lm_head(word_embeds(input_ids) + query_output.mean(dim=1, keepdim=True))`.  
**Reason:** Same API break as A6 — text token hidden states no longer available from `Blip2QFormerModel`. The word embedding table is a lightweight stand-in that receives gradient from the VTG CE loss.  
**Nature of VTG objective change:** Original VTG was causal autoregressive (text tokens causally attend to queries + previous text). New VTG is effectively a visually-conditioned embedding-to-token prediction — closer to masked LM than CLM. Still provides valid alignment gradient to the Q-Former via `query_output.mean()`.  
**Gradient path:** CE loss → lm_head → `(word_embeds + visual_ctx)` → `query_output.mean()` → Q-Former.

### A8 — FrozenTextEncoder uses mT5 shared embedding table only
**Decision:** `FrozenTextEncoder` loads `MT5EncoderModel`, extracts only `shared` (the word embedding `nn.Embedding(250112, 768)`), and discards the encoder stack.  
**Reason:** Full encoder forward is expensive and unnecessary for JEPA targets. Mean-pooled token embeddings provide a stable, semantically-grounded target space. The embedding table alone has 192M parameters capturing mT5's multilingual token semantics.  
**Impact:** ~192M params frozen (appear in total param count but not trainable count).

### A9 — Stage-2 projection with LayerNorm
**Decision:** `ProjectionLayer` applies `nn.LayerNorm(output_dim)` after the linear transform before passing tokens to the mT5 encoder.  
**Reason:** A randomly initialised linear projection mapping Q-Former outputs to mT5's input space produced embeddings at the wrong scale, causing the frozen encoder to amplify the mismatch into large gradients and divergence at high LR. LayerNorm keeps each projected token vector in the activation range the mT5 encoder expects regardless of Q-Former output scale.  
**Impact:** Eliminated projection divergence (B9). Enabled stable training with both low LR (1e-5) and with LoRA at 1e-4.

### A10 — Stage-2 uses LoRA on mT5 (not full freeze)
**Decision:** `lm_use_lora: true`, rank=16 on mT5 q,v attention matrices (encoder + decoder). ~1.8M additional trainable params.  
**Reason:** With fully frozen mT5, the decoder's cross-attention cannot adapt to attend to Q-Former visual tokens — it was trained to attend to mT5 text encoder outputs, not visual query vectors. Without LoRA, the loss was stuck at 15–17 (above the random baseline of 12.43) for 500+ steps with zero improvement.  
**LoRA scope:** `target_modules=["q", "v"]` with `TaskType.SEQ_2_SEQ_LM` — applied to all attention layers in both encoder and decoder.

---

## Training Decisions

### T1 — JEPA predictor disabled in Stage 2
**Decision:** `jepa_aux_weight: 0.0` in `stage2.yaml` — the JEPA predictor ψ is not trained in Stage 2.  
**Reason:** In Stage 2, the primary supervision is autoregressive CE loss from the frozen mT5 LM. This signal is far stronger and more direct than the MSE/cosine JEPA loss. Training ψ in Stage 2 wastes capacity and adds noise.

### T2 — Hard negative mining warm-up schedule
**Decision:** VTM uses random negatives for the first 2 epochs (`hard_neg_start_epoch: 2`), then switches to hard negatives mined from VTC similarity scores.  
**Reason:** In early training, VTC embeddings are not yet meaningful — mining "hard" negatives from random embeddings would just introduce noise. The warmup period lets VTC find a useful embedding space first, then VTM exploits it.

### T3 — Model size reduced for 30K dataset
**Decision:** Reduced Q-Former from 12 → 6 layers, 12 → 8 heads, intermediate 3072 → 1536.  
**Reason:** At 12 layers the model had ~212M trainable parameters for ~30K training samples. The parameter-to-sample ratio was ~7,000 params/sample — well into overfitting territory. Halving depth gives ~103M trainable params (~3,400 params/sample), more appropriate for the dataset size.  
**Observed impact:** Trainable params 212M → 103M. Training proceeded with clear loss decrease from the start.  
**Note:** When switching to the larger 1408-dim dataset, revisit this — 12 layers may be justified.

### T4 — LR schedule corrected: warmup_steps and total_steps (Stage 1)
**Decision:** Changed `warmup_steps: 1000 → 300`, `total_steps: 50000 → 15000`.  
**Reason:**  
- With 750 steps/epoch, 1000 warmup steps = 1.3 epochs of near-zero LR. The model was barely learning for the first epoch.  
- `total_steps: 50000` was misconfigured — actual training runs 20 × 750 = 15,000 steps. The cosine schedule decays to near-0 at 50K steps, so at step 15K (end of training) the LR was still ~80% of peak — the schedule never completed its decay.  
**Observed impact:** After fix, JEPA loss dropped 23% in the first 50 steps (13.5 → 10.4). Total loss dropped 33% (26.9 → 18.1) over the first 400 steps.

### T5 — Loss weights (equal weighting, ablation axis)
**Decision:** All four Stage-1 losses weighted equally: `vtc: 1.0, vtm: 1.0, vtg: 1.0, jepa: 1.0`.  
**Ablation variants defined in config:**
```yaml
# BLIP-2 baseline (no JEPA)
jepa: 0.0

# JEPA-only alignment
vtm: 0.0, vtg: 0.0, jepa: 1.0

# Full model (current)
vtc: 1.0, vtm: 1.0, vtg: 1.0, jepa: 1.0
```
**TODO:** Run ablations after Stage-2 baseline establishes a BLEU-4 floor (done — see R2).

### T6 — Loss competition between VTG and JEPA during warmup
**Observation (step 150–200):** As VTG dropped rapidly (8.17 → 7.54 → 6.87), JEPA spiked (10.4 → 10.4 → 11.8) before recovering.  
**Interpretation:** VTG gradient pulled query tokens toward text-token prediction; this temporarily degraded JEPA alignment. Resolved by step 250 as gradients balanced out. No intervention needed — expected behaviour for competing objectives.

### T7 — Stage-2 LR schedule corrected (same bug as T4)
**Decision:** `total_steps: 30000 → 6000`, `warmup_steps: 500 → 200` in `stage2.yaml`.  
**Reason:** With batch_size=32, ~25K training samples, grad_accum_steps=2: ~390 optimizer steps/epoch × 15 epochs ≈ 5,850 actual steps. Setting total_steps=30000 meant the cosine schedule never decayed — LR stayed near peak for all 15 epochs. Actual total steps confirmed as ~375/epoch × 15 = 5,625 once training ran.

### T8 — Stage-2 optimizer: three separate LR groups
**Decision:** Separate AdamW param groups: Q-Former (1e-5), Projection (1e-5), LoRA (1e-4).  
**Reason:** LoRA adapters (lora_B initialised to zero) need high LR to warm up quickly. At the shared projection_lr=1e-5, lora_B barely moved after 400+ steps, leaving the decoder unable to adapt to visual tokens. Standard LoRA training uses 1e-4 to 3e-4. Separate groups allow LoRA to warm up fast while Q-Former (already well-trained) and projection stay conservative.  
**Observed impact:** Loss dropped from 18.45 (warmup peak) to 11.98 within ~150 post-warmup steps, then to 6.95 by step 500.

### T9 — Stage-2 best checkpoint criterion changed to BLEU-4
**Decision:** `best.pt` now tracks best val/bleu4; `best_loss.pt` tracks best val/loss_lm.  
**Reason:** In the baseline run, val/loss_lm and val/bleu4 diverged after step 1500. The loss-best checkpoint (step 3000, val loss=4.08) had lower BLEU-4 (0.18) than the BLEU-best checkpoint (step 2000, bleu4=0.28). For a translation task, BLEU is the relevant metric for model selection. Tracking only val loss silently discarded the best-quality checkpoint.

---

## Implementation / Bug Fixes

### B1 — Config schema mismatch (critical)
**Bug:** `configs/model.yaml` had no `model:` top-level wrapper. All Python code reads `cfg.model.*` attributes. Since the YAML structure didn't match, every config read silently fell back to hardcoded Python defaults. The config files were effectively decorative.  
**Fix:** Restructured `model.yaml` with a `model:` wrapper and renamed all fields to match the flat attribute names the code expects.  
**Impact:** Without this fix, changing any model config value had no effect on training.

### B2 — Missing `__init__.py` files
**Bug:** All 7 `src/` subdirectories were missing `__init__.py`. Python couldn't treat them as packages, causing import errors.  
**Fix:** Created empty `__init__.py` in all 7 directories.

### B3 — Predictor default `num_t_queries=64`
**Bug:** `JEPAPredictor` defaulted to `num_t_queries=64` when config wasn't loaded. Since the Q-Former produces 32 query tokens total, slicing `[:, :64, :]` returned all 32 tokens fine but `[:, 64:, :]` (summary slice) returned an empty tensor.  
**Fix:** Changed default to 28 (matching `num_t_queries` in the actual config).

### B4 — Stage-2 resume bug
**Bug:** `train_stage2.py --resume checkpoint.pt` loaded the Stage-2 checkpoint, then the `Stage2Trainer.__init__` constructor immediately overwrote the Q-Former with Stage-1 weights, discarding the resumed state.  
**Fix:** Added `resumed: bool = False` parameter to `Stage2Trainer`. When `resumed=True`, the Stage-1 checkpoint loading is skipped.

### B5 — Hardcoded BERT vocab size (30522)
**Bug:** `lm_head = nn.Linear(query_dim, 30522)` hardcoded BERT's vocab size. If a different tokenizer is used, the head dimension would be wrong silently.  
**Fix:** Tokenizer is now created before the head: `nn.Linear(query_dim, self.tokenizer.vocab_size)`.

### B6 — Attention mask API break (transformers ≥ 4.44)
**Bug:** Newer transformers rewrote BLIP-2's internal masking. Passing a pre-built `[B, Q+L, Q+L]` mask caused `RuntimeError: tensor a (32) must match tensor b (53)`. Passing `[B, L]` (text-only mask) caused `RuntimeError: tensor a (32) must match tensor b (6)`.  
**Fix:** Pass `attention_mask=None` — the newer API builds all masks internally.

### B7 — Blip2QFormerModel text branch removed (transformers ≥ 4.44)
**Bug:** Newer transformers completely removed the text branch from `Blip2QFormerModel`. `forward()` no longer accepts `input_ids`; `last_hidden_state` contains only query token outputs. VTM and VTG both crashed.  
**Fix:** Redesigned VTM (A6) and VTG (A7) to work without text in the Q-Former.

### B8 — HuggingFace download on every init
**Bug:** `SignLanguageVideoQFormer.__init__` called `Blip2Config.from_pretrained(name)` just to get config defaults, triggering a network call even for scratch training.  
**Fix:** Replaced with `Blip2QFormerConfig(...)` built directly from YAML values. No network dependency for scratch init.

### B9 — Stage-2 projection LR divergence
**Bug:** `projection_lr: 1e-4` caused training divergence at step ~300 (loss 16→29 within 50 steps). Divergence began exactly at warmup peak (step 200).  
**Root cause:** Frozen mT5 encoder provides clean, large gradients to the projection. With random init and high LR, gradient clipping (norm=1.0) was ineffective — every step made the maximum possible update.  
**Fix:** (1) Added `nn.LayerNorm(output_dim)` to `ProjectionLayer` (A9). (2) Lowered `projection_lr: 1e-4 → 1e-5`.

### B10 — sacrebleu 2.x API break
**Bug:** `sacrebleu.corpus_bleu(..., max_ngram_order=n)` crashed with `TypeError: unexpected keyword argument`. sacrebleu 2.x removed the module-level function entirely.  
**Fix:** Replaced with class-based API: `BLEU(max_ngram_order=n).corpus_score(hypotheses, refs).score`.  
**Impact:** Crashed Stage-2 training at step 500 before any checkpoint was saved.

### B11 — Frozen mT5 decoder cannot adapt to visual tokens
**Bug:** With `lm_use_lora: false`, loss stuck at 16–17 (above random 12.43) for 500+ steps with zero improvement. The decoder's cross-attention was pre-trained for mT5 text encoder outputs — it cannot adapt to visual tokens without fine-tuning.  
**Fix:** Enabled LoRA rank=16 (A10). Loss dropped below random baseline within 150 post-warmup steps.

### B12 — LoRA adapters never activate at shared LR=1e-5
**Bug:** LoRA parameters (lora_B initialised to zero) placed in the same param group as the projection (lr=1e-5). At this LR, lora_B barely moved after 400+ steps — the decoder cross-attention was effectively still frozen mT5.  
**Fix:** Separate LoRA param group with lr=1e-4 (T8).

### B13 — Stage-2 best checkpoint tracked by loss, not BLEU
**Bug:** Trainer saved `best.pt` by `val/loss_lm`. In the baseline run, val loss and BLEU-4 diverged after step 1500: loss continued improving to 4.08 (step 3000) while BLEU peaked at 0.28 (step 2000) and declined to 0.18 (step 3000). The actual best-BLEU checkpoint was never saved.  
**Fix:** Now saves `best.pt` (best BLEU-4) and `best_loss.pt` (best val loss) separately (T9).

---

## Datasets

### DS1 — iSign dataset (1024-dim embeddings)
- ~30,000 video-text pairs; train: ~24K, val: ~3K
- V-JEPA embeddings: `[N_clips, 1024]` (already spatially pooled)
- Used for all runs up to and including O1b with `vjepa_dim: 1024`
- Model size reduced (T3) for this dataset size

### DS2 — iSign dataset (1408-dim embeddings) ← current
- Same video-text pairs as DS1
- Raw V-JEPA2.1 ViT-Giant embeddings: `[N_clips, 4608, 1408]`
- Spatial pooling via `precompute_spatial_pooling.py` → `[N_clips, 1408]`
- `vjepa_dim: 1408` in config — `vis_proj` is now `Linear(1408, 1408)` (square, no info loss vs previous 1024→1408 upsampling)
- Dataset updated to handle raw 3D embeddings online if spatial pooling not precomputed (A13)

---

## Baseline Results

| Run | VTC | VTM | VTG | JEPA | BLEU-4 | chrF | Notes |
|-----|-----|-----|-----|------|--------|------|-------|
| Stage1 scratch 6L | 0.995 | 0.559 | 4.654 | 11.17 | — | — | 30K iSign, 1024-dim, best at epoch 11/20 |
| Stage2 baseline | — | — | — | — | **0.28** | 11.95 | Best BLEU at step 2000 (ep 5); val loss diverged from BLEU after ep 4 |

### R0 — Stage 1 training dynamics
**Best checkpoint at epoch 11/20.** Val loss stopped improving at epoch 11, meaning the model overfit on the 30K dataset after that. Epochs 12–20 degraded or plateaued.  
**Implication:** For ablation runs, use `epochs: 12` as the effective budget on this dataset, not 20.

### R1 — Stage 1 final loss analysis

**VTC = 0.995** (random baseline for B=32: ln(32) ≈ 3.47) — very strong. Summary queries aligned well to mT5 text embeddings in cosine space.

**VTM = 0.559** (random: ln(2) = 0.693) — converged correctly; model reliably distinguishes matched/mismatched pairs.

**VTG = 4.654** (random: ln(30522) ≈ 10.33) — decent. Word-embedding + visual-context prediction learned reasonable vocabulary statistics.

**JEPA = 11.17 (degraded from 7.79 at step 400)** — JEPA worsened during training. VTC dominated gradient flow through shared self-attention, reorganising representations in a way that degraded temporal-query alignment. The JEPA loss increasing while VTC improved is a direct signal of objective competition.

### R2 — Stage 2 baseline results and analysis

**Stage 2 training dynamics (baseline run):**

| Step | Epoch | train loss | val loss | BLEU-1 | BLEU-4 | chrF |
|------|-------|------------|----------|--------|--------|------|
| 500  | 1.3   | 6.95       | 6.54     | 5.88   | 0.06   | 2.96 |
| 1500 | 4     | 4.68       | 4.37     | 5.86   | 0.22   | 11.95 |
| 2000 | 5.3   | 4.70       | 4.45     | 4.08   | **0.28** | 8.76 |
| 3000 | 8     | 4.60       | **4.08** | 3.94   | 0.18   | 10.49 |

**BLEU-4 peaked at step 2000 (epoch 5) and declined thereafter.** Val loss continued improving (new best 4.08 at step 3000), but this did not translate to better generation — training was stopped at epoch 8.

**Why BLEU-4 plateaued at ~0.28:** Three compounding factors from Stage 1:

1. **JEPA degraded → 28/32 query tokens carry weak signal.** The JEPA objective was the only training signal for the temporal queries. With JEPA final loss at 11.17 (above its step-400 value of 7.79), the temporal queries are not well-aligned to the text embedding space. In Stage 2, the mT5 encoder receives all 32 query tokens — but 28/32 (87.5%) are temporal queries with limited semantic content. The LM effectively works with 4 well-aligned tokens and 28 noisy ones.

2. **VTC + VTM are both retrieval-quality losses on the same 4 summary tokens.** VTC aligns summary queries via cosine similarity; VTM adds a binary match/no-match classification using those same mean-pooled summary queries. Both losses push discriminative alignment for retrieval. Neither pushes the queries toward being useful for sequential token generation. With two discriminative losses and one degraded predictive loss, Stage 1 produced a retrieval-optimised Q-Former rather than a generation-optimised one.

3. **VTG was non-autoregressive (A7).** The redesigned VTG predicts each token independently using `word_embeds + query_output.mean()` — a bag-of-words signal, not a causal one. This never shaped the query representations to encode ordered text structure that the Stage 2 autoregressive LM needs.

**Additional factor:** Hard negative mining in VTM (T2, active from epoch 2) applied strong discriminative gradient to shared Q-Former self-attention exactly when JEPA was already struggling. This likely contributed to JEPA's continued degradation after epoch 2.

**val/loss_lm vs BLEU divergence:** From step 1500 onward, the model over-optimised the teacher-forced token prediction objective while beam-search generation quality plateaued and declined. This is a known exposure-bias effect in seq2seq training — teacher-forced loss and generation BLEU can decouple when the model overfits the training token distribution.

### R3 — Stage 2 Run 2 (flan-t5-base)
**Status:** Complete  
**Change:** Switched LM from `google/mt5-base` → `google/flan-t5-base` (flan-mT5 not publicly available; flan-T5 is better anyway — English-only, no multilingual noise)  
**Root cause of R2 failure (B14):** mT5-base's span-corruption pretraining hard-wired an unconditional prior: decoder `<pad>` → `<extra_id_0>`. This prior could not be overcome with 24K samples + LoRA because teacher-forced training never requires the model to generate the first real token autoregressively. Loss went from 17→4 (teacher-forcing worked) but every beam-search output started with `<extra_id_0>` followed by multilingual noise. Suppressing extra_id tokens at inference only revealed that the LoRA adapters had learned no real visual→text mapping — outputs were random Arabic/Chinese/Bengali/Russian characters from mT5's 100-language vocabulary.  
**Why flan-t5 fixes this:** Instruction-tuned on 1800+ NLP tasks including translation. Its decoder prior given `<pad>` is to generate English text. English-only — no multilingual noise. Same d_model=768, same LoRA config.  
**Training result:** val/loss_lm=3.67 (vs mT5's best 4.08), train loss=3.85, 15 epochs.  
**Test results (best.pt, epoch 14):**

| Decoding | BLEU-1 | BLEU-4 | chrF |
|---|---|---|---|
| beam=4 | 1.25 | 0.01 | 4.66 |
| beam=4 + no_repeat_ngram=3 + rep_penalty=1.3 | **3.13** | **0.04** | **9.12** |

**Inference fixes retained:** `bad_words_ids` (sentinel suppression) + `no_repeat_ngram_size=3` + `repetition_penalty=1.3` in `beam_search.py`.  
**Qualitative observation:** Model generates real English for some inputs (e.g. topically correct sentence fragments about referenced entities). Subword artifacts (`a n who ? where ?`) appear on low-confidence predictions — T5 SentencePiece boundaries bleeding through.  
**Bottleneck identified:** Stage 1 Q-Former quality. Temporal queries carry weak signal (JEPA degraded in Stage 1). Fixing Stage 1 is the primary lever for BLEU improvement.

---

### D1 — JEPA-only diagnostic run (5 epochs, vtc=vtm=vtg=0, jepa=1.0)
**Purpose:** Fast check (before committing to a 12-epoch O1 run) of whether the
JEPA objective can converge cleanly in isolation, i.e. whether gradient
competition is the sole cause of JEPA's degradation.  
**Result:** JEPA loss stayed noisy (oscillating ~6.6–12.8 within the same epoch);
val/loss plateaued at 9.57 across three consecutive evals (steps 500/1000/1500)
with no downward trend. **Did not converge cleanly even without competition.**  
**Conclusion:** Competition was *not* the whole story (rejects the simple form of
O1's hypothesis). Combined with the code review (D2), the real culprits were the
JEPA *target quality* (A8 — bag-of-words embedding table) and the predictor only
pooling summary queries (so JEPA never trained the temporal queries at all).

### D2 — Pre-O1 codebase review: two structural bugs found
Found while auditing the pipeline before the real Stage-1 rerun:

1. **Predictor pooled only summary queries (critical).** `model.yaml` had
   `predictor_pool_source: "summary"`, so `JEPAPredictor._select` returned only
   the 4 summary queries. JEPA gradient therefore never reached the 28 temporal
   queries — doubling the JEPA weight would have done nothing for them. This also
   corrects the earlier claim (in R2's analysis) that "JEPA was the only training
   signal for the temporal queries": with summary pooling it was *no* direct
   signal. **Fix:** `predictor_pool_source: "all"`.
2. **MSE loss unsuited to contextual targets.** With the text encoder upgraded to
   full flan-t5 contextual embeddings (A11), the raw target magnitudes are large
   and variable, making MSE scale-dominated and noisy. **Fix:**
   `jepa.loss_type: "cosine"` (scale-invariant; consistent with VTC's normalized
   text embeddings).

### A11 — Text encoder upgraded to full contextual encoder (flan-t5-base)
**Decision:** `FrozenTextEncoder` now loads the full `T5EncoderModel`
(flan-t5-base) and mean-pools `last_hidden_state`, instead of the old mT5 shared
embedding-table lookup (A8).  
**Reason:** (a) JEPA targets are now context-sensitive, not bag-of-words —
encoding word order and sentence semantics. (b) The target space matches the
Stage-2 generation model (flan-t5-base), so Stage 1 trains the Q-Former toward
exactly the representation space Stage 2's projection must bridge to. This
end-to-end alignment was impossible when the JEPA target was mT5 while generation
was flan-t5.  
**Efficiency:** Targets precomputed once via
`scripts/precompute_text_embeddings.py` → `data/text_embeddings.pt`
({sample_id: [768]}). `SignTranslationDataset` loads the cache and injects
`text_embed` per item; Stage-1 pipeline uses `batch["text_embed"]` and skips the
live encoder entirely. Stage 1 training time dropped from ~8 hrs → ~40 min.  
**Code fixes (codebase sweep, 2026-06-02):** Three hardcoded `"google/mt5-base"`
fallback defaults updated to `"google/flan-t5-base"`: `configs/model.yaml`
(`text_encoder_name`), `src/models/pipeline.py` (Stage-2 `lm_name` default),
`src/data/tokenizer.py` (`LMTokenizer` default). `text_encoder.py` retains the
mt5 branch for legacy compatibility but will not be invoked with current config.

### A12 — vjepa_dim updated to 1408 (ViT-Giant native dimension)
**Decision:** `vjepa_dim: 1024 → 1408` in `model.yaml`; `embedding_dim: 1024 → 1408` in `data.yaml`.  
**Reason:** The actual V-JEPA2.1 ViT-Giant embeddings have dimension 1408. Previous runs were using `vjepa_dim: 1024`, which meant `vis_proj` was a `Linear(1024, 1408)` upsampling — introducing 384 dimensions of learned noise from the projection. With `vjepa_dim: 1408`, `vis_proj` is now `Linear(1408, 1408)`: still a learned transformation but without the dimensional bottleneck. Raw embeddings are `[N_clips, 4608, 1408]` and are spatially pooled to `[N_clips, 1408]` before the Q-Former.

### A13 — Dataset handles 3D embeddings online
**Decision:** `SignTranslationDataset._load_embedding` now detects `[N, P, D]` tensors and applies mean pooling over the patch dimension automatically.  
**Reason:** Avoids requiring `precompute_spatial_pooling.py` to be run before training. If raw `[N, 4608, 1408]` files are on disk the pipeline works immediately. Precomputing is still recommended for repeated training (loads smaller files from disk each epoch).

### B14 — Beam search `length_penalty`/`early_stopping` silently ignored
**Bug:** `beam_search.py` passed `length_penalty=0.6` and `early_stopping=True` to `model.generate()` with `inputs_embeds`. Newer transformers silently ignores these flags when encoder outputs are passed via embeddings, printing: `"The following generation flags are not valid and may be ignored: ['early_stopping', 'length_penalty']"`. Without length penalty, beam search heavily favours short sequences — outputs collapsed to single `.` for most inputs (BLEU collapsed from 3.28 to 2.42 when switching from O1a to O1b).  
**Fix:** `beam_search.py` now conditionally applies `length_penalty` only when `beam_width > 1` and removes `early_stopping`. Default changed to `beam_width: 1` (greedy) in `stage2.yaml` since greedy outperformed broken beam search.  
**Impact:** Switching to greedy restored BLEU-4 from 0.03 → 0.06 on O1b.

---

## Observations / Ablation TODOs

### O1 — JEPA-VTC gradient competition → primary ablation
**Observation:** JEPA loss worsened from 7.79 → 11.17 while VTC dropped 3.47 → 0.995 during Stage 1. VTC and VTM together apply double discriminative pressure on the summary queries, crowding out JEPA's predictive signal to the temporal queries.  
**Planned ablation:** Re-run Stage 1 with `vtc: 0.5, vtm: 0.5, jepa: 2.0, vtg: 1.0`.  
**Hypothesis:** JEPA converges, temporal queries carry richer semantic signal, Stage 2 BLEU-4 improves over the flan-t5 baseline (BLEU-1 3.13 / BLEU-4 0.04).  
**Revised after D1/D2:** The reweighting alone is *not* expected to be sufficient —
the diagnostic (D1) showed JEPA doesn't converge cleanly even in isolation. The
O1 rerun is now bundled with three structural fixes that are the actual levers:
predictor `pool_source: "all"` (D2.1), `jepa.loss_type: "cosine"` (D2.2), and the
contextual flan-t5 JEPA targets (A11). The loss reweighting rides along on top.  
**Status:** Two runs completed.

**O1a — Stage 1 with mt5-base targets + Stage 2 (structurally fixed, wrong target encoder):**
Stage 1 ran with `predictor_pool_source: "all"` + `loss_type: "cosine"` but cache
was built from mt5-base embedding table (not flan-t5 contextual). JEPA cosine loss
converged to **0.2266** (cosine similarity ≈ 0.77) — first meaningful JEPA
convergence, confirming D2.1 and D2.2 were the critical fixes. Stage 1 losses:
jepa=0.23, vtc=1.50, vtm=0.56, vtg=5.09. Training time: ~40 min (precomputed cache).

Stage 2 results (best.pt, epoch 10, beam=4 + no_repeat_ngram=3 + rep_penalty=1.3):

| Metric | O1a | Previous best (old Stage 1 + flan-t5) | Δ |
|--------|-----|---------------------------------------|---|
| BLEU-1 | 3.28 | 3.13 | +5% |
| BLEU-4 | 0.03 | 0.04 | ≈0 |
| chrF   | **12.99** | 9.12 | **+42%** |

**Qualitative:** Some outputs are coherent English ("Whether it is a place where
there are so many places..."), confirming temporal queries now carry signal.
Persistent issues: subword artifacts (lines 1–3), occasional Cyrillic characters
(line 8) — both consistent with mt5 target-space mismatch.  
**Bottleneck:** Stage 1 trained toward mt5 embedding space; Stage 2 flan-t5 LM
expects a different representation. Target-space alignment (O1b) is the next lever.

**O1b — Stage 1 with flan-t5-base contextual targets + Stage 2 (correct):**
Stage 1: JEPA cosine converged to **0.3605** (harder contextual targets, expected).
VTC dropped to **0.908** (vs O1a's 1.505) — flan-t5 contextual embeddings are
more discriminative for retrieval than mt5 bag-of-words.

Stage 2 initial results (beam=4): BLEU-1=2.42, chrF=6.23 — worse than O1a due to
beam search mode collapse. Root cause: `early_stopping` and `length_penalty` are
silently ignored in the current transformers version when using `inputs_embeds`.
Without length penalty, beam search heavily favours short sequences (`.` + EOS).

**After switching to greedy (beam=1):**

| Metric | O1a beam=4 | O1b beam=1 | Δ |
|--------|------------|------------|---|
| BLEU-1 | 3.28 | 3.31 | +1% |
| BLEU-4 | 0.03 | **0.06** | **+100%** |
| chrF   | 12.99 | 9.52 | -27% |

BLEU-4=0.06 is the best 4-gram score achieved. Some outputs are long coherent
English sentences (e.g. multi-sentence paragraph about US Department of Defense).
No Cyrillic on most outputs — flan-t5 target alignment is working. chrF lower than
O1a because O1b still has some `.` collapses and subword artifacts.

**Fix applied:** `beam_search.py` conditionally omits `length_penalty`/`early_stopping`
for greedy; `stage2.yaml` defaults to `beam_width: 1`.

### O1c — Full pipeline with 1408-dim embeddings (pending)
**Change from O1b:** Switched from DS1 (1024-dim spatially-pooled) to DS2 (1408-dim ViT-Giant native). All other settings identical to O1b: flan-t5-base targets, cosine JEPA loss, predictor pool_source=all, jepa=2.0/vtc=0.5/vtm=0.5/vtg=1.0, 12 Stage-1 epochs, 15 Stage-2 epochs, greedy decoding.  
**Hypothesis:** Richer 1408-dim features → better Q-Former representations → improved Stage-2 BLEU over O1b (BLEU-4=0.06, chrF=9.52).  
**Status:** Starting. wandb: `stage1_o1_jepa2_1408` / `stage2_o1_flant5_1408`.

### O2 — Autoregressive VTG as an alternative Stage-1 objective
**Observation:** Redesigned VTG (A7) is non-autoregressive and provides a bag-of-words generation signal. A proper autoregressive VTG (causal LM decoding from query tokens) would better shape query representations for Stage 2 generation.  
**Constraint:** Requires reimplementing the text branch inside the Q-Former (removed in transformers ≥4.44, B7), or using a separate small causal LM head for Stage 1 VTG.  
**Priority:** Lower than O1 — run O1 ablation first to isolate the JEPA weight effect.

---
*Last updated: 2026-06-02 (O1c starting — 1408-dim embeddings, all structural fixes in place)*

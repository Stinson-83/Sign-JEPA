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

### T4 — LR schedule corrected: warmup_steps and total_steps
**Decision:** Changed `warmup_steps: 1000 → 300`, `total_steps: 50000 → 15000`.  
**Reason:**  
- With 750 steps/epoch, 1000 warmup steps = 1.3 epochs of near-zero LR. The model was barely learning for the first epoch. At step 100 the LR was 1e-5, showing as `0.0000` in logs.  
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
**TODO:** Run ablations after Stage-1 baseline converges.

### T6 — Loss competition between VTG and JEPA during warmup
**Observation (step 150–200):** As VTG dropped rapidly (8.17 → 7.54 → 6.87), JEPA spiked (10.4 → 10.4 → 11.8) before recovering.  
**Interpretation:** VTG gradient pulled query tokens toward text-token prediction; this temporarily degraded JEPA alignment. Resolved by step 250 as gradients balanced out. No intervention needed — expected behaviour for competing objectives.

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
**Bug:** Newer transformers rewrote BLIP-2's internal masking. `Blip2QFormerModel.forward()` now calls `create_bidirectional_mask()` internally. Passing a pre-built `[B, Q+L, Q+L]` mask caused: `RuntimeError: The size of tensor a (32) must match tensor b (53)`. Passing `[B, L]` (text-only mask) then caused: `RuntimeError: size of tensor a (32) must match tensor b (6)` (text mask applied to query self-attention).  
**Fix:** Pass `attention_mask=None` — the newer API builds all masks internally and does not accept external masks.

### B7 — Blip2QFormerModel text branch removed (transformers ≥ 4.44)
**Bug:** Newer transformers completely removed the text branch from `Blip2QFormerModel`. The `forward()` signature no longer accepts `input_ids`; there is no `embeddings` module; `last_hidden_state` only contains query token outputs (not text). VTM and VTG both crashed trying to use text outputs that no longer exist.  
**Fix:** Redesigned VTM (A6) and VTG (A7) to work without text in the Q-Former.  
**Root signature change:** `Blip2QFormerModel.forward()` now accepts only: `query_embeds, query_length, attention_mask, head_mask, encoder_hidden_states, encoder_attention_mask, **kwargs`.

### B8 — HuggingFace download on every init
**Bug:** `SignLanguageVideoQFormer.__init__` called `Blip2Config.from_pretrained(name)` just to get config defaults, triggering a network call even for scratch training.  
**Fix:** Replaced with `Blip2QFormerConfig(hidden_size=..., num_layers=..., ...)` built directly from YAML values. No network dependency for scratch init.

---

## Datasets

### D1 — iSign dataset (1024-dim embeddings)
- ~30,000 video-text pairs
- V-JEPA embeddings: `[N_clips, 1024]` (already spatially pooled)
- Used for initial training runs with `vjepa_dim: 1024`
- Model size reduced (T3) for this dataset size

### D2 — Planned: 1408-dim dataset
- Larger dataset (exact size TBD)
- V-JEPA2.1 ViT-Giant embeddings: `[N_clips, 1408]`
- Set `vjepa_dim: 1408` in config — `vis_proj` becomes `nn.Identity()` automatically
- Consider restoring 12-layer Q-Former (T3)

---

## Baseline Results (to be filled)

| Run | VTC | VTM | VTG | JEPA | BLEU-4 | Notes |
|-----|-----|-----|-----|------|--------|-------|
| Stage1 scratch 6L (ongoing) | — | — | — | — | — | 30K iSign, 1024-dim |

---
*Last updated: 2026-05-31*

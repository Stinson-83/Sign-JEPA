# src/models/pipeline.py
"""
Stage-1 Pipeline for Indian Sign Language → English translation.

Composes: Q-Former, JEPA Predictor, Frozen Text Encoder, and all Stage-1 losses
(VTC, VTM, VTG, JEPA) into a single nn.Module whose forward() returns a
combined loss and a logging dict.

Input contract (from collate_fn):
    batch = {"s_v": [B, N_max, 1408], "mask": [B, N_max] bool, "text": list[str]}
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.models.qformer import SignLanguageVideoQFormer
from src.models.predictor import JEPAPredictor
from src.models.text_encoder import FrozenTextEncoder
from src.losses.vtc import VTCLoss
from src.losses.vtm import VTMLoss
from src.data.hard_negatives import HardNegativeMiner
from src.losses.vtg import VTGLoss
from src.losses.jepa import JEPALoss
from src.losses.combined import CombinedStage1Loss


class SignLanguageStage1Pipeline(nn.Module):
    """
    Full Stage-1 model.  One forward() call computes all four losses.

    Trainable: Q-Former, Predictor, VTM head, LM head, VTC temperature.
    Frozen:    Text Encoder.
    """

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        query_dim = getattr(cfg.model, "query_dim", 768)
        num_t = getattr(cfg.model, "num_t_queries", 28)
        num_sm = getattr(cfg.model, "num_sm_queries", 4)
        self.num_t = num_t
        self.num_sm = num_sm
        self.total_queries = num_t + num_sm
        # "summary" = pool only the last num_sm queries (default); "all" = pool all 32
        self.vtc_pool_queries = getattr(cfg.model, "vtc_pool_queries", "summary")

        # ── sub-modules ─────────────────────────────────────────────
        self.qformer = SignLanguageVideoQFormer(cfg)
        self.predictor = JEPAPredictor(cfg)
        self.text_encoder = FrozenTextEncoder(cfg)

        # ── task heads ──────────────────────────────────────────────
        # VTM: [video_pool; text_embed] → 2-class head; dims match since query_dim == text_embed_dim
        self.vtm_head = nn.Linear(2 * query_dim, 2)
        # VTG: flan-t5 tokenizer so VTG gradient targets the same vocab space as Stage 2.
        # Q-Former self-attention is still BERT-init; only the VTG vocabulary changes.
        vtg_lm_name = getattr(cfg.model, "lm_model_name", "google/flan-t5-base")
        self.tokenizer = AutoTokenizer.from_pretrained(vtg_lm_name, use_fast=True)
        self.word_embeddings = nn.Embedding(self.tokenizer.vocab_size, query_dim)
        self.lm_head = nn.Linear(query_dim, self.tokenizer.vocab_size, bias=False)

        # ── losses ──────────────────────────────────────────────────
        vtc_temp = getattr(cfg.stage1.vtc, "temperature", 0.07)
        jepa_type = getattr(cfg.stage1.jepa, "loss_type", "mse")
        self.vtc_loss_fn = VTCLoss(init_temperature=vtc_temp)
        self.vtm_loss_fn = VTMLoss()
        self.vtg_loss_fn = VTGLoss()
        self.jepa_loss_fn = JEPALoss(loss_type=jepa_type)
        self.combined_loss_fn = CombinedStage1Loss(cfg)

        # ── hard-negative miner (for VTM) ───────────────────────────
        vtm_cfg = cfg.stage1.vtm
        self.hard_neg_miner = HardNegativeMiner(
            num_hard_negatives=getattr(vtm_cfg, "num_hard_negatives", 1),
            num_random_negatives=getattr(vtm_cfg, "num_random_negatives", 1),
            warmup_epochs=getattr(vtm_cfg, "hard_neg_start_epoch", 2),
        )

    # ------------------------------------------------------------------ #
    #  helpers                                                             #
    # ------------------------------------------------------------------ #

    def pool_visual(self, query_output: torch.Tensor) -> torch.Tensor:
        """Pool queries → [B, D] for VTC/VTM. Uses summary-only or all queries per config."""
        if self.vtc_pool_queries == "all":
            return query_output.mean(dim=1)
        return query_output[:, self.num_t:, :].mean(dim=1)

    @torch.no_grad()
    def tokenize(self, text_list: list[str], device: torch.device) -> dict:
        """Tokenize text for the Q-Former's BERT text branch."""
        tok = self.tokenizer(
            text_list, padding=True, truncation=True,
            max_length=64, return_tensors="pt",
        )
        return {k: v.to(device) for k, v in tok.items()}

    # ------------------------------------------------------------------ #
    #  per-objective forwards                                              #
    # ------------------------------------------------------------------ #

    def _compute_vtc(self, query_output, text_embeds):
        """Video-Text Contrastive on summary-pooled queries vs text embeds."""
        video_embeds = F.normalize(self.pool_visual(query_output), dim=-1)
        text_norm = F.normalize(text_embeds, dim=-1)
        return self.vtc_loss_fn(video_embeds, text_norm), video_embeds, text_norm

    def _compute_jepa(self, query_output, text_embeds):
        """JEPA latent alignment: predictor(queries) ↔ frozen text embed."""
        s_y_hat = self.predictor(query_output)        # [B, D]
        return self.jepa_loss_fn(s_y_hat, text_embeds.detach())

    def _compute_vtm(self, query_output, text_embeds, video_norm, text_norm, epoch):
        """Video-Text Matching with hard negatives.

        The newer HF BLIP-2 has no text branch in the QFormer, so VTM is
        implemented by concatenating mean-pooled video and text embeddings
        and running them through a binary classification head.
        """
        video_embed = self.pool_visual(query_output)                 # [B, query_dim]

        neg_info = self.hard_neg_miner.mine(video_norm, text_norm, epoch=epoch)
        neg_v = neg_info["neg_video_idx"]                 # [N_neg]
        neg_t = neg_info["neg_text_idx"]                  # [N_neg]

        # positive pairs: matched (video_i, text_i)
        pos_input = torch.cat([video_embed, text_embeds], dim=-1)       # [B, 2*text_embed_dim]
        pos_logits = self.vtm_head(pos_input)                           # [B, 2]

        # negative pairs: mismatched (video_neg, text_neg)
        neg_input = torch.cat([video_embed[neg_v], text_embeds[neg_t]], dim=-1)  # [N_neg, 2*text_embed_dim]
        neg_logits = self.vtm_head(neg_input)                           # [N_neg, 2]

        all_logits = torch.cat([pos_logits, neg_logits], dim=0)
        return self.vtm_loss_fn(all_logits, neg_info["labels"])

    def _compute_vtg(self, query_output, tok):
        """Video-grounded Text Generation.

        Uses self.word_embeddings (trained during Stage 1) to look up text
        token embeddings, adds mean-pooled visual context to each position,
        then applies lm_head and computes CE loss.  Gradient reaches the
        QFormer via query_output.mean().
        """
        text_embeds = self.word_embeddings(tok["input_ids"])              # [B, L, D]
        visual_ctx  = query_output.mean(dim=1, keepdim=True)             # [B, 1, D]
        lm_logits   = self.lm_head(text_embeds + visual_ctx)             # [B, L, V]

        labels = tok["input_ids"].clone()
        labels[tok["attention_mask"] == 0] = -100
        return self.vtg_loss_fn(lm_logits, labels)

    # ------------------------------------------------------------------ #
    #  main forward                                                        #
    # ------------------------------------------------------------------ #

    def forward(self, batch: dict, epoch: int = 0):
        """
        Full Stage-1 forward.

        Args:
            batch: from collate_fn — keys: s_v, mask, text
            epoch: current epoch (controls hard-negative scheduling)
        Returns:
            total_loss: scalar for .backward()
            log_dict:   per-loss values for wandb / console logging
        """
        s_v = batch["s_v"]                                 # [B, N, 1408]
        mask = batch["mask"]                               # [B, N] bool
        text = batch["text"]                               # list[str]
        device = s_v.device

        # ── shared computations ─────────────────────────────────────
        # Use precomputed embeddings when available (loaded by dataset from
        # text_embed_cache), otherwise run the full encoder live.
        if "text_embed" in batch:
            text_embeds = batch["text_embed"].to(device)    # [B, D]
        else:
            text_embeds = self.text_encoder(text)["target_embedding"]  # [B, D]
        tok = self.tokenize(text, device)

        qf_vis = self.qformer(s_v, mask)                   # vision-only
        query_output = qf_vis["query_output"]              # [B, Q, 768]

        # ── individual losses ───────────────────────────────────────
        losses = {}
        vtc_loss, video_norm, text_norm = self._compute_vtc(query_output, text_embeds)
        losses["vtc"] = vtc_loss
        losses["jepa"] = self._compute_jepa(query_output, text_embeds)
        losses["vtm"] = self._compute_vtm(query_output, text_embeds, video_norm, text_norm, epoch)
        if self.combined_loss_fn.w_vtg > 0.0:
            losses["vtg"] = self._compute_vtg(query_output, tok)

        total_loss, log_dict = self.combined_loss_fn(losses)
        return total_loss, log_dict

    # ------------------------------------------------------------------ #
    #  pretrained init                                                     #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_pretrained(cls, cfg):
        """Build pipeline with pretrained Q-Former weights (BLIP-2 init)."""
        pipeline = cls.__new__(cls)
        nn.Module.__init__(pipeline)

        pipeline.cfg = cfg
        query_dim = getattr(cfg.model, "query_dim", 768)
        num_t = getattr(cfg.model, "num_t_queries", 28)
        num_sm = getattr(cfg.model, "num_sm_queries", 4)
        pipeline.num_t = num_t
        pipeline.num_sm = num_sm
        pipeline.total_queries = num_t + num_sm
        pipeline.vtc_pool_queries = getattr(cfg.model, "vtc_pool_queries", "summary")

        # Q-Former with pretrained weights
        pipeline.qformer = SignLanguageVideoQFormer.from_pretrained_weights(cfg)
        pipeline.predictor = JEPAPredictor(cfg)
        pipeline.text_encoder = FrozenTextEncoder(cfg)

        pipeline.vtm_head = nn.Linear(2 * query_dim, 2)
        vtg_lm_name = getattr(cfg.model, "lm_model_name", "google/flan-t5-base")
        pipeline.tokenizer = AutoTokenizer.from_pretrained(vtg_lm_name, use_fast=True)
        pipeline.word_embeddings = nn.Embedding(pipeline.tokenizer.vocab_size, query_dim)
        pipeline.lm_head = nn.Linear(query_dim, pipeline.tokenizer.vocab_size, bias=False)

        vtc_temp = getattr(cfg.stage1.vtc, "temperature", 0.07)
        jepa_type = getattr(cfg.stage1.jepa, "loss_type", "mse")
        pipeline.vtc_loss_fn = VTCLoss(init_temperature=vtc_temp)
        pipeline.vtm_loss_fn = VTMLoss()
        pipeline.vtg_loss_fn = VTGLoss()
        pipeline.jepa_loss_fn = JEPALoss(loss_type=jepa_type)
        pipeline.combined_loss_fn = CombinedStage1Loss(cfg)

        vtm_cfg = cfg.stage1.vtm
        pipeline.hard_neg_miner = HardNegativeMiner(
            num_hard_negatives=getattr(vtm_cfg, "num_hard_negatives", 1),
            num_random_negatives=getattr(vtm_cfg, "num_random_negatives", 1),
            warmup_epochs=getattr(vtm_cfg, "hard_neg_start_epoch", 2),
        )

        return pipeline

    # ------------------------------------------------------------------ #
    #  checkpoint save / load                                              #
    # ------------------------------------------------------------------ #

    def save_checkpoint(self, path: str, epoch: int, optimizer=None):
        """Save trainable state (excludes frozen text encoder)."""
        ckpt = {
            "epoch": epoch,
            "qformer": self.qformer.state_dict(),
            "predictor": self.predictor.state_dict(),
            "vtm_head": self.vtm_head.state_dict(),
            "word_embeddings": self.word_embeddings.state_dict(),
            "lm_head": self.lm_head.state_dict(),
            "vtc_loss_fn": self.vtc_loss_fn.state_dict(),
        }
        if optimizer is not None:
            ckpt["optimizer"] = optimizer.state_dict()
        torch.save(ckpt, path)

    def load_checkpoint(self, path: str):
        """Load trainable state from a Stage-1 checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        self.qformer.load_state_dict(ckpt["qformer"])
        self.predictor.load_state_dict(ckpt["predictor"])
        self.vtm_head.load_state_dict(ckpt["vtm_head"])
        if "word_embeddings" in ckpt:
            self.word_embeddings.load_state_dict(ckpt["word_embeddings"])
        self.lm_head.load_state_dict(ckpt["lm_head"])
        if "vtc_loss_fn" in ckpt:
            self.vtc_loss_fn.load_state_dict(ckpt["vtc_loss_fn"])
        return ckpt.get("epoch", 0)


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2 Pipeline
# ══════════════════════════════════════════════════════════════════════════════

from src.models.projection import ProjectionLayer   # noqa: E402 — after Stage-1 imports
from src.data.tokenizer import LMTokenizer           # noqa: E402


class DoRALinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (DoRA, Liu et al. 2024).

    Replaces a single nn.Linear. Effective weight at forward time:
        W_dora = magnitude * (W0 + scaling * B @ A) / ||W0 + scaling * B @ A||_row
    where magnitude (shape [out, 1]) is a learnable per-row scale initialised
    to the row norms of W0, and B @ A is the standard rank-r LoRA update.

    Unlike PEFT's implementation, this works with PEFT 0.4.0 / torch 2.3 and
    safely handles target patterns that PEFT's endswith() matching would misfire
    on (e.g. "k" hitting "encoder.block").
    """

    def __init__(self, linear: nn.Linear, rank: int, alpha: int, dropout: float = 0.1):
        super().__init__()
        out_f, in_f = linear.weight.shape
        self.register_buffer("base_weight", linear.weight.detach().clone())
        self.bias = linear.bias  # None for T5; kept as-is (frozen if present)
        self.magnitude = nn.Parameter(
            linear.weight.data.float().norm(p=2, dim=1, keepdim=True)
        )
        self.lora_A = nn.Parameter(torch.empty(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        self.scaling = alpha / rank
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute W_eff in float32 for numerical stability, then cast to x.dtype
        W_eff = self.base_weight.float() + self.scaling * (self.lora_B.float() @ self.lora_A.float())
        row_norm = W_eff.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
        W_dora = self.magnitude * (W_eff / row_norm)
        return F.linear(x, W_dora.to(x.dtype), self.bias)


class SignLanguageStage2Pipeline(nn.Module):
    """
    Stage-2 pipeline: Q-Former → Projection → frozen/LoRA mT5 → English text.

    Trainable:  Q-Former (continued from Stage 1), ProjectionLayer,
                LoRA adapters in the LM when use_lora=True.
    Frozen:     mT5 base weights, FrozenTextEncoder (JEPA aux only).

    forward() returns (total_loss, log_dict) so the Stage-2 trainer is
    symmetric with the Stage-1 trainer.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        lm_name = getattr(cfg.model, "lm_model_name", "google/flan-t5-base")
        use_lora = getattr(cfg.model, "lm_use_lora", False)
        use_dora = getattr(cfg.model, "lm_use_dora", False)
        lora_rank = getattr(cfg.model, "lm_lora_rank", 16)
        lora_targets = getattr(cfg.model, "lm_lora_targets", ["q", "v"])
        lora_alpha = getattr(cfg.model, "lm_lora_alpha", 32)
        self.jepa_aux_weight = getattr(cfg.stage2, "jepa_aux_weight", 0.0)

        # Q-Former (trainable, weights loaded from Stage-1 checkpoint later)
        self.qformer = SignLanguageVideoQFormer(cfg)

        # Projection π (trainable, freshly initialised)
        self.projection = ProjectionLayer.from_config(cfg)

        # Language model — AutoModelForSeq2SeqLM handles both T5 and mT5
        from transformers import AutoModelForSeq2SeqLM
        self.lm = AutoModelForSeq2SeqLM.from_pretrained(lm_name)
        self._lora_enabled = use_lora and not use_dora
        self._dora_enabled = use_dora
        if use_dora:
            self.lm = self._apply_dora(self.lm, lora_rank, lora_targets, lora_alpha)
        elif use_lora:
            self.lm = self._apply_lora(self.lm, lora_rank, lora_targets, lora_alpha)
        else:
            for p in self.lm.parameters():
                p.requires_grad = False

        # mT5 tokenizer for decoder targets
        self.lm_tokenizer = LMTokenizer(model_name=lm_name)

        # Optional JEPA auxiliary loss
        if self.jepa_aux_weight > 0.0:
            self.text_encoder = FrozenTextEncoder(cfg)
            self.predictor = JEPAPredictor(cfg)
            jepa_type = getattr(
                getattr(cfg, "stage1", cfg).jepa
                if hasattr(getattr(cfg, "stage1", cfg), "jepa") else cfg,
                "loss_type",
                "mse",
            )
            self.jepa_loss_fn = JEPALoss(loss_type=jepa_type)
        else:
            self.text_encoder = None
            self.predictor = None
            self.jepa_loss_fn = None

    @staticmethod
    def _apply_lora(lm, rank: int, targets: list[str], alpha: int):
        try:
            from peft import get_peft_model, LoraConfig, TaskType  # type: ignore[import-not-found]
        except ImportError:
            raise ImportError("peft is required for LoRA: pip install peft")
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=rank,
            lora_alpha=alpha,
            target_modules=targets,
            lora_dropout=0.1,
            bias="none",
        )
        return get_peft_model(lm, lora_cfg)

    @staticmethod
    def _apply_dora(lm, rank: int, targets: list[str], alpha: int) -> nn.Module:
        """Replace matching Linear layers with DoRALinear; freeze everything else."""
        replaced = 0
        for name, module in list(lm.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            if not any(name.endswith(t) for t in targets):
                continue
            # Navigate to parent and swap the layer
            parts = name.rsplit(".", 1)
            if len(parts) == 1:
                parent, attr = lm, parts[0]
            else:
                parent = lm
                for part in parts[0].split("."):
                    parent = getattr(parent, part)
                attr = parts[1]
            setattr(parent, attr, DoRALinear(module, rank, alpha))
            replaced += 1
        # Freeze all parameters that are not DoRA adapters
        for pname, param in lm.named_parameters():
            is_adapter = any(k in pname for k in ("lora_A", "lora_B", "magnitude"))
            param.requires_grad = is_adapter
        trainable = sum(p.numel() for p in lm.parameters() if p.requires_grad)
        total = sum(p.numel() for p in lm.parameters())
        print(f"DoRA: replaced {replaced} Linear layers | "
              f"trainable {trainable:,} / {total:,} LM params")
        return lm

    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """
        Args:
            batch: from collate_fn — keys: s_v, mask, text
        Returns:
            total_loss: scalar for .backward()
            log_dict:   per-loss float values for logging
        """
        s_v = batch["s_v"]      # [B, N, 1408]
        mask = batch["mask"]    # [B, N] bool
        text = batch["text"]    # list[str]
        device = s_v.device

        # 1. Q-Former: clip sequence → query tokens
        qf_out = self.qformer(s_v, mask)
        query_output = qf_out["query_output"]               # [B, Q, 768]

        # 2. Project queries into LM embedding space
        lm_inputs = self.projection(query_output)           # [B, Q, lm_dim]

        # All Q tokens are valid — no padding in the query sequence
        encoder_attn_mask = torch.ones(
            lm_inputs.size(0), lm_inputs.size(1),
            dtype=torch.long, device=device,
        )

        # 3. Tokenise targets; run mT5 with teacher forcing
        tok = self.lm_tokenizer(text, device)
        lm_out = self.lm(
            inputs_embeds=lm_inputs,
            attention_mask=encoder_attn_mask,
            labels=tok["labels"],
        )
        lm_loss = lm_out.loss
        assert not torch.isnan(lm_loss), "NaN in LM loss"

        total_loss = lm_loss
        log_dict: dict = {"loss_lm": lm_loss.item()}

        # 4. Optional JEPA auxiliary term
        if self.jepa_aux_weight > 0.0:
            text_embeds = self.text_encoder(text)["target_embedding"]
            s_y_hat = self.predictor(query_output)
            jepa_loss = self.jepa_loss_fn(s_y_hat, text_embeds.detach())
            total_loss = lm_loss + self.jepa_aux_weight * jepa_loss
            log_dict["loss_jepa_aux"] = jepa_loss.item()

        log_dict["loss_total"] = total_loss.item()
        return total_loss, log_dict

    # ------------------------------------------------------------------ #
    #  Checkpoint helpers                                                  #
    # ------------------------------------------------------------------ #

    def load_stage1_checkpoint(self, path: str) -> int:
        """Load Q-Former (and predictor if present) from a Stage-1 checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        missing, unexpected = self.qformer.load_state_dict(ckpt["qformer"], strict=False)
        if missing:
            print(f"[Stage2] Q-Former missing keys: {missing}")
        if unexpected:
            print(f"[Stage2] Q-Former unexpected keys: {unexpected}")
        if self.predictor is not None and "predictor" in ckpt:
            self.predictor.load_state_dict(ckpt["predictor"])
        return ckpt.get("epoch", 0)

    def save_checkpoint(self, path: str, epoch: int, optimizer=None):
        """Save trainable Stage-2 state (Q-Former + projection + LoRA adapters)."""
        ckpt = {
            "epoch": epoch,
            "qformer": self.qformer.state_dict(),
            "projection": self.projection.state_dict(),
        }
        if self._lora_enabled:
            ckpt["lm_lora"] = {k: v for k, v in self.lm.state_dict().items() if "lora_" in k}
        if self._dora_enabled:
            dora_keys = ("lora_A", "lora_B", "magnitude")
            ckpt["lm_dora"] = {k: v for k, v in self.lm.state_dict().items()
                               if any(s in k for s in dora_keys)}
        if self.predictor is not None:
            ckpt["predictor"] = self.predictor.state_dict()
        if optimizer is not None:
            ckpt["optimizer"] = optimizer.state_dict()
        torch.save(ckpt, path)

    def load_checkpoint(self, path: str) -> int:
        """Resume from a Stage-2 checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        self.qformer.load_state_dict(ckpt["qformer"])
        self.projection.load_state_dict(ckpt["projection"])
        if "lm_lora" in ckpt and self._lora_enabled:
            self.lm.load_state_dict(ckpt["lm_lora"], strict=False)
        if "lm_dora" in ckpt and self._dora_enabled:
            self.lm.load_state_dict(ckpt["lm_dora"], strict=False)
        if self.predictor is not None and "predictor" in ckpt:
            self.predictor.load_state_dict(ckpt["predictor"])
        return ckpt.get("epoch", 0)

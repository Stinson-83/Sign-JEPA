# src/models/pipeline.py
"""
Stage-1 Pipeline for Indian Sign Language → English translation.

Composes: Q-Former, JEPA Predictor, Frozen Text Encoder, and all Stage-1 losses
(VTC, VTM, VTG, JEPA) into a single nn.Module whose forward() returns a
combined loss and a logging dict.

Input contract (from collate_fn):
    batch = {"s_v": [B, N_max, 1408], "mask": [B, N_max] bool, "text": list[str]}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertTokenizer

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

        # ── sub-modules ─────────────────────────────────────────────
        self.qformer = SignLanguageVideoQFormer(cfg)
        self.predictor = JEPAPredictor(cfg)
        self.text_encoder = FrozenTextEncoder(cfg)

        # ── task heads ──────────────────────────────────────────────
        self.vtm_head = nn.Linear(query_dim, 2)          # binary match head
        self.lm_head = nn.Linear(query_dim, 30522, bias=False)  # BERT vocab

        # ── tokenizer (for VTM / VTG text input to Q-Former) ──────
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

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
        """Mean-pool summary queries → [B, D] for VTC."""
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

    def _compute_vtm(self, s_v, mask, tok, video_norm, text_norm, epoch):
        """Video-Text Matching with hard negatives from VTC similarities."""
        B = s_v.size(0)

        # ── positive pairs ──────────────────────────────────────────
        pos_out = self.qformer(
            s_v, mask,
            text_input_ids=tok["input_ids"],
            text_attention_mask=tok["attention_mask"],
        )
        pos_logits = self.vtm_head(pos_out["query_output"][:, 0, :])  # [B, 2]

        # ── negative pairs (miner handles warmup scheduling) ────────
        neg_info = self.hard_neg_miner.mine(video_norm, text_norm, epoch=epoch)
        neg_video_idx = neg_info["neg_video_idx"]          # [N_neg]
        neg_text_idx = neg_info["neg_text_idx"]            # [N_neg]

        s_v_neg = s_v[neg_video_idx]
        mask_neg = mask[neg_video_idx]
        neg_text_ids = tok["input_ids"][neg_text_idx]
        neg_text_mask = tok["attention_mask"][neg_text_idx]

        neg_out = self.qformer(
            s_v_neg, mask_neg,
            text_input_ids=neg_text_ids,
            text_attention_mask=neg_text_mask,
        )
        neg_logits = self.vtm_head(neg_out["query_output"][:, 0, :])

        # ── combine & compute loss ──────────────────────────────────
        all_logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = neg_info["labels"]                        # [B + N_neg]
        return self.vtm_loss_fn(all_logits, labels)

    def _compute_vtg(self, s_v, mask, tok):
        """Video-grounded Text Generation (teacher-forced LM)."""
        vtg_out = self.qformer(
            s_v, mask,
            text_input_ids=tok["input_ids"],
            text_attention_mask=tok["attention_mask"],
        )
        text_hidden = vtg_out["text_output"]              # [B, L, 768]
        lm_logits = self.lm_head(text_hidden)             # [B, L, V]

        # Labels: input_ids with padding positions set to -100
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
        text_embeds = self.text_encoder(text)["target_embedding"]  # [B, D]
        tok = self.tokenize(text, device)

        qf_vis = self.qformer(s_v, mask)                   # vision-only
        query_output = qf_vis["query_output"]              # [B, Q, 768]

        # ── individual losses ───────────────────────────────────────
        losses = {}
        vtc_loss, video_norm, text_norm = self._compute_vtc(query_output, text_embeds)
        losses["vtc"] = vtc_loss
        losses["jepa"] = self._compute_jepa(query_output, text_embeds)
        losses["vtm"] = self._compute_vtm(s_v, mask, tok, video_norm, text_norm, epoch)
        losses["vtg"] = self._compute_vtg(s_v, mask, tok)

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

        # Q-Former with pretrained weights
        pipeline.qformer = SignLanguageVideoQFormer.from_pretrained_weights(cfg)
        pipeline.predictor = JEPAPredictor(cfg)
        pipeline.text_encoder = FrozenTextEncoder(cfg)

        pipeline.vtm_head = nn.Linear(query_dim, 2)
        pipeline.lm_head = nn.Linear(query_dim, 30522, bias=False)
        pipeline.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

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
        self.lm_head.load_state_dict(ckpt["lm_head"])
        if "vtc_loss_fn" in ckpt:
            self.vtc_loss_fn.load_state_dict(ckpt["vtc_loss_fn"])
        return ckpt.get("epoch", 0)

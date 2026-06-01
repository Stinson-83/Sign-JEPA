import torch
import torch.nn as nn
import logging

from transformers import AutoTokenizer


class FrozenTextEncoder(nn.Module):
    """
    Frozen text encoder (f_T) that produces contextual sentence embeddings as
    JEPA targets.  Uses the full encoder stack (not just the embedding table)
    so targets are context-sensitive rather than bag-of-words.

    Supports any T5 or mT5 model via AutoTokenizer + T5EncoderModel /
    MT5EncoderModel.  The forward pass is always run under torch.no_grad().

    Designed to be bypassed during training when precomputed embeddings are
    available in the batch (see scripts/precompute_text_embeddings.py and
    SignTranslationDataset's text_embed_path parameter).
    """

    def __init__(self, cfg):
        super().__init__()

        self.model_name = getattr(cfg.model, "text_encoder_name", "google/flan-t5-base")
        self.embed_dim = getattr(cfg.model, "text_embed_dim", 768)

        logging.info(f"Loading frozen text encoder: {self.model_name}")

        if "mt5" in self.model_name.lower():
            from transformers import MT5EncoderModel
            self.encoder = MT5EncoderModel.from_pretrained(self.model_name)
        else:
            from transformers import T5EncoderModel
            self.encoder = T5EncoderModel.from_pretrained(self.model_name)

        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        actual_dim = self.encoder.config.d_model
        assert actual_dim == self.embed_dim, (
            f"text_embed_dim mismatch: config says {self.embed_dim}, "
            f"model has {actual_dim}"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)

    # keep frozen through any model.train() calls from the outer loop
    def train(self, mode: bool = True):
        super().train(False)
        return self

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    @torch.no_grad()
    def forward(self, text_list: list[str]) -> dict:
        """
        Args:
            text_list: raw English strings, length B
        Returns:
            {"target_embedding": [B, D]} — mean-pooled contextual representation
        """
        tok = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(self.device)
        attention_mask = tok["attention_mask"].to(self.device)

        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state                       # [B, L, D]

        mask = attention_mask.unsqueeze(-1).float()          # [B, L, 1]
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # [B, D]

        assert not pooled.requires_grad
        return {"target_embedding": pooled}

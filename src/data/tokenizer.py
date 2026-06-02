# src/data/tokenizer.py
"""
Tokenizer wrappers for the two stages of training.

QFormerTokenizer — BERT-based; feeds the Q-Former's text branch (VTM / VTG).
LMTokenizer      — mT5-based;  produces decoder targets for Stage 2.

Both classes expose a single __call__(text_list, device) → dict interface so
the trainers can swap them in without changing surrounding code.
"""
from __future__ import annotations

import torch
from transformers import AutoTokenizer, BertTokenizer


class QFormerTokenizer:
    """
    Wraps bert-base-uncased for the Q-Former's internal text branch.

    Returns input_ids and attention_mask on the requested device.
    Designed to be called inside the training loop (no-grad, fast).
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        max_length: int = 64,
    ):
        self.tok = BertTokenizer.from_pretrained(model_name)
        self.max_length = max_length

    @torch.no_grad()
    def __call__(self, text_list: list[str], device: torch.device) -> dict:
        """
        Args:
            text_list: raw text strings, length B
            device:    target device for the returned tensors
        Returns:
            {"input_ids": [B, L], "attention_mask": [B, L], "token_type_ids": [B, L]}
        """
        assert len(text_list) > 0, "received empty text batch"
        enc = self.tok(
            text_list,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.to(device) for k, v in enc.items()}


class LMTokenizer:
    """
    Wraps the mT5 tokenizer for Stage 2 decoder targets.

    Produces labels with padding positions set to -100 so
    MT5ForConditionalGeneration ignores them in the CE loss.
    """

    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        max_length: int = 64,
    ):
        # use_fast=False avoids SentencePiece→tiktoken conversion failures
        # seen with cached mT5 snapshots (same fix applied to FrozenTextEncoder)
        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.max_length = max_length
        self.pad_token_id = self.tok.pad_token_id

    @torch.no_grad()
    def __call__(self, text_list: list[str], device: torch.device) -> dict:
        """
        Args:
            text_list: target English transcripts, length B
            device:    target device
        Returns:
            {
                "input_ids":      [B, L]  raw token IDs
                "attention_mask": [B, L]  1 = valid token, 0 = padding
                "labels":         [B, L]  input_ids with padding positions → -100
            }
        """
        assert len(text_list) > 0, "received empty text batch"
        enc = self.tok(
            text_list,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


if __name__ == "__main__":
    device = torch.device("cpu")
    texts = ["hello world", "a longer sentence for testing the tokenizer pipeline"]

    print("--- QFormerTokenizer ---")
    q_tok = QFormerTokenizer()
    q_out = q_tok(texts, device)
    assert q_out["input_ids"].shape[0] == 2
    print(f"  input_ids: {tuple(q_out['input_ids'].shape)}")
    print(f"  attn_mask: {tuple(q_out['attention_mask'].shape)}")

    print("\n--- LMTokenizer ---")
    lm_tok = LMTokenizer()
    lm_out = lm_tok(texts, device)
    assert lm_out["labels"].shape == lm_out["input_ids"].shape
    # all padding positions must map to -100
    pad_positions = lm_out["attention_mask"] == 0
    assert (lm_out["labels"][pad_positions] == -100).all(), "padding not masked to -100"
    print(f"  input_ids: {tuple(lm_out['input_ids'].shape)}")
    print(f"  labels:    {tuple(lm_out['labels'].shape)}")
    print("  padding→-100 check passed")

    print("\ntokenizer.py: all checks passed.")

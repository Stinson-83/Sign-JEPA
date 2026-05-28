# src/models/attention_masks.py
"""
Attention mask utilities for the Sign-Language Q-Former pipeline.

The Q-Former operates in three distinct forward modes during Stage 1,
each requiring a different self-attention pattern on the text side:

  1. VTC (vision-only)  — no text tokens, only query self-attention
  2. VTM (bi-directional) — text attends to all other text + all queries
  3. VTG (causal / generative) — text uses causal masking + attends to queries

HuggingFace's Blip2QFormerModel accepts an `attention_mask` argument that
controls which text positions are valid (padding mask), but the causal vs
bidirectional distinction for VTG requires building a custom 2-D
self-attention mask and passing it through the model.

This module provides helper functions that the pipeline calls before each
Q-Former forward pass.

Mask conventions (HuggingFace-compatible):
    0 = MASKED (do not attend)
    1 = VALID  (attend)
"""

import torch


def make_encoder_attention_mask(mask: torch.Tensor) -> torch.Tensor:
    """
    Convert a boolean padding mask from the collate function into the
    integer format expected by Blip2QFormerModel.encoder_attention_mask.

    Args:
        mask: [B, N] bool — True = real clip, False = padding
    Returns:
        [B, N] long — 1 = real clip, 0 = padding
    """
    assert mask.dim() == 2, f"Expected [B, N], got {mask.shape}"
    return mask.long()


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Lower-triangular causal mask for auto-regressive text generation (VTG).

    Args:
        seq_len: number of text tokens L
        device:  target device
    Returns:
        [L, L] long — 1 on and below diagonal, 0 above
    """
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.long, device=device))


def make_vtg_self_attention_mask(
    num_queries: int,
    text_len: int,
    text_padding_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Build the full [B, Q+L, Q+L] self-attention mask for the VTG forward pass.

    Layout of the Q+L sequence:
        positions [0 .. Q-1]     = query tokens
        positions [Q .. Q+L-1]   = text tokens

    Attention rules:
        query → query : full (bi-directional)
        query → text  : blocked (queries don't read text)
        text  → query : full (text can read all queries)
        text  → text  : causal (each text token sees itself + earlier tokens)

    Additionally, padded text positions are masked out everywhere.

    Args:
        num_queries:       Q — total query token count
        text_len:          L — text sequence length (including padding)
        text_padding_mask: [B, L] long — 1 = real token, 0 = padding
    Returns:
        [B, Q+L, Q+L] long — full self-attention mask
    """
    B = text_padding_mask.size(0)
    S = num_queries + text_len  # total sequence length
    device = text_padding_mask.device

    mask = torch.zeros(B, S, S, dtype=torch.long, device=device)

    Q = num_queries
    L = text_len

    # 1. query → query: fully connected (bi-directional)
    mask[:, :Q, :Q] = 1

    # 2. query → text: blocked (queries should not peek at the answer)
    # mask[:, :Q, Q:] stays 0

    # 3. text → query: full (text reads all query tokens)
    mask[:, Q:, :Q] = 1

    # 4. text → text: causal
    causal = make_causal_mask(L, device)  # [L, L]
    mask[:, Q:, Q:] = causal.unsqueeze(0)  # broadcast over batch

    # 5. Zero out columns for padded text tokens (no one can attend TO padding)
    # text_padding_mask: [B, L], expand to column mask for text positions
    pad_col = text_padding_mask.unsqueeze(1)  # [B, 1, L]
    mask[:, :, Q:] = mask[:, :, Q:] * pad_col

    # 6. Zero out rows for padded text tokens (padding attends to nothing)
    pad_row = text_padding_mask.unsqueeze(2)  # [B, L, 1]
    mask[:, Q:, :] = mask[:, Q:, :] * pad_row

    return mask


def make_vtm_self_attention_mask(
    num_queries: int,
    text_len: int,
    text_padding_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Build the full [B, Q+L, Q+L] self-attention mask for the VTM forward pass.

    Same layout as VTG, but text tokens use BI-DIRECTIONAL attention
    (not causal), since VTM is a classification task, not generation.

    Args:
        num_queries:       Q
        text_len:          L
        text_padding_mask: [B, L] long — 1 = valid, 0 = padding
    Returns:
        [B, Q+L, Q+L] long
    """
    B = text_padding_mask.size(0)
    S = num_queries + text_len
    device = text_padding_mask.device

    Q = num_queries
    L = text_len

    mask = torch.zeros(B, S, S, dtype=torch.long, device=device)

    # 1. query → query: full
    mask[:, :Q, :Q] = 1

    # 2. query → text: blocked
    # mask[:, :Q, Q:] stays 0

    # 3. text → query: full
    mask[:, Q:, :Q] = 1

    # 4. text → text: bi-directional (all ones before padding)
    mask[:, Q:, Q:] = 1

    # 5. Zero out columns for padded text
    pad_col = text_padding_mask.unsqueeze(1)  # [B, 1, L]
    mask[:, :, Q:] = mask[:, :, Q:] * pad_col

    # 6. Zero out rows for padded text
    pad_row = text_padding_mask.unsqueeze(2)  # [B, L, 1]
    mask[:, Q:, :] = mask[:, Q:, :] * pad_row

    return mask


# ─────────────────────────── self-test ───────────────────────────

if __name__ == "__main__":
    B, Q, L = 2, 32, 10

    print("--- encoder attention mask ---")
    bool_mask = torch.ones(B, 45, dtype=torch.bool)
    bool_mask[1, 35:] = False
    enc_mask = make_encoder_attention_mask(bool_mask)
    assert enc_mask.dtype == torch.long
    assert enc_mask[0].sum() == 45
    assert enc_mask[1].sum() == 35
    print(f"  shape: {tuple(enc_mask.shape)}, ok")

    print("\n--- causal mask ---")
    cm = make_causal_mask(L, torch.device("cpu"))
    assert cm.shape == (L, L)
    assert cm[0, 1] == 0, "position 0 must not attend to position 1"
    assert cm[L - 1, 0] == 1, "last position must attend to first"
    print(f"  shape: {tuple(cm.shape)}, ok")

    text_pad = torch.ones(B, L, dtype=torch.long)
    text_pad[1, 7:] = 0  # 3 padded tokens in sample 1

    print("\n--- VTG self-attention mask ---")
    vtg = make_vtg_self_attention_mask(Q, L, text_pad)
    assert vtg.shape == (B, Q + L, Q + L)
    # queries don't attend to text
    assert vtg[0, 0, Q] == 0, "query must not attend to text in VTG"
    # text attends to queries
    assert vtg[0, Q, 0] == 1, "text must attend to queries"
    # causal: first text cannot see second text
    assert vtg[0, Q, Q + 1] == 0, "causal: t0 must not see t1"
    # causal: second text can see first
    assert vtg[0, Q + 1, Q] == 1, "causal: t1 must see t0"
    # padding zeroed out
    assert vtg[1, Q + 8, :].sum() == 0, "padded text row must be all zeros"
    print(f"  shape: {tuple(vtg.shape)}, ok")

    print("\n--- VTM self-attention mask ---")
    vtm = make_vtm_self_attention_mask(Q, L, text_pad)
    assert vtm.shape == (B, Q + L, Q + L)
    # bidirectional: first text CAN see second text
    assert vtm[0, Q, Q + 1] == 1, "bidirectional: t0 must see t1"
    # padding still zeroed
    assert vtm[1, Q + 8, :].sum() == 0, "padded text row must be all zeros"
    print(f"  shape: {tuple(vtm.shape)}, ok")

    print("\nAll attention mask checks passed.")

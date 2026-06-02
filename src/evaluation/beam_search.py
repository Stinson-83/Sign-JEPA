# src/evaluation/beam_search.py
"""
Beam-search decoding for Stage-2 translation.

Exposes a single function beam_search_decode() that the Stage-2 trainer and
the evaluation script both call.  All generation hyper-parameters are read
from cfg.stage2.generation so they stay in one place.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def beam_search_decode(
    pipeline,
    batch: dict,
    cfg,
    device: torch.device,
) -> list[str]:
    """
    Generate English translations for a batch using beam search.

    Args:
        pipeline:  SignLanguageStage2Pipeline (must be in eval mode)
        batch:     collate_fn output — keys: s_v, mask (text not required)
        cfg:       merged config namespace with cfg.stage2.generation.*
        device:    target device
    Returns:
        List of decoded strings, length B.
    """
    gen_cfg = cfg.stage2.generation
    beam_width = getattr(gen_cfg, "beam_width", 4)
    length_penalty = getattr(gen_cfg, "length_penalty", 0.6)
    max_new_tokens = getattr(gen_cfg, "max_new_tokens", 64)

    s_v = batch["s_v"].to(device)     # [B, N, 1408]
    mask = batch["mask"].to(device)   # [B, N] bool

    # 1. Q-Former: clip sequence → query tokens
    qf_out = pipeline.qformer(s_v, mask)
    query_output = qf_out["query_output"]          # [B, Q, 768]

    # 2. Project to LM input space
    lm_inputs = pipeline.projection(query_output)  # [B, Q, lm_dim]

    # Encoder attention mask: all Q tokens are valid
    encoder_attn_mask = torch.ones(
        lm_inputs.size(0), lm_inputs.size(1),
        dtype=torch.long, device=device,
    )

    # 3. Generate
    # mT5 was pretrained on span-corruption, so its unconditional prior is to
    # emit <extra_id_N> sentinel tokens after the decoder-start <pad>.  We
    # suppress all 100 extra_id tokens so the model must generate real text.
    # mT5-base vocab_size=250100; extra_id tokens occupy the last 100 slots.
    tok = pipeline.lm_tokenizer.tok
    vocab_size = len(tok)
    bad_words_ids = [[vocab_size - 1 - i] for i in range(100)]

    generate_kwargs = dict(
        inputs_embeds=lm_inputs,
        attention_mask=encoder_attn_mask,
        num_beams=beam_width,
        max_new_tokens=max_new_tokens,
        bad_words_ids=bad_words_ids,
        no_repeat_ngram_size=3,
        repetition_penalty=1.3,
    )
    # length_penalty and early_stopping are ignored in newer transformers when
    # using inputs_embeds; only add them for beam search where they're valid.
    if beam_width > 1:
        generate_kwargs["length_penalty"] = length_penalty

    output_ids = pipeline.lm.generate(**generate_kwargs)

    # 4. Decode token IDs → strings
    decoded = pipeline.lm_tokenizer.tok.batch_decode(
        output_ids, skip_special_tokens=True
    )
    return decoded


if __name__ == "__main__":
    import types
    import torch

    # Minimal smoke-test with fake tensors (no actual model loaded)
    print("beam_search.py: interface check only (no model weights loaded here).")
    print("Run scripts/eval_translation.py for a real decode.")

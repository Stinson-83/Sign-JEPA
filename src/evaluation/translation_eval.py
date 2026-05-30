# src/evaluation/translation_eval.py
"""
Translation evaluation metrics: BLEU-1..4 and chrF.

Uses sacrebleu for corpus-level scoring — the same standard used by
published sign-language translation papers, making results comparable.

Primary function: compute_bleu(hypotheses, references) → dict
"""
from __future__ import annotations


def compute_bleu(
    hypotheses: list[str],
    references: list[str],
    tokenize: str = "13a",
) -> dict[str, float]:
    """
    Compute corpus-level BLEU-1 through BLEU-4 and chrF.

    Args:
        hypotheses: model predictions, one string per sample
        references: ground-truth translations, one string per sample
        tokenize:   sacrebleu tokeniser (default "13a" = Moses-compatible)
    Returns:
        {
            "bleu1": float, "bleu2": float, "bleu3": float, "bleu4": float,
            "chrf":  float
        }
    """
    assert len(hypotheses) == len(references), (
        f"hypotheses ({len(hypotheses)}) and references ({len(references)}) "
        "must have the same length"
    )
    assert len(hypotheses) > 0, "received empty hypothesis list"

    try:
        import sacrebleu
    except ImportError:
        raise ImportError("sacrebleu is required: pip install sacrebleu")

    # sacrebleu expects references as list-of-lists (one list per reference set)
    refs = [references]

    results = {}
    for n in (1, 2, 3, 4):
        bleu = sacrebleu.corpus_bleu(
            hypotheses,
            refs,
            max_ngram_order=n,
            tokenize=tokenize,
        )
        results[f"bleu{n}"] = bleu.score

    chrf = sacrebleu.corpus_chrf(hypotheses, refs)
    results["chrf"] = chrf.score

    return results


def compute_bleu_from_files(
    hypothesis_file: str,
    reference_file: str,
) -> dict[str, float]:
    """
    Convenience wrapper that reads hypotheses and references from text files
    (one sentence per line).
    """
    with open(hypothesis_file) as f:
        hypotheses = [line.strip() for line in f if line.strip()]
    with open(reference_file) as f:
        references = [line.strip() for line in f if line.strip()]
    return compute_bleu(hypotheses, references)


if __name__ == "__main__":
    hyps = [
        "a man is signing hello",
        "the boy plays football",
        "she thanks the teacher",
    ]
    refs = [
        "a man signs hello and welcome",
        "the boy is playing football in the field",
        "she is expressing gratitude to her teacher",
    ]

    metrics = compute_bleu(hyps, refs)
    print("BLEU scores:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.2f}")

    # sanity: perfect predictions should score 100
    perfect = compute_bleu(refs, refs)
    assert perfect["bleu4"] == 100.0, f"perfect BLEU4 should be 100, got {perfect['bleu4']}"
    print("Perfect-prediction check passed.")

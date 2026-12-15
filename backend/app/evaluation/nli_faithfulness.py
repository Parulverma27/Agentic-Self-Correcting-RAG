"""
Phase 2: Pretrained NLI Faithfulness Verifier (DeBERTa-v3).
Replaces the unvalidated lexical token-overlap heuristic with sentence-level
Natural Language Inference (NLI) entailment scoring using a local Hugging Face
cross-encoder (`cross-encoder/nli-deberta-v3-small` by default).
"""
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.evaluation.hard_eval import is_abstention
from app.utils import logger

_nli_model: Any = None
_entailment_idx: int = 1
_contradiction_idx: int = 0


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _get_nli_model():
    global _nli_model, _entailment_idx, _contradiction_idx
    if _nli_model is not None:
        return _nli_model
    from sentence_transformers import CrossEncoder

    logger.info("Loading pretrained NLI model: %s", settings.NLI_MODEL)
    model = CrossEncoder(settings.NLI_MODEL)
    id2label = getattr(getattr(model, "model", None), "config", None)
    id2label = getattr(id2label, "id2label", None) or {0: "contradiction", 1: "entailment", 2: "neutral"}

    for idx, lbl in id2label.items():
        low = str(lbl).lower()
        if "entail" in low:
            _entailment_idx = int(idx)
        elif "contra" in low:
            _contradiction_idx = int(idx)

    _nli_model = model
    return _nli_model


def split_answer_sentences(answer: str) -> List[str]:
    """Splits a generated answer into non-trivial claim sentences, stripping citation brackets."""
    cleaned = re.sub(r"\[Chunk\s+\d+\]|\[[a-zA-Z0-9_-]+\]", "", answer or "").strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) >= 8]
    return sents if sents else ([cleaned] if cleaned else [])


def compute_nli_faithfulness(
    answer: str,
    used_chunk_texts: List[str],
    max_premise_chars: int = 2400,
) -> Tuple[float, Dict[str, Any]]:
    """
    Computes NLI-based factual faithfulness of `answer` against `used_chunk_texts`.
    - Returns (1.0, {"reason": "abstention"}) for explicit abstentions.
    - Returns (0.0, {"reason": "no_context"}) if answer makes a claim with 0 chunks.
    - Otherwise scores each sentence in `answer` as hypothesis against the concatenated
      evidence premise using DeBERTa NLI, returning:
        score = mean(P(entailment)) across claim sentences,
        details = per-sentence entailment & contradiction probabilities.
    """
    if is_abstention(answer):
        return 1.0, {"reason": "explicit_abstention", "sentences": []}
    if not used_chunk_texts:
        return 0.0, {"reason": "no_context_chunks", "sentences": []}

    premise = " ".join(c.strip() for c in used_chunk_texts if c.strip())[:max_premise_chars]
    sentences = split_answer_sentences(answer)
    if not sentences:
        return 1.0, {"reason": "empty_claims", "sentences": []}

    model = _get_nli_model()
    pairs = [(premise, s) for s in sentences]
    raw_logits = model.predict(pairs)

    sent_details: List[Dict[str, Any]] = []
    entail_probs: List[float] = []
    max_contra = 0.0

    for sent, logits in zip(sentences, raw_logits):
        probs = _softmax([float(x) for x in logits])
        p_ent = probs[_entailment_idx]
        p_con = probs[_contradiction_idx]
        entail_probs.append(p_ent)
        max_contra = max(max_contra, p_con)
        sent_details.append({
            "sentence": sent[:160],
            "p_entailment": round(p_ent, 4),
            "p_contradiction": round(p_con, 4),
        })

    mean_ent = sum(entail_probs) / len(entail_probs)
    min_ent = min(entail_probs)
    return round(mean_ent, 4), {
        "model": settings.NLI_MODEL,
        "mean_entailment": round(mean_ent, 4),
        "min_entailment": round(min_ent, 4),
        "max_contradiction": round(max_contra, 4),
        "sentences": sent_details,
    }

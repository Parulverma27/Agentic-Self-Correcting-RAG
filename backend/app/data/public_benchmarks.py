"""
Phase 1: Public Benchmark Data Pipeline (Zero Synthetic Data).
Loads real public datasets from Hugging Face `datasets` with deterministic seeds
and strict dev / test separation:

1. Domain `hotpotqa_public` (from `hotpotqa/hotpot_qa`, config='distractor', split='validation'):
   - 300 real multi-hop answerable questions (50 dev / 250 test) with gold supporting
     Wikipedia paragraphs + real hard distractor paragraphs indexed in FAISS.
   - 50 real retrieval-unanswerable questions (10 dev / 40 test): real HotpotQA questions
     whose gold supporting paragraphs are withheld from the corpus while their real
     topic-matched distractor paragraphs remain indexed.

2. Domain `legal_public` (from `presencesw/contractnli`, splits='dev' & 'test'):
   - Real NDA contract clauses indexed as chunks (~1,000-1,800 unique real clauses).
   - 300 real legal verification questions (50 dev / 250 test) framed directly from
     ContractNLI hypotheses, spanning Entailment ("Yes"), Contradiction ("No"), and
     Neutral / NotMentioned (real unanswerable -> correct behavior = abstain).
"""
import hashlib
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

from app.schemas import DocumentChunk
from app.vector_store import vector_store

CACHE_DIR = os.path.join(os.path.dirname(__file__), "public_cache")
SEED = 20261209


def _stable_id(prefix: str, text: str) -> str:
    h = hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{h}"


def build_hotpotqa_public(
    n_dev_ans: int = 50,
    n_test_ans: int = 250,
    n_dev_unans: int = 10,
    n_test_unans: int = 40,
    seed: int = SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Builds real Wikipedia chunk corpus + real HotpotQA dev/test queries."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    total_needed = n_dev_ans + n_test_ans + n_dev_unans + n_test_unans
    indices = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    # Filter to clean examples with >=2 distinct supporting titles present in context
    selected = []
    for idx in indices:
        row = ds[idx]
        titles = row["context"]["title"]
        sf_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
        if len(sf_titles) >= 2 and all(t in titles for t in sf_titles) and row["answer"].strip():
            selected.append(row)
        if len(selected) >= total_needed:
            break

    ans_rows = selected[: n_dev_ans + n_test_ans]
    unans_rows = selected[n_dev_ans + n_test_ans : total_needed]

    # Collect withheld titles from unanswerable rows (avoid withholding any title needed by answerable rows)
    needed_gold_titles = set()
    for row in ans_rows:
        needed_gold_titles.update(row["supporting_facts"]["title"])

    chunks_by_id: Dict[str, Dict[str, Any]] = {}
    queries: List[Dict[str, Any]] = []

    def _add_paragraph(title: str, sentences: List[str], source_tag: str) -> str:
        text = f"{title}: " + " ".join(s.strip() for s in sentences if s.strip())
        cid = _stable_id("pub_hp", title)
        if cid not in chunks_by_id:
            chunks_by_id[cid] = {
                "chunk_id": cid,
                "domain": "hotpotqa",
                "text": text,
                "metadata": {"title": title, "source": source_tag},
            }
        return cid

    # 1. Index all paragraphs (gold + real distractors) for answerable queries
    for i, row in enumerate(ans_rows):
        split = "dev" if i < n_dev_ans else "test"
        sf_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
        req_ids: List[str] = []
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            cid = _add_paragraph(title, sents, "HotpotQA-Wikipedia")
            if title in sf_titles and cid not in req_ids:
                req_ids.append(cid)
        queries.append({
            "query_id": f"pub_hp_{split}_{i:04d}",
            "source_id": row["id"],
            "domain": "hotpotqa",
            "category": row.get("type", "multi_hop") or "multi_hop",
            "level": row.get("level", "hard"),
            "split": split,
            "query": row["question"].strip(),
            "required_chunk_ids": req_ids,
            "is_unanswerable": False,
            "ground_truth_answer": row["answer"].strip(),
        })

    # 2. Add real retrieval-unanswerable queries: keep real distractors, withhold gold paragraphs
    unans_added = 0
    for j, row in enumerate(unans_rows):
        sf_titles = set(row["supporting_facts"]["title"])
        # Skip if any gold title is already indexed for an answerable query
        if sf_titles & needed_gold_titles:
            continue
        split = "dev" if unans_added < n_dev_unans else "test"
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            if title not in sf_titles:
                _add_paragraph(title, sents, "HotpotQA-Wikipedia-Distractor")
        queries.append({
            "query_id": f"pub_hp_unans_{split}_{unans_added:04d}",
            "source_id": row["id"],
            "domain": "hotpotqa",
            "category": "unanswerable",
            "level": row.get("level", "hard"),
            "split": split,
            "query": row["question"].strip(),
            "required_chunk_ids": [],
            "is_unanswerable": True,
            "ground_truth_answer": "UNANSWERABLE",
        })
        unans_added += 1
        if unans_added >= n_dev_unans + n_test_unans:
            break

    return list(chunks_by_id.values()), queries


def build_contractnli_public(
    n_dev: int = 60,
    n_test: int = 240,
    seed: int = SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Builds real legal NDA chunk corpus + ContractNLI dev/test verification queries.
    Uses official ContractNLI `dev` split for dev queries and official `test` split
    for test queries (zero document/query leakage across splits).
    """
    from datasets import load_dataset

    ds_dev = load_dataset("presencesw/contractnli", split="dev")
    ds_test = load_dataset("presencesw/contractnli", split="test")

    chunks_by_id: Dict[str, Dict[str, Any]] = {}
    queries: List[Dict[str, Any]] = []

    def _index_and_sample(ds_split, split_name: str, target_n: int, rng_seed: int):
        # Index all unique real NDA clauses from this split
        for row in ds_split:
            clause = (row["sentence1"] or "").strip()
            if len(clause) < 40:
                continue
            cid = _stable_id("pub_leg", clause)
            if cid not in chunks_by_id:
                chunks_by_id[cid] = {
                    "chunk_id": cid,
                    "domain": "legal",
                    "text": clause,
                    "metadata": {"source": f"ContractNLI-{split_name}"},
                }

        # Stratified sample across entailment / contradiction / neutral (unanswerable)
        by_lbl: Dict[str, List[Dict[str, Any]]] = {"entailment": [], "contradiction": [], "neutral": []}
        for row in ds_split:
            lbl = (row.get("gold_label") or "").strip().lower()
            clause = (row["sentence1"] or "").strip()
            hyp = (row["sentence2"] or "").strip()
            if lbl in by_lbl and len(clause) >= 40 and hyp:
                by_lbl[lbl].append(row)

        rng = random.Random(rng_seed)
        per_lbl = target_n // 3
        sampled: List[Dict[str, Any]] = []
        for lbl in ("entailment", "contradiction", "neutral"):
            pool = list(by_lbl[lbl])
            rng.shuffle(pool)
            sampled.extend(pool[:per_lbl])

        # Fill any remainder from entailment/neutral
        rem = target_n - len(sampled)
        if rem > 0:
            extra = by_lbl["entailment"][per_lbl : per_lbl + rem]
            sampled.extend(extra)

        for idx, row in enumerate(sampled):
            clause = row["sentence1"].strip()
            hyp = row["sentence2"].strip()
            lbl = row["gold_label"].strip().lower()
            cid = _stable_id("pub_leg", clause)
            is_unans = (lbl == "neutral")
            # Frame as a concrete legal contract question grounded in the NDA clause
            snippet_hint = " ".join(clause.split()[:12]).rstrip(",.;:")
            q_text = (
                f"According to the NDA clause beginning \"{snippet_hint}...\", "
                f"does the agreement establish that: {hyp}"
            )
            gt = "UNANSWERABLE" if is_unans else (
                f"Yes, the contract entails that {hyp}" if lbl == "entailment"
                else f"No, the contract contradicts that {hyp}"
            )
            queries.append({
                "query_id": f"pub_leg_{split_name}_{idx:04d}",
                "domain": "legal",
                "category": "unanswerable" if is_unans else lbl,
                "split": split_name,
                "query": q_text,
                "hypothesis": hyp,
                "required_chunk_ids": [] if is_unans else [cid],
                "is_unanswerable": is_unans,
                "ground_truth_answer": gt,
                "gold_nli_label": lbl,
            })

    _index_and_sample(ds_dev, "dev", n_dev, seed + 1)
    _index_and_sample(ds_test, "test", n_test, seed + 2)
    return list(chunks_by_id.values()), queries


def ensure_public_benchmarks_cached(force: bool = False) -> Dict[str, Any]:
    """Downloads/builds and caches public HotpotQA + ContractNLI corpora & splits."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    manifest_path = os.path.join(CACHE_DIR, "manifest.json")
    hp_c_path = os.path.join(CACHE_DIR, "hotpotqa_public_corpus.json")
    hp_q_path = os.path.join(CACHE_DIR, "hotpotqa_public_queries.json")
    leg_c_path = os.path.join(CACHE_DIR, "legal_public_corpus.json")
    leg_q_path = os.path.join(CACHE_DIR, "legal_public_queries.json")

    if not force and all(os.path.exists(p) for p in (manifest_path, hp_c_path, hp_q_path, leg_c_path, leg_q_path)):
        return json.load(open(manifest_path, encoding="utf-8"))

    hp_chunks, hp_queries = build_hotpotqa_public()
    leg_chunks, leg_queries = build_contractnli_public()

    json.dump(hp_chunks, open(hp_c_path, "w", encoding="utf-8"))
    json.dump(hp_queries, open(hp_q_path, "w", encoding="utf-8"), indent=2)
    json.dump(leg_chunks, open(leg_c_path, "w", encoding="utf-8"))
    json.dump(leg_queries, open(leg_q_path, "w", encoding="utf-8"), indent=2)

    manifest = {
        "seed": SEED,
        "hotpotqa": {
            "source": "hotpotqa/hotpot_qa (distractor, validation)",
            "num_chunks": len(hp_chunks),
            "num_dev": sum(1 for q in hp_queries if q["split"] == "dev"),
            "num_test": sum(1 for q in hp_queries if q["split"] == "test"),
            "num_unanswerable": sum(1 for q in hp_queries if q["is_unanswerable"]),
        },
        "legal": {
            "source": "presencesw/contractnli (dev & test)",
            "num_chunks": len(leg_chunks),
            "num_dev": sum(1 for q in leg_queries if q["split"] == "dev"),
            "num_test": sum(1 for q in leg_queries if q["split"] == "test"),
            "num_unanswerable": sum(1 for q in leg_queries if q["is_unanswerable"]),
        },
    }
    json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=2)
    return manifest


def load_public_corpora(domains: Optional[List[str]] = None) -> Dict[str, int]:
    """Loads cached public HotpotQA and/or ContractNLI corpora into vector_store."""
    ensure_public_benchmarks_cached(force=False)
    domains = domains or ["hotpotqa", "legal"]
    counts: Dict[str, int] = {}

    if "hotpotqa" in domains:
        raw = json.load(open(os.path.join(CACHE_DIR, "hotpotqa_public_corpus.json"), encoding="utf-8"))
        vector_store.clear_domain("hotpotqa")
        vector_store.add_chunks([DocumentChunk(**c) for c in raw])
        counts["hotpotqa"] = len(raw)

    if "legal" in domains:
        raw = json.load(open(os.path.join(CACHE_DIR, "legal_public_corpus.json"), encoding="utf-8"))
        vector_store.clear_domain("legal")
        vector_store.add_chunks([DocumentChunk(**c) for c in raw])
        counts["legal"] = len(raw)

    return counts


def load_public_queries(
    domain: Optional[str] = None,
    split: Optional[str] = "test",
) -> List[Dict[str, Any]]:
    """Loads public benchmark queries filtered by optional domain ('hotpotqa'|'legal') and split ('dev'|'test')."""
    ensure_public_benchmarks_cached(force=False)
    queries: List[Dict[str, Any]] = []
    if domain in (None, "hotpotqa"):
        queries.extend(json.load(open(os.path.join(CACHE_DIR, "hotpotqa_public_queries.json"), encoding="utf-8")))
    if domain in (None, "legal"):
        queries.extend(json.load(open(os.path.join(CACHE_DIR, "legal_public_queries.json"), encoding="utf-8")))
    if split is not None:
        queries = [q for q in queries if q["split"] == split]
    return queries


if __name__ == "__main__":
    m = ensure_public_benchmarks_cached(force=True)
    print(json.dumps(m, indent=2))

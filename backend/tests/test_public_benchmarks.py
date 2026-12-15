import json
import os
from app.data.public_benchmarks import (
    CACHE_DIR,
    ensure_public_benchmarks_cached,
    load_public_queries,
)


def test_public_benchmarks_manifest_and_split_hygiene():
    manifest = ensure_public_benchmarks_cached(force=False)
    assert manifest["hotpotqa"]["num_chunks"] >= 2000
    assert manifest["hotpotqa"]["num_dev"] >= 50
    assert manifest["hotpotqa"]["num_test"] >= 250
    assert manifest["legal"]["num_chunks"] >= 500
    assert manifest["legal"]["num_dev"] >= 50
    assert manifest["legal"]["num_test"] >= 200

    # Strict dev / test zero-overlap verification
    for dom in ("hotpotqa", "legal"):
        dev_q = load_public_queries(domain=dom, split="dev")
        test_q = load_public_queries(domain=dom, split="test")
        dev_ids = {q["query_id"] for q in dev_q}
        test_ids = {q["query_id"] for q in test_q}
        assert len(dev_ids & test_ids) == 0

        # Verify all required_chunk_ids exist in the public corpus
        corpus_file = f"{dom}_public_corpus.json"
        corpus = json.load(open(os.path.join(CACHE_DIR, corpus_file), encoding="utf-8"))
        corpus_ids = {c["chunk_id"] for c in corpus}
        for q in dev_q + test_q:
            if q["is_unanswerable"]:
                assert q["required_chunk_ids"] == []
            else:
                assert len(q["required_chunk_ids"]) >= 1
                for rid in q["required_chunk_ids"]:
                    assert rid in corpus_ids, f"Missing chunk {rid} in {dom} public corpus"

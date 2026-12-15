import os
import tempfile
from app.data.doc_parser import chunk_pages_recursive, extract_pages_from_bytes
from app.storage.workspace_store import WorkspaceStore


def test_page_aware_chunking_and_sqlite_persistence():
    text = (
        "Section 1.1 Overview\n"
        + ("This contract establishes strict confidentiality rules for proprietary data. " * 25)
        + "\n\nSection 2.1 Liability Cap\n"
        + ("Aggregate liability shall not exceed twelve months of subscription fees paid. " * 25)
    )
    pages = extract_pages_from_bytes("master_agreement.txt", text.encode("utf-8"))
    assert len(pages) == 1
    chunks = chunk_pages_recursive("master_agreement.txt", "ws_test", pages, chunk_words=100, overlap_words=20)
    assert len(chunks) >= 3
    assert all(c.metadata["page"] == 1 for c in chunks)
    assert all(c.metadata["filename"] == "master_agreement.txt" for c in chunks)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test_ws.db")
        store = WorkspaceStore(db_path=db_path)
        meta = store.save_document("ws_test", "master_agreement.txt", chunks, page_count=1, size_bytes=len(text))
        assert meta["chunk_count"] == len(chunks)

        # Reload store from disk to verify persistence
        store2 = WorkspaceStore(db_path=db_path)
        docs = store2.list_documents("ws_test")
        assert len(docs) == 1
        loaded = store2.load_workspace_chunks("ws_test")
        assert len(loaded) == len(chunks)

        # Log history & feedback
        hid = store2.log_query("ws_test", "What is the cap?", "cross_encoder", "12 months fees.", 59.7, 0, False, 0.91)
        assert hid >= 1
        assert len(store2.get_history(10, "ws_test")) == 1
        fb = store2.save_feedback("What is the cap?", "12 months fees.", "cross_encoder", "up", "Accurate", hid)
        assert fb["rating"] == "up"

        # Delete document
        ws = store2.delete_document(meta["doc_id"])
        assert ws == "ws_test"
        assert store2.list_documents("ws_test") == []

from fastapi.testclient import TestClient
from app.main import app


def test_workspace_upload_stream_history_and_feedback():
    with TestClient(app) as client:
        # 1. Reject disallowed file extension
        bad = client.post(
            "/api/workspaces/upload",
            files={"file": ("malware.exe", b"binary", "application/octet-stream")},
            data={"workspace": "ws_api_test"},
        )
        assert bad.status_code == 400

        # 2. Upload valid TXT document
        sample_doc = (
            "Section 4.1 Confidentiality\n"
            "All confidential trade secrets must be protected for five (5) years after contract termination.\n\n"
            "Section 4.2 Governing Law\n"
            "This agreement is governed exclusively by the laws of the State of Delaware."
        ).encode("utf-8")
        up = client.post(
            "/api/workspaces/upload",
            files={"file": ("nda_test.txt", sample_doc, "text/plain")},
            data={"workspace": "ws_api_test"},
        )
        assert up.status_code == 200
        doc_id = up.json()["document"]["doc_id"]
        assert up.json()["workspace_total_chunks"] >= 1

        # 3. Verify document is listed
        listed = client.get("/api/workspaces/documents", params={"workspace": "ws_api_test"})
        assert listed.status_code == 200
        assert any(d["doc_id"] == doc_id for d in listed.json()["documents"])

        # 4. Stream answer via SSE
        stream_resp = client.post(
            "/api/crag/query/stream",
            json={
                "query": "How long must confidential trade secrets be protected?",
                "domain": "ws_api_test",
                "strategy": "cross_encoder",
                "top_k": 3,
                "include_nli": False,
            },
        )
        assert stream_resp.status_code == 200
        body = stream_resp.text
        assert "event: stage" in body
        assert "event: token" in body
        assert "event: done" in body

        # 5. History & Feedback
        hist = client.get("/api/history", params={"workspace": "ws_api_test"})
        assert hist.status_code == 200
        assert len(hist.json()["history"]) >= 1
        hid = hist.json()["history"][0]["id"]

        fb = client.post(
            "/api/feedback",
            json={
                "query": "How long must confidential trade secrets be protected?",
                "answer": "Five (5) years.",
                "strategy": "cross_encoder",
                "rating": "up",
                "reason": "Exact citation",
                "history_id": hid,
            },
        )
        assert fb.status_code == 200
        assert fb.json()["rating"] == "up"

        # 6. Clean up uploaded document
        deleted = client.delete(f"/api/workspaces/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["status"] == "deleted"

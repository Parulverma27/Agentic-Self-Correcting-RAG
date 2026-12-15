"""
Hugging Face Spaces (Gradio SDK) entrypoint for RAGLab FastAPI backend.

Mounts a lightweight Gradio status page at `/` (satisfying HF Spaces health checks)
while exposing all FastAPI `/api/*` endpoints on port 7860 for the Vercel frontend.
"""
import os
import uvicorn
import gradio as gr

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", "/tmp/hf_cache")

from app.main import app as fastapi_app  # noqa: E402

try:
    import spaces

    @spaces.GPU
    def _zerogpu_probe(prompt: str) -> str:
        return f"RAGLab API online ({prompt or 'ok'})"
except Exception:
    def _zerogpu_probe(prompt: str) -> str:
        return f"RAGLab API online ({prompt or 'ok'})"


with gr.Blocks(title="RAGLab Corrective RAG API") as status_ui:
    gr.Markdown(
        """
        # RAGLab Corrective RAG Backend API
        This Hugging Face Space hosts the live **FastAPI + FAISS + Cross-Encoder + Groq** backend for RAGLab.

        - **Health Check:** `/api/health`
        - **Interactive API Docs:** `/docs`
        - **Frontend App:** [agentic-self-correcting-rag.vercel.app](https://agentic-self-correcting-rag.vercel.app)
        """
    )
    with gr.Row():
        probe_in = gr.Textbox(value="health", label="Status Probe", visible=False)
        probe_out = gr.Textbox(label="Status", visible=False)
        probe_btn = gr.Button("Check Backend Status")
        probe_btn.click(fn=_zerogpu_probe, inputs=probe_in, outputs=probe_out)

app = gr.mount_gradio_app(fastapi_app, status_ui, path="/")

if __name__ == "__main__":
    # HF Spaces (including ZeroGPU) routes traffic to 7860; do not read PORT
    # because ZeroGPU's internal proxy may already bind PORT (e.g. 7861).
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)

from __future__ import annotations

import os
import re

import httpx
import streamlit as st

st.set_page_config(page_title="MiniRAG", page_icon="🔎", layout="wide")


def _api_base_url() -> str:
    try:
        secret_url = st.secrets.get("API_BASE_URL", "")
    except Exception:
        secret_url = ""
    return (os.getenv("API_BASE_URL") or secret_url or "http://localhost:8000").rstrip("/")


API_BASE = _api_base_url()


def _fetch_health() -> dict | None:
    try:
        resp = httpx.get(f"{API_BASE}/health", timeout=5.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def _render_answer_with_badges(answer: str) -> str:
    return re.sub(r"\[(\d+)\]", r"**[\1]**", answer)


st.title("MiniRAG")
st.caption("Paste or upload text → Qdrant Cloud (MMR) → Cohere Rerank → Grounded Gemini Answer with Citations")

health = _fetch_health()
with st.sidebar:
    st.subheader("Backend Status")
    st.code(API_BASE, language=None)
    if health is None:
        st.warning("Backend unreachable. Start FastAPI or check `API_BASE_URL`.")
    elif health.get("configured"):
        st.success("Connected & configured")
    else:
        missing = ", ".join(health.get("missing_env", []))
        st.warning(f"Connected, missing env: {missing}")

    if health and "config" in health:
        cfg = health["config"]
        st.subheader("Pipeline Config")
        st.markdown(
            f"- **Collection:** `{cfg['collection']}` ({cfg['embedding_dim']}d, cosine)\n"
            f"- **Embeddings:** `{cfg['embedding_model']}`\n"
            f"- **Chunking:** `{cfg['chunk_size_tokens']}` tokens, `{int(cfg['chunk_overlap_ratio'] * 100)}%` overlap\n"
            f"- **Retriever:** top-`{cfg['retrieval_top_k']}` → MMR `{cfg['mmr_top_k']}` (λ=`{cfg['mmr_lambda']}`)\n"
            f"- **Reranker:** `{cfg['rerank_model']}` → top-`{cfg['rerank_top_n']}`\n"
            f"- **LLM:** `{cfg['llm_model']}`"
        )

left, right = st.columns([1, 1.2], gap="large")

with left:
    st.subheader("1. Ingest Knowledge")
    title = st.text_input("Document title", value="Notes", max_chars=200)
    source = st.text_input("Source label", value="pasted-text", max_chars=200)

    uploaded = st.file_uploader("Optional: upload .txt, .md, or .csv", type=["txt", "md", "csv"])
    uploaded_text = ""
    if uploaded is not None:
        try:
            uploaded_text = uploaded.read().decode("utf-8")
            if title == "Notes":
                title = uploaded.name
            if source == "pasted-text":
                source = uploaded.name
        except UnicodeDecodeError:
            st.error("Could not decode uploaded file as UTF-8.")

    text_input = st.text_area(
        "Paste text to index",
        value=uploaded_text,
        height=260,
        placeholder="Paste documentation, notes, articles, or policies here...",
    )

    if st.button("Index Text", type="primary", use_container_width=True):
        if not text_input.strip():
            st.error("Please paste or upload non-empty text.")
        else:
            with st.spinner("Chunking, embedding, and upserting to Qdrant..."):
                try:
                    resp = httpx.post(
                        f"{API_BASE}/ingest",
                        json={"text": text_input, "source": source, "title": title},
                        timeout=90.0,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(
                            f"Indexed **{data['upserted']}** chunk(s) from `{data['source']}` "
                            f"in **{data['timing_ms']} ms** "
                            f"(est. `{data['usage']['embed_tokens']}` tokens, "
                            f"`${data['usage']['estimated_cost_usd']:.6f}`)."
                        )
                    else:
                        err = resp.json().get("error", f"HTTP {resp.status_code}")
                        st.error(f"Ingest failed: {err}")
                except Exception as exc:
                    st.error(f"Request failed: {exc}")

with right:
    st.subheader("2. Ask a Question")
    if "query_text" not in st.session_state:
        st.session_state.query_text = ""

    query = st.text_input(
        "Your query",
        value=st.session_state.query_text,
        placeholder="Ask something grounded in the indexed text...",
    )

    c1, c2, c3 = st.columns(3)
    if c1.button("Summarize key points", use_container_width=True):
        st.session_state.query_text = "What are the key points in the document?"
        st.rerun()
    if c2.button("Architecture details", use_container_width=True):
        st.session_state.query_text = "What architecture or components are described?"
        st.rerun()
    if c3.button("Limits & tradeoffs", use_container_width=True):
        st.session_state.query_text = "What limitations or tradeoffs are mentioned?"
        st.rerun()

    if st.button("Ask", type="primary", use_container_width=True):
        if not query.strip():
            st.error("Please enter a query.")
        else:
            with st.spinner("Retrieving, reranking, and generating grounded answer..."):
                try:
                    resp = httpx.post(f"{API_BASE}/query", json={"query": query}, timeout=90.0)
                    if resp.status_code != 200:
                        err = resp.json().get("error", f"HTTP {resp.status_code}")
                        st.error(f"Query failed: {err}")
                    else:
                        st.session_state.last_result = resp.json()
                except Exception as exc:
                    st.error(f"Request failed: {exc}")

    result = st.session_state.get("last_result")
    if result:
        st.markdown("### Answer")
        if result["no_answer"]:
            st.info(result["answer"])
        else:
            st.markdown(_render_answer_with_badges(result["answer"]))

        timing = result["timing"]
        usage = result["usage"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Latency", f"{timing['total_ms']:.0f} ms")
        m2.metric("Retrieved → Reranked", f"{result['retrieved_count']} → {len(result['reranked_chunks'])}")
        m3.metric("Est. Tokens", f"{usage['embed_tokens'] + usage['input_tokens'] + usage['output_tokens']}")
        m4.metric("Est. Cost", f"${usage['estimated_cost_usd']:.6f}")

        if result["citations"]:
            st.markdown("#### Citations")
            for cit in result["citations"]:
                with st.expander(
                    f"[{cit['index']}] {cit['title']} — {cit['source']} (chunk {cit['position'] + 1}, score {cit['score']})"
                ):
                    st.write(cit["snippet"])

        with st.expander("Pipeline timing & reranked trace"):
            st.write(
                f"Embed: `{timing['embed_ms']} ms` · Retrieve: `{timing['retrieve_ms']} ms` · "
                f"MMR: `{timing['mmr_ms']} ms` · Rerank: `{timing['rerank_ms']} ms` · "
                f"LLM: `{timing['llm_ms']} ms`"
            )
            for idx, ch in enumerate(result["reranked_chunks"], start=1):
                st.caption(
                    f"#{idx} `{ch['title']}` (chunk {ch['position'] + 1}/{ch['total_chunks']}) "
                    f"— vector: `{ch['vector_score']:.4f}`, rerank: `{ch['rerank_score']}`"
                )

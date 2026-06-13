"""
ui.py
-----
Minimal Streamlit frontend for the RAG Documentation Assistant.

Run:
    streamlit run ui.py
"""

import uuid

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="RAG Docs Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Technical Documentation Assistant")
st.caption("Powered by LangGraph • ChromaDB • Groq")

# Sidebar
with st.sidebar:
    st.header("📋 Indexed Documents")
    if st.button("Refresh"):
        st.rerun()

    try:
        r = requests.get(f"{API_BASE}/documents", timeout=5)
        data = r.json()
        st.metric("Sources", data["total_sources"])
        st.metric("Chunks", data["total_chunks"])
        for src in data["sources"]:
            st.markdown(f"- `{src}`")
    except Exception:
        st.warning("API not reachable – start the server with `uvicorn app.main:app`")

    st.divider()
    st.header("📥 Ingest New Document")
    url_input = st.text_input("Paste a URL")
    if st.button("Ingest URL") and url_input:
        with st.spinner("Ingesting..."):
            try:
                r = requests.post(
                    f"{API_BASE}/ingest",
                    data={"url": url_input},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    timeout=60,
                )
                result = r.json()
                st.success(f"Ingested {result.get('total_chunks', '?')} chunks!")
                st.rerun()
            except Exception as e:
                st.error(str(e))

#  Session state 
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_query_id" not in st.session_state:
    st.session_state.last_query_id = None

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("Sources"):
                for c in msg["citations"]:
                    st.markdown(f"- `{c}`")
        if msg.get("meta"):
            with st.expander("Pipeline details"):
                st.json(msg["meta"])

# Input 
if prompt := st.chat_input("Ask a question about the documentation..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(
                    f"{API_BASE}/query",
                    json={"question": prompt, "session_id": st.session_state.session_id},
                    timeout=60,
                )
                data = r.json()
                answer = data.get("answer", "No answer returned.")
                citations = data.get("citations", [])
                meta = {
                    "rewritten_query": data.get("rewritten_query"),
                    "retry_count": data.get("retry_count"),
                    "fallback_used": data.get("fallback_used"),
                    "hallucination_check": data.get("hallucination_check"),
                }
                st.session_state.last_query_id = data.get("query_id")
            except Exception as e:
                answer = f"Error: {e}"
                citations = []
                meta = {}

        st.markdown(answer)
        if citations:
            with st.expander("Sources"):
                for c in citations:
                    st.markdown(f"- `{c}`")
        if meta:
            with st.expander("Pipeline details"):
                st.json(meta)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "citations": citations, "meta": meta}
    )

# Feedback 
if st.session_state.last_query_id and st.session_state.messages:
    last_answer = [m for m in st.session_state.messages if m["role"] == "assistant"]
    if last_answer:
        st.divider()
        col1, col2 = st.columns([1, 8])
        with col1:
            if st.button("👍"):
                requests.post(
                    f"{API_BASE}/feedback",
                    json={"query_id": st.session_state.last_query_id, "rating": "up"},
                )
                st.toast("Thanks!")
        with col2:
            if st.button("👎"):
                requests.post(
                    f"{API_BASE}/feedback",
                    json={"query_id": st.session_state.last_query_id, "rating": "down"},
                )
                st.toast("Noted!")

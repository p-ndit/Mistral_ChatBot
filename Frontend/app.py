import streamlit as st
import requests

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 RAG Chatbot — Mistral")

# ── Session state init ────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []   # [{role, content}, ...]
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
# ─────────────────────────────────────────────────────────────

# ── Sidebar: file upload ──────────────────────────────────────
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT files",
        type=["pdf", "docx", "doc", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files and st.button("📥 Index Documents", use_container_width=True):
        with st.spinner("Indexing..."):
            try:
                files_payload = [
                    ("files", (f.name, f.getvalue(), f.type))
                    for f in uploaded_files
                ]
                res = requests.post("http://localhost:8000/ingest", files=files_payload)
                if res.status_code == 200:
                    st.session_state.indexed = True
                    st.session_state.indexed_files = [f.name for f in uploaded_files]
                    st.success(f"✅ Indexed {len(uploaded_files)} file(s)!")
                else:
                    st.error(f"❌ Error {res.status_code}: {res.text}")
            except requests.exceptions.ConnectionError:
                st.error("❌ Backend not running!\n`uvicorn main:app --reload`")

    # Show indexed files
    if st.session_state.indexed_files:
        st.markdown("---")
        st.markdown("**Indexed files:**")
        for fname in st.session_state.indexed_files:
            st.markdown(f"- 📄 `{fname}`")

    # Clear chat button
    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
# ─────────────────────────────────────────────────────────────

# ── Chat area ─────────────────────────────────────────────────
if not st.session_state.indexed:
    st.info("👈 Upload and index a document from the sidebar to start chatting.")
else:
    # Render all messages from session array
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if user_input := st.chat_input("Ask something about your document..."):
        # Add user message to session array
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Get answer from backend
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    res = requests.post(
                        "http://localhost:8000/ask",
                        json={"text": user_input}
                    )
                    if res.status_code == 200:
                        answer = res.json()["answer"]
                        st.markdown(answer)
                        # Add assistant message to session array
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer}
                        )
                    else:
                        st.error(f"❌ Error {res.status_code}: {res.text}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ Backend not running!")
# ─────────────────────────────────────────────────────────────
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os
import tempfile
import sqlite3
from datetime import datetime

from ingest import get_embedding_model, get_collection, add_document_to_knowledge_base, add_url_to_knowledge_base

# Load API key
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Cache the embedding model and collection connection
@st.cache_resource
def load_embedding_model():
    return get_embedding_model()

embed_model = load_embedding_model()

def load_collection():
    return get_collection()

# Set up feedback database
def init_feedback_db():
    conn = sqlite3.connect("feedback.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            answer TEXT,
            rating TEXT,
            submitted_at TEXT
        )
    """)
    conn.commit()
    conn.close()

init_feedback_db()

def save_feedback(question, answer, rating):
    conn = sqlite3.connect("feedback.db")
    c = conn.cursor()
    c.execute(
        "INSERT INTO feedback (question, answer, rating, submitted_at) VALUES (?, ?, ?, ?)",
        (question, answer, rating, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()

st.set_page_config(page_title="Knowledge Assistant", page_icon="📚", layout="wide")
st.title("📚 Knowledge Assistant")
st.caption("Upload documents or add websites, then ask questions grounded in their content.")

# Sidebar: upload documents + add websites
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, PPTX, or TXT files",
        type=["pdf", "docx", "pptx", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("Process Uploaded Files"):
            collection = load_collection()
            for uploaded_file in uploaded_files:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    suffix = os.path.splitext(uploaded_file.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    try:
                        num_chunks = add_document_to_knowledge_base(tmp_path, uploaded_file.name)
                        st.success(f"✅ {uploaded_file.name} — {num_chunks} chunks added")
                    except Exception as e:
                        st.error(f"❌ Failed to process {uploaded_file.name}: {e}")
                    finally:
                        os.remove(tmp_path)

    st.divider()
    st.header("🌐 Add a Website")
    url_input = st.text_input("Paste a URL", placeholder="https://example.com/page")
    if st.button("Add Website"):
        if url_input:
            with st.spinner(f"Fetching {url_input}..."):
                try:
                    num_chunks = add_url_to_knowledge_base(url_input)
                    st.success(f"✅ {url_input} — {num_chunks} chunks added")
                except Exception as e:
                    st.error(f"❌ Failed to fetch {url_input}: {e}")
        else:
            st.warning("Please paste a URL first.")

    st.divider()
    st.header("📖 Knowledge Base")
    try:
        collection = load_collection()
        count = collection.count()
        st.write(f"**{count}** chunks stored")

        if count > 0:
            all_data = collection.get()
            sources = set()
            for meta in all_data.get("metadatas", []):
                if meta and "source" in meta:
                    sources.add(meta["source"])
            if sources:
                st.write("**Sources:**")
                for s in sorted(sources):
                    st.write(f"- {s}")
    except Exception:
        st.write("No documents yet.")

    st.divider()
    st.header("📊 Feedback Stats")
    try:
        conn = sqlite3.connect("feedback.db")
        c = conn.cursor()
        c.execute("SELECT rating, COUNT(*) FROM feedback GROUP BY rating")
        rows = c.fetchall()
        conn.close()

        stats = {r: n for r, n in rows}
        total = sum(stats.values())
        if total > 0:
            positive = stats.get("up", 0)
            st.write(f"**{positive}/{total}** rated helpful ({positive/total*100:.0f}%)")
        else:
            st.write("No feedback yet.")
    except Exception:
        st.write("No feedback yet.")

# Main chat area
if "messages" not in st.session_state:
    st.session_state.messages = []

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📎 Sources"):
                for s in msg["sources"]:
                    st.write(f"- {s}")

        # Show feedback buttons only for assistant messages
        if msg["role"] == "assistant":
            feedback_key = f"feedback_{idx}"
            if feedback_key not in st.session_state:
                st.session_state[feedback_key] = None

            if st.session_state[feedback_key] is None:
                col_up, col_down, col_rest = st.columns([0.06, 0.06, 0.88])
                with col_up:
                    if st.button("👍", key=f"up_{idx}"):
                        save_feedback(msg.get("question", ""), msg["content"], "up")
                        st.session_state[feedback_key] = "up"
                        st.rerun()
                with col_down:
                    if st.button("👎", key=f"down_{idx}"):
                        save_feedback(msg.get("question", ""), msg["content"], "down")
                        st.session_state[feedback_key] = "down"
                        st.rerun()
            else:
                if st.session_state[feedback_key] == "up":
                    st.caption("👍 Thanks for the feedback!")
                else:
                    st.caption("👎 Thanks — we'll aim to improve.")

def retrieve_context(question, n_results=3):
    collection = load_collection()
    if collection.count() == 0:
        return [], []
    question_embedding = embed_model.encode([question]).tolist()
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(n_results, collection.count())
    )
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    return docs, metas

def get_answer(question, context_chunks, chat_history):
    context_text = "\n\n".join(context_chunks)

    history_text = ""
    for turn in chat_history[-4:]:
        role = "Student" if turn["role"] == "user" else "Assistant"
        history_text += f"{role}: {turn['content']}\n"

    prompt = f"""You are a helpful knowledge assistant. Answer the question using ONLY the information provided below.
If the answer isn't in the information provided, say you don't have that information.

RECENT CONVERSATION:
{history_text}

RELEVANT INFORMATION:
{context_text}

QUESTION: {question}

ANSWER:"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content

# Inline upload — clip icon toggles a compact file picker right above the chat input
if "show_uploader" not in st.session_state:
    st.session_state.show_uploader = False

col1, col2 = st.columns([0.06, 0.94])
with col1:
    if st.button("📎", help="Attach documents"):
        st.session_state.show_uploader = not st.session_state.show_uploader

if st.session_state.show_uploader:
    inline_files = st.file_uploader(
        "Upload PDF, DOCX, PPTX, or TXT",
        type=["pdf", "docx", "pptx", "txt"],
        accept_multiple_files=True,
        key="inline_uploader",
        label_visibility="collapsed"
    )
    if inline_files:
        if st.button("Add to Knowledge Base", key="inline_process_btn"):
            collection = load_collection()
            for uploaded_file in inline_files:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    suffix = os.path.splitext(uploaded_file.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name
                    try:
                        num_chunks = add_document_to_knowledge_base(tmp_path, uploaded_file.name)
                        st.success(f"✅ {uploaded_file.name} — {num_chunks} chunks added")
                    except Exception as e:
                        st.error(f"❌ Failed to process {uploaded_file.name}: {e}")
                    finally:
                        os.remove(tmp_path)
            st.session_state.show_uploader = False
            st.rerun()

user_question = st.chat_input("Ask a question about your uploaded documents...")

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            docs, metas = retrieve_context(user_question)

            if not docs:
                answer = "I don't have any documents to search yet. Please upload a file or add a website first using the 📎 button or the sidebar."
                sources = []
            else:
                answer = get_answer(user_question, docs, st.session_state.messages)
                sources = list(set(m.get("source", "Unknown") for m in metas))

            st.write(answer)
            if sources:
                with st.expander("📎 Sources"):
                    for s in sources:
                        st.write(f"- {s}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "question": user_question
    })
    st.rerun()
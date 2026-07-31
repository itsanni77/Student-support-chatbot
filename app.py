import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

# Load the API key from .env
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Load the embedding model (same one used in ingest.py)
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_embedding_model()

# Build the vector database automatically on startup
@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="student_faq")

    # Only rebuild if empty (avoids re-embedding on every local restart)
    if collection.count() == 0:
        with open("data.txt", "r", encoding="utf-8") as f:
            text = f.read()
        raw_chunks = text.split("\n\n")
        chunks = [chunk.strip() for chunk in raw_chunks if chunk.strip()]

        embeddings = embed_model.encode(chunks).tolist()
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[f"chunk_{i}" for i in range(len(chunks))]
        )
    return collection

collection = load_collection()

# Page setup
st.set_page_config(page_title="Student Support Chatbot", page_icon="🎓")
st.title("🎓 Student Support Chatbot")
st.caption("Ask me anything about the college — courses, fees, placements, contact info, etc.")

# Keep chat history across reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Function: retrieve relevant chunks for a question
def retrieve_context(question, n_results=3):
    question_embedding = embed_model.encode([question]).tolist()
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=n_results
    )
    return results["documents"][0]

# Function: ask Groq using retrieved context
def get_answer(question, context_chunks):
    context_text = "\n\n".join(context_chunks)

    prompt = f"""You are a helpful student support assistant for a college.
Answer the student's question using ONLY the information provided below.
If the answer isn't in the information provided, say you don't have that information and suggest they contact the college directly.

COLLEGE INFORMATION:
{context_text}

STUDENT QUESTION: {question}

ANSWER:"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content

# Chat input box
user_question = st.chat_input("Type your question here...")

if user_question:
    # Show user's message
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    # Get relevant context and generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            context = retrieve_context(user_question)
            answer = get_answer(user_question, context)
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
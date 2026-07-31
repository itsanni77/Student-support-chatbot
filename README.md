# 🎓 AI Student Support Chatbot

A RAG-based (Retrieval-Augmented Generation) chatbot that answers student questions using real college information — courses, admissions, contact details, and placements — instead of relying on a generic AI's guesses.

## What it does

Students ask questions in natural language (e.g. "What courses does GCET offer?"), and the chatbot:
1. Searches a local knowledge base for the most relevant information
2. Passes that information to an LLM to generate a grounded, accurate answer
3. Responds conversationally in a chat interface — and honestly says "I don't know" if the answer isn't in its knowledge base, instead of making things up

## Tech Stack

- **Python**
- **Streamlit** — chat interface
- **ChromaDB** — local vector database for storing embeddings
- **Sentence-Transformers** (`all-MiniLM-L6-v2`) — converts text into embeddings for semantic search
- **Groq API** (Llama 3.1 8B) — generates natural language answers

## How it works (RAG Pipeline)

1. `ingest.py` reads `data.txt`, splits it into chunks, converts each chunk into an embedding, and stores them in ChromaDB
2. `app.py` runs the chatbot: it embeds the user's question, retrieves the most relevant chunks from ChromaDB, and sends them + the question to the Groq LLM to generate an answer
3. The knowledge base can be expanded anytime by simply adding more text to `data.txt` and re-running `ingest.py` — no model retraining needed

## Running Locally

```bash
# 1. Clone the repo
git clone https://github.com/itsanni77/Student-support-chatbot.git
cd Student-support-chatbot

# 2. Create a virtual environment and activate it
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install streamlit groq chromadb python-dotenv sentence-transformers pypdf

# 4. Add your Groq API key
# Create a .env file with:
# GROQ_API_KEY=your_key_here

# 5. Build the knowledge base
python ingest.py

# 6. Run the chatbot
streamlit run app.py
```

## Future Improvements

- Add more data sources (fees, hostel info, academic calendar)
- Support PDF/document uploads for dynamic knowledge base updates
- Add conversation memory for multi-turn context
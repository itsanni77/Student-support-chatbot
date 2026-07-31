from sentence_transformers import SentenceTransformer
import chromadb

# Load the model that converts text into embeddings (numbers representing meaning)
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Read the data file
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Split the text into chunks based on blank lines (each section becomes one chunk)
raw_chunks = text.split("\n\n")
chunks = [chunk.strip() for chunk in raw_chunks if chunk.strip()]

print(f"Found {len(chunks)} chunks of text.")

# Set up a local ChromaDB (vector database) that saves to disk
client = chromadb.PersistentClient(path="./chroma_db")

# Use get_or_create so re-running this script is always safe
collection = client.get_or_create_collection(name="student_faq")

# Clear out any old data before adding fresh data
existing = collection.get()
if existing["ids"]:
    collection.delete(ids=existing["ids"])

# Convert each chunk into an embedding and store it
print("Creating embeddings and storing them...")
embeddings = model.encode(chunks).tolist()

collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print("Done! Your knowledge base is ready in ./chroma_db")
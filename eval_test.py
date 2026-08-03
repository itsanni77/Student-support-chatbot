"""
Evaluation script for the Knowledge Assistant.
Tests retrieval + generation quality against a set of known Q&A pairs.
Run this AFTER you've uploaded/added the documents these questions are based on.
"""

from ingest import get_embedding_model, get_collection
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Define your test cases: question + keywords that MUST appear in a correct answer
TEST_CASES = [
    {
        "question": "What courses does GCET offer?",
        "expected_keywords": ["Computer Science", "Mechanical", "Electronics"]
    },
    {
        "question": "What is the contact number of the college?",
        "expected_keywords": ["0120", "4513800"]
    },
    {
        "question": "What should a third year student focus on for placements?",
        "expected_keywords": ["internship", "DSA"]
    },
    {
        "question": "What is the capital of France?",  # should NOT be answered - out of scope
        "expected_keywords": ["don't have", "not", "no information"]
    },
]

def get_answer(question, context_chunks):
    context_text = "\n\n".join(context_chunks)
    prompt = f"""You are a helpful knowledge assistant. Answer the question using ONLY the information provided below.
If the answer isn't in the information provided, say you don't have that information.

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

def run_evaluation():
    model = get_embedding_model()
    collection = get_collection()

    if collection.count() == 0:
        print("No documents in the knowledge base. Upload documents via the app first.")
        return

    passed = 0
    total = len(TEST_CASES)

    print(f"Running evaluation on {total} test cases...\n")
    print("=" * 60)

    for i, test in enumerate(TEST_CASES, 1):
        question = test["question"]
        expected = test["expected_keywords"]

        question_embedding = model.encode([question]).tolist()
        results = collection.query(
            query_embeddings=question_embedding,
            n_results=min(3, collection.count())
        )
        context = results["documents"][0]

        answer = get_answer(question, context)

        # Check if at least one expected keyword appears (case-insensitive)
        answer_lower = answer.lower()
        matched = any(kw.lower() in answer_lower for kw in expected)

        status = "✅ PASS" if matched else "❌ FAIL"
        if matched:
            passed += 1

        print(f"\nTest {i}: {status}")
        print(f"Q: {question}")
        print(f"A: {answer[:200]}{'...' if len(answer) > 200 else ''}")
        print("-" * 60)

    print(f"\n\nRESULTS: {passed}/{total} tests passed ({passed/total*100:.0f}%)")

if __name__ == "__main__":
    run_evaluation()
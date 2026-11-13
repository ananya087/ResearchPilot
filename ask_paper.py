
import json
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

# Load page-aware chunks and embeddings
with open("embeddings.json", "r", encoding="utf-8") as file:
    data = json.load(file)

chunks = data["chunks"]
embeddings = np.array(data["embeddings"])

# Load the embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Ask a question
question = input("Ask a question about your research paper: ")

# Embed the question
query_embedding = embedding_model.encode([question])[0]

# Calculate cosine similarity
scores = (
    embeddings @ query_embedding
    / (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(query_embedding)
        + 1e-10
    )
)

# Retrieve the 3 most relevant chunks
top_indices = np.argsort(scores)[::-1][:3]

context = "\n\n".join(
    f"[PDF page {chunks[index]['page']}]\n{chunks[index]['text']}"
    for index in top_indices
)

# Generate an answer using retrieved passages
prompt = f"""
You are ResearchPilot, a research paper assistant.

Answer the question using only the supplied context.
If the context does not contain the answer, say so.
Do not invent facts.
Cite the supplied PDF page numbers in your answer, like [Page 2].

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

response = ollama.chat(
    model="llama3.2:3b",
    messages=[{"role": "user", "content": prompt}]
)

print("\nResearchPilot's answer:\n")
print(response["message"]["content"])

print("\nRetrieved sources:\n")

for rank, index in enumerate(top_indices, start=1):
    chunk = chunks[index]
    print(
        f"\n[Source {rank}] PDF page {chunk['page']} "
        f"| Similarity: {scores[index]:.3f}"
    )
    print(chunk["text"][:500])
    print("-" * 50)

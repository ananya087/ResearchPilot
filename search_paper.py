
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# Load saved chunks and embeddings
with open("embeddings.json", "r", encoding="utf-8") as file:
    data = json.load(file)

chunks = data["chunks"]
embeddings = np.array(data["embeddings"])

# Load the same embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Ask a question about the research paper
question = input("Ask a question about the paper: ")

# Convert the question into an embedding
question_embedding = model.encode([question])[0]

# Calculate cosine similarity
scores = (
    embeddings @ question_embedding
    / (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(question_embedding)
        + 1e-10
    )
)

# Find the 3 most relevant chunks
top_indices = np.argsort(scores)[::-1][:3]

print("\nMost relevant passages:\n")

for rank, index in enumerate(top_indices, start=1):
    print(f"\n--- Result {rank} | Similarity: {scores[index]:.3f} ---")
    print(chunks[index][:1200])

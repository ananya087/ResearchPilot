
import json
from sentence_transformers import SentenceTransformer

# Load chunks with their PDF page numbers
with open("chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract text from each chunk
texts = [chunk["text"] for chunk in chunks]

# Generate embeddings
embeddings = model.encode(texts, show_progress_bar=True)

# Save text, page numbers, and embeddings together
data = {
    "chunks": chunks,
    "embeddings": embeddings.tolist()
}

with open("embeddings.json", "w", encoding="utf-8") as file:
    json.dump(data, file)

print("\nEmbedding generation complete!")
print("Total chunks:", len(chunks))
print("Embedding dimensions:", embeddings.shape[1])
print("Saved to embeddings.json")

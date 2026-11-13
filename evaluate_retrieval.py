
import json
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

# --------------------------------------------------
# 1. Load saved chunks and embeddings
# --------------------------------------------------

with open("embeddings.json", "r", encoding="utf-8") as file:
    data = json.load(file)

raw_chunks = data["chunks"]
embeddings = np.asarray(data["embeddings"], dtype=np.float32)

# Preserve page numbers and extract text separately
chunks = [
    {
        "page": chunk["page"],
        "text": chunk["text"]
    }
    for chunk in raw_chunks
]

if len(chunks) != len(embeddings):
    raise ValueError(
        f"Mismatch: {len(chunks)} chunks but "
        f"{len(embeddings)} embeddings."
    )

# --------------------------------------------------
# 2. Load models on CPU
# --------------------------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)

print("Loading CrossEncoder reranker...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)

# --------------------------------------------------
# 3. Evaluation questions
# --------------------------------------------------

questions = [
    "What are the main contributions of this paper?",
    "What methods are used in large-scale machine learning?",
    "What are the key challenges of large-scale machine learning?",
    "What datasets are discussed in the paper?",
    "What evaluation metrics are mentioned?",
    "What are the limitations of the approaches discussed?",
    "What role does distributed computing play?",
    "How does the paper discuss scalability?",
    "What future research directions are identified?",
    "What conclusions does the paper present?"
]

# --------------------------------------------------
# 4. Semantic search using cosine similarity
# --------------------------------------------------

def cosine_search(question, top_k=5):
    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )[0]

    denominator = (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(query_embedding)
        + 1e-10
    )

    scores = (embeddings @ query_embedding) / denominator

    top_k = min(top_k, len(chunks))
    indices = np.argsort(scores)[::-1][:top_k]

    return [
        (int(index), float(scores[index]))
        for index in indices
    ]

# --------------------------------------------------
# 5. Rerank candidate chunks using CrossEncoder
# --------------------------------------------------

def rerank_results(question, candidates, top_k=5):
    if not candidates:
        return []

    pairs = [
        (question, chunks[index]["text"])
        for index, _ in candidates
    ]

    scores = reranker.predict(pairs)

    ranked_results = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        (index, float(score))
        for ((index, _), score) in ranked_results[:top_k]
    ]

# --------------------------------------------------
# 6. Run comparison and save results
# --------------------------------------------------

output_path = "retrieval_evaluation.txt"

with open(output_path, "w", encoding="utf-8") as output:

    output.write("RESEARCHPILOT RETRIEVAL EVALUATION\n")
    output.write("=" * 70 + "\n")

    for number, question in enumerate(questions, start=1):

        print(f"Evaluating question {number}/{len(questions)}...")

        # Retrieve up to 20 candidates for reranking
        candidates = cosine_search(question, top_k=20)

        # Method A: top 5 from semantic search
        semantic_top5 = candidates[:5]

        # Method B: rerank the same candidate set
        reranked_top5 = rerank_results(
            question,
            candidates,
            top_k=5
        )

        output.write("\n" + "=" * 70 + "\n")
        output.write(f"Question {number}: {question}\n")

        # Semantic search results
        output.write("\nSEMANTIC SEARCH — TOP 5\n")

        for rank, (index, score) in enumerate(
            semantic_top5, start=1
        ):
            output.write(
                f"\n{rank}. Page {chunks[index]['page']} | "
                f"Cosine similarity: {score:.4f}\n"
            )
            output.write(chunks[index]["text"][:700] + "\n")

        # Reranked results
        output.write("\nSEMANTIC SEARCH + CROSSENCODER — TOP 5\n")

        for rank, (index, score) in enumerate(
            reranked_top5, start=1
        ):
            output.write(
                f"\n{rank}. Page {chunks[index]['page']} | "
                f"Reranker score: {score:.4f}\n"
            )
            output.write(chunks[index]["text"][:700] + "\n")

print("\nEvaluation finished.")
print(f"Results saved to: {output_path}")
print("Open the output file to compare the retrieved passages.")

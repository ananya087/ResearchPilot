
import hashlib
from io import BytesIO

import numpy as np
import ollama
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, CrossEncoder


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ResearchPilot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 ResearchPilot")
st.subheader("AI Research Paper Assistant")

st.write(
    "Upload a research paper, ask questions, and explore "
    "the passages supporting each answer."
)


# --------------------------------------------------
# 2. LOAD MODELS ON CPU
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )


@st.cache_resource
def load_reranker():
    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu"
    )


# --------------------------------------------------
# 3. EXTRACT AND CHUNK PDF TEXT
# --------------------------------------------------

def extract_pdf_chunks(pdf_bytes, chunk_size=1000, overlap=200):
    reader = PdfReader(BytesIO(pdf_bytes))
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = " ".join((page.extract_text() or "").split())

        if not page_text:
            continue

        start = 0

        while start < len(page_text):
            end = min(start + chunk_size, len(page_text))
            chunk_text = page_text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "page": page_number,
                    "text": chunk_text
                })

            if end >= len(page_text):
                break

            start = end - overlap

    return chunks


# --------------------------------------------------
# 4. UPLOAD AND PROCESS PDF
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a research paper (PDF)",
    type=["pdf"]
)

if uploaded_file is None:
    st.info("Upload a PDF to start asking questions.")
    st.stop()

pdf_bytes = uploaded_file.getvalue()
pdf_key = hashlib.sha256(pdf_bytes).hexdigest()

if st.session_state.get("processed_pdf_key") != pdf_key:
    with st.spinner("Reading PDF and creating embeddings..."):
        try:
            chunks = extract_pdf_chunks(pdf_bytes)

            if not chunks:
                st.error(
                    "No readable text was found. "
                    "This PDF may be scanned or image-based."
                )
                st.stop()

            embedding_model = load_embedding_model()
            texts = [chunk["text"] for chunk in chunks]

            embeddings = embedding_model.encode(
                texts,
                show_progress_bar=False,
                device="cpu",
                convert_to_numpy=True
            )

            st.session_state["processed_pdf_key"] = pdf_key
            st.session_state["chunks"] = chunks
            st.session_state["embeddings"] = np.asarray(
                embeddings,
                dtype=np.float32
            )

        except Exception as error:
            st.error(f"PDF processing failed: {error}")
            st.stop()

chunks = st.session_state["chunks"]
embeddings = st.session_state["embeddings"]


# --------------------------------------------------
# 5. PAPER OVERVIEW
# --------------------------------------------------

try:
    total_pages = len(PdfReader(BytesIO(pdf_bytes)).pages)
except Exception as error:
    st.error(f"Could not read PDF page information: {error}")
    st.stop()

st.success("PDF processed successfully!")

st.markdown("### 📄 Paper Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("PDF Pages", total_pages)

with col2:
    st.metric("Text Chunks", len(chunks))

with col3:
    st.metric("Embedding Dimensions", embeddings.shape[1])

st.caption(f"Uploaded file: {uploaded_file.name}")
st.caption("Embedding model: all-MiniLM-L6-v2")
st.caption("Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2")
st.caption("Answer model: llama3.2:3b")


# --------------------------------------------------
# 6. QUESTION AND RETRIEVAL SETTINGS
# --------------------------------------------------

st.markdown("### 💬 Ask Your Question")

question = st.text_input(
    "Ask a question about this paper",
    placeholder="What are the main contributions of this paper?"
)

num_sources = st.slider(
    "Number of source passages",
    min_value=3,
    max_value=10,
    value=5
)


# --------------------------------------------------
# 7. RETRIEVE, RERANK, AND GENERATE ANSWER
# --------------------------------------------------

if st.button("Generate Answer", type="primary"):

    if not question.strip():
        st.warning("Please enter a question first.")

    else:
        try:
            # Step 1: Retrieve candidate passages.
            with st.spinner("Finding relevant passages..."):
                embedding_model = load_embedding_model()

                query_embedding = embedding_model.encode(
                    [question],
                    show_progress_bar=False,
                    device="cpu",
                    convert_to_numpy=True
                )[0]

                denominator = (
                    np.linalg.norm(embeddings, axis=1)
                    * np.linalg.norm(query_embedding)
                    + 1e-10
                )

                similarities = (
                    embeddings @ query_embedding
                ) / denominator

                # Retrieve a wider set before reranking.
                candidate_count = min(
                    len(chunks),
                    max(20, num_sources * 4)
                )

                candidate_indices = np.argsort(
                    similarities
                )[::-1][:candidate_count]

            # Step 2: Rerank candidates against the question.
            with st.spinner("Reranking passages for relevance..."):
                reranker = load_reranker()

                pairs = [
                    (question, chunks[index]["text"])
                    for index in candidate_indices
                ]

                rerank_scores = reranker.predict(
                    pairs,
                    show_progress_bar=False
                )

                ranked_candidates = sorted(
                    zip(candidate_indices, rerank_scores),
                    key=lambda item: float(item[1]),
                    reverse=True
                )

                selected = ranked_candidates[:num_sources]

                top_indices = np.array(
                    [int(index) for index, score in selected]
                )

                selected_rerank_scores = [
                    float(score) for index, score in selected
                ]

            # Step 3: Prepare context for the LLM.
            context = "\n\n".join(
                f"[PDF page {chunks[index]['page']}]\n"
                f"{chunks[index]['text']}"
                for index in top_indices
            )

            prompt = f"""
You are ResearchPilot, an AI research paper assistant.

Answer the user's question using only the provided passages.
Explain the relevant findings clearly and accurately.
Do not invent facts or add unsupported information.
If the passages do not contain enough evidence, say so.
Cite supporting page numbers using [Page N].
Distinguish the paper's explicit claims from your own inference.
Use a numbered list when it improves clarity.

RETRIEVED PASSAGES:
{context}

QUESTION:
{question}

ANSWER:
"""

            # Step 4: Generate the answer.
            with st.spinner("Generating answer with Llama 3.2..."):
                response = ollama.chat(
                    model="llama3.2:3b",
                    messages=[
                        {"role": "user", "content": prompt}
                    ]
                )

                answer = response["message"]["content"]

            # Step 5: Display the answer.
            st.markdown("## 📝 Answer")
            st.write(answer)

            # Step 6: Display the reranked sources.
            st.markdown("## 📚 Retrieved Sources")
            st.caption(
                "Passages are ranked using cross-encoder relevance scores. "
                "These scores are ranking values, not probabilities."
            )

            source_text = []

            for rank, index in enumerate(top_indices, start=1):
                chunk = chunks[index]
                rerank_score = selected_rerank_scores[rank - 1]

                source_text.append(
                    f"Source {rank} — PDF page {chunk['page']}\n"
                    f"Cosine similarity: {similarities[index]:.3f}\n"
                    f"Reranker score: {rerank_score:.3f}\n"
                    f"{chunk['text']}"
                )

                with st.expander(
                    f"Source {rank} — PDF page {chunk['page']} "
                    f"(reranker score: {rerank_score:.3f})"
                ):
                    st.caption(
                        f"Cosine similarity: {similarities[index]:.3f}"
                    )
                    st.write(chunk["text"])

            # Step 7: Download answer and sources.
            download_content = (
                "ResearchPilot — AI Research Paper Assistant\n\n"
                f"PDF: {uploaded_file.name}\n\n"
                f"Question:\n{question}\n\n"
                f"Answer:\n{answer}\n\n"
                "Retrieved Sources:\n\n"
                + "\n\n".join(source_text)
            )

            st.download_button(
                label="📥 Download Answer and Sources",
                data=download_content,
                file_name="researchpilot_answer.txt",
                mime="text/plain"
            )

        except Exception as error:
            st.error(f"Could not generate an answer: {error}")
            st.info(
                "If the reranker fails to load, check your internet "
                "connection. Also verify that Ollama is running and "
                "llama3.2:3b is available."
            )

# ResearchPilot

**ResearchPilot** is an AI-powered research paper assistant that lets you upload a PDF, ask questions about its content, and inspect the passages retrieved to support each answer.

## Features

- Upload a research paper in PDF format.
- Extract text from the PDF and split it into overlapping chunks while retaining page numbers.
- Generate text embeddings with the `all-MiniLM-L6-v2` Sentence Transformer model.
- Retrieve relevant passages using cosine similarity.
- Rerank candidate passages with a CrossEncoder model.
- Generate answers using **Llama 3.2 (3B)** through Ollama, based on the retrieved passages.
- View the retrieved passages, their PDF page numbers, and ranking scores.
- Download an answer together with its retrieved sources.

## How it works

1. **PDF processing:** PyPDF extracts text from each page. The application divides the text into chunks of approximately 1,000 characters with a 200-character overlap.
2. **Embeddings:** Sentence Transformers converts each chunk into a numerical vector.
3. **Semantic retrieval:** The user's question is embedded with the same model. Cosine similarity identifies a wider set of relevant candidate passages.
4. **Reranking:** A CrossEncoder compares the question with the candidate passages and reorders them by relevance.
5. **Answer generation:** The top passages are added to a prompt and sent to Llama 3.2 through Ollama.
6. **Sources:** The application displays the answer and the retrieved passages, including their PDF page numbers.

## Tech stack

- **Language:** Python
- **User interface:** Streamlit
- **PDF text extraction:** pypdf
- **Embeddings:** Sentence Transformers — `all-MiniLM-L6-v2`
- **Similarity search:** NumPy cosine similarity
- **Reranking:** Sentence Transformers CrossEncoder — `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Language model runtime:** Ollama
- **Answer generation model:** `llama3.2:3b`

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed and running
- The Ollama model `llama3.2:3b`

## Setup and run

### 1. Clone the repository

```bash
git clone https://github.com/ananya087/ResearchPilot.git
cd ResearchPilot
```

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```bash
py -m venv .venv
.venv\Scripts\activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Install Ollama from [ollama.com](https://ollama.com/), then download the model:

```bash
ollama pull llama3.2:3b
```

Make sure the Ollama service is running before generating answers. Depending on your installation, you can start it by opening the Ollama application.

### 5. Run ResearchPilot

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open it in your browser, upload a text-based PDF, enter a question, and select **Generate Answer**.

## Application screenshots

The following screenshots show the ResearchPilot application and its main workflow.

![ResearchPilot screenshot 1](first.png)

![ResearchPilot screenshot 2](second.png)

![ResearchPilot screenshot 3](third.png)

![ResearchPilot screenshot 4](fourth.png)

## Project files

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `requirements.txt` | Python package dependencies |
| `read_papaer.py` | Extracts PDF text into a text file |
| `chunk_text.py` | Splits extracted PDF text into page-aware chunks |
| `create_embeddings.py` | Generates and saves embeddings for the chunks |
| `search_paper.py` | Command-line semantic search experiment |
| `ask_paper.py` | Command-line question answering experiment |
| `evaluate_retrieval.py` | Compares semantic-search results with reranked results |

The Streamlit application processes the uploaded PDF and creates embeddings during the session. The separate scripts are retained as command-line experiments for the earlier processing and retrieval workflow.

## Notes and limitations

- The application works best with PDFs that contain selectable text. Scanned/image-only PDFs may require OCR, which is not currently included.
- The embedding and reranking models are downloaded when first loaded, so an internet connection may be needed initially.
- The language model runs locally through Ollama; answer generation requires Ollama and the `llama3.2:3b` model.
- Answers are guided by the retrieved passages, but generated page citations should still be checked against the displayed source passages.

## Future improvements

Potential next steps include adding OCR support for scanned PDFs, validating generated citations, and supporting multiple research papers.

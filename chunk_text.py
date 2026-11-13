
from pypdf import PdfReader
import json

reader = PdfReader("research_paper.pdf")

chunk_size = 1000
overlap = 200
chunks = []

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    start = 0

    while start < len(text):
        chunk = text[start:start + chunk_size]

        if chunk.strip():
            chunks.append({
                "page": page_number,
                "text": chunk.strip()
            })

        start += chunk_size - overlap

with open("chunks.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=2)

print("Pages processed:", len(reader.pages))
print("Chunks created:", len(chunks))
print("Saved to chunks.json")

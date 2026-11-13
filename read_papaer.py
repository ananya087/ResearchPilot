
from pypdf import PdfReader

pdf_path = "research_paper.pdf"
reader = PdfReader(pdf_path)

all_text = ""

for page in reader.pages:
    text = page.extract_text()
    if text:
        all_text += text + "\n"

with open("paper_text.txt", "w", encoding="utf-8") as file:
    file.write(all_text)

print("PDF text extracted successfully!")
print("Total characters:", len(all_text))
print("Saved to paper_text.txt")
print("\nFirst 1000 characters:\n")
print(all_text[:1000])

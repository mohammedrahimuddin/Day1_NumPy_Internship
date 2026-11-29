
import chromadb
from pypdf import PdfReader

# 1. PDF path
PDF_PATH = "data/pdfs/journal.pone.0284687.pdf"

# 2. Read PDF
reader = PdfReader(PDF_PATH)

full_text = ""

for page_number, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    full_text += f"\n{page_text}"

print("PDF loaded successfully!")
print("Total pages:", len(reader.pages))
print("Extracted characters:", len(full_text))

# 3. Split text into chunks
chunk_size = 800
overlap = 100

chunks = []

start = 0

while start < len(full_text):
    end = start + chunk_size
    chunk = full_text[start:end].strip()

    if chunk:
        chunks.append(chunk)

    start += chunk_size - overlap

print("Total chunks created:", len(chunks))

# 4. Connect to ChromaDB
client = chromadb.PersistentClient(path="data/chroma_db")

collection = client.get_or_create_collection(
    name="w5_day3_pdf_documents",
    metadata={"description": "PDF document chunks"}
)

# 5. Generate IDs and metadata
ids = [f"pdf_chunk_{i+1}" for i in range(len(chunks))]

metadatas = [
    {
        "source": "journal.pone.0284687.pdf",
        "page_chunk": i + 1
    }
    for i in range(len(chunks))
]

# 6. Store PDF chunks and embeddings
if chunks:
    collection.upsert(
        ids=ids,
        documents=chunks,
        metadatas=metadatas
    )

print("\nPDF chunks stored in ChromaDB successfully!")
print("Collection:", collection.name)
print("Total stored chunks:", collection.count())

import requests

# 7. Search the PDF collection
query = "What is the main objective of this research paper?"

results = collection.query(
    query_texts=[query],
    n_results=3,
    include=["documents", "distances"]
)

# 8. Prepare retrieved context
retrieved_chunks = results["documents"][0]
context = "\n\n".join(retrieved_chunks)

print("\nTop 3 Retrieved Chunks:")
for i, chunk in enumerate(retrieved_chunks, start=1):
    print(f"\nChunk {i}:\n{chunk[:500]}")

# 9. Send retrieved context to Ollama
prompt = f"""
Answer the question using only the provided research paper context.

Context:
{context}

Question: {query}

If the answer is not available in the context, say so.
"""

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False
    },
    timeout=300
)

response.raise_for_status()

answer = response.json()["response"]

print("\n" + "=" * 70)
print("OLLAMA RAG ANSWER")
print("=" * 70)
print(answer)

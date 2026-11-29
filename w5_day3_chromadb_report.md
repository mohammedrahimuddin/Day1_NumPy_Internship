# Week 5 – Day 3: ChromaDB – Vector Store Setup & Embedding Documents

## 1. Objective

The objective of this task was to understand vector databases, create embeddings, perform semantic search, apply metadata filtering, and integrate ChromaDB with a local LLM using Ollama for PDF-based question answering.

## 2. Environment and Tools

- Programming Language: Python
- Environment: mlenv
- Vector Database: ChromaDB 1.5.9
- Local LLM Runtime: Ollama
- LLM Model: llama3.2:3b
- Embedding Model: all-MiniLM-L6-v2
- PDF Processing Library: pypdf
- HTTP Library: requests

## 3. ChromaDB Installation

ChromaDB was installed using:

```bash
python -m pip install chromadb
```

The installation was verified successfully.

## 4. Collection Creation and Document Embedding

Created a persistent ChromaDB client with the storage location:

`data/chroma_db`

Created a collection named:

`w5_day3_documents`

Added 20 sample AI and Machine Learning documents with unique IDs and metadata.

**Result:** All 20 documents were successfully stored with embeddings.

## 5. Semantic Search Using Cosine Similarity

Performed semantic search using the query:

"How do computers learn from examples and data?"

Retrieved the top 5 matching documents.

### Search Results

| Document | Cosine Distance |
|---|---:|
| Machine Learning | 0.8571 |
| Model Training | 0.9363 |
| Natural Language Processing | 1.0049 |
| Supervised Learning | 1.0194 |
| Computer Vision | 1.0505 |

**Observation:** Machine Learning was the closest match to the search query. Lower cosine distance indicates greater similarity.

## 6. Metadata Filtering

Applied metadata filtering using:

```python
where={"category": "AI"}
```

The search successfully returned five documents matching the AI category.

**Result:** Metadata filtering worked successfully.

## 7. PDF Text Extraction and Chunking

Selected the research paper:

`journal.pone.0284687.pdf`

Used the pypdf library to extract text and divide the content into smaller chunks.

### PDF Processing Results

| Parameter | Result |
|---|---:|
| Total PDF pages | 14 |
| Extracted characters | 45,924 |
| Chunk size | 800 characters |
| Chunk overlap | 100 characters |
| Total chunks created | 66 |
| Stored chunks | 66 |

Created another ChromaDB collection:

`w5_day3_pdf_documents`

All 66 PDF chunks were successfully stored with embeddings and metadata.

## 8. PDF-Based RAG Integration with Ollama

Integrated ChromaDB retrieval with the local Ollama model.

### Query

"What is the main objective of this research paper?"

### Retrieval Process

1. Submitted the question to the PDF vector collection.
2. Retrieved the top 3 relevant text chunks.
3. Combined the retrieved chunks into a context.
4. Passed the context and question to the Llama 3.2 model.
5. Generated an answer using the retrieved research paper content.

### Generated Answer – Summary

The model identified that the paper discusses a personalized course recommendation system and introduces a proposed approach called DORIS.

It also mentioned the limitations of existing recommendation methods and the performance of DORIS compared with baseline approaches.

**Observation:** The model correctly acknowledged that the main objective was not explicitly stated in the retrieved context instead of presenting an unsupported answer as certain.

## 9. Project Files Created

- `w5_day3_chromadb_setup.py` – Creates the ChromaDB collection and stores 20 documents.
- `w5_day3_semantic_search.py` – Performs semantic search and metadata filtering.
- `w5_day3_pdf_rag.py` – Extracts PDF text, creates chunks, stores embeddings, retrieves relevant chunks, and generates answers using Ollama.
- `w5_day3_chromadb_report.md` – Day 3 documentation.
- `data/pdfs/journal.pone.0284687.pdf` – Research paper used for PDF processing.
- `data/chroma_db/` – Persistent vector database storage.

## 10. Conclusion

Successfully completed the ChromaDB vector store setup and document embedding tasks.

Implemented semantic search using cosine distance, metadata filtering, PDF text extraction, document chunking, and retrieval-augmented generation using ChromaDB and Ollama.

This practical helped me understand how vector databases store and retrieve information based on semantic similarity and how retrieved context can be used by an LLM to answer questions from documents.

## 11. Final Result

**Week 5 – Day 3 practical implementation completed successfully.**
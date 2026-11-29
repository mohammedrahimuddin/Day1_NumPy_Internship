# Week 5 – Day 4: Semantic Search with ChromaDB

## 1. Objective

The objective of this task was to understand semantic search using ChromaDB, perform similarity searches using cosine distance, apply metadata filtering, and integrate PDF-based retrieval with Ollama.

## 2. Environment and Tools

- Programming Language: Python
- Environment: mlenv
- Vector Database: ChromaDB 1.5.9
- Local LLM Runtime: Ollama
- LLM Model: llama3.2:3b
- Embedding Model: all-MiniLM-L6-v2
- PDF Processing Library: pypdf

## 3. ChromaDB Collection Verification

Reused the existing ChromaDB collection:

`w5_day3_documents`

Verified that all 20 previously stored AI and Machine Learning documents were available.

**Result:** 20 documents successfully verified.

## 4. Semantic Search and Similarity Results

Used the search query:

"How do computers learn from examples and data?"

Retrieved the top five matching documents using semantic similarity.

| Document | Cosine Distance |
|---|---:|
| Machine Learning | 0.8571 |
| Model Training | 0.9363 |
| Natural Language Processing | 1.0049 |
| Supervised Learning | 1.0194 |
| Computer Vision | 1.0505 |

**Observation:** Machine Learning was the closest match to the query. Lower cosine distance indicates greater similarity.

## 5. Metadata Filtering

Applied the metadata filter:

```python
where={"category": "AI"}
```

The search successfully returned five documents belonging to the AI category.

**Result:** Metadata filtering was verified successfully.

## 6. PDF Processing and Chunk Retrieval

Reused the research paper:

`journal.pone.0284687.pdf`

The PDF was processed and its content was stored in the ChromaDB collection:

`w5_day3_pdf_documents`

### Processing Results

| Parameter | Result |
|---|---:|
| Total PDF pages | 14 |
| Extracted characters | 45,924 |
| Chunk size | 800 characters |
| Chunk overlap | 100 characters |
| Total chunks | 66 |
| Stored chunks | 66 |

Successfully retrieved the top three relevant chunks from the PDF collection.

## 7. Ollama Integration

Integrated ChromaDB retrieval with the local Llama 3.2 model.

### Search Query

"What is the main objective of this research paper?"

### Retrieval and Generation Process

1. Submitted the question to the PDF collection.
2. Retrieved the top three relevant chunks.
3. Combined the retrieved text into a context.
4. Passed the context and question to Ollama.
5. Generated an answer using the retrieved information.

### Generated Answer – Summary

The model inferred that the research paper proposes and evaluates a personalized course recommendation system based on deep learning, specifically the DORIS model.

It also discussed the comparison of DORIS with other baseline methods.

**Observation:** The retrieved context did not explicitly state the research paper's main objective. The model acknowledged this limitation before providing its inference.

## 8. Files Reused

- `w5_day3_chromadb_setup.py`
- `w5_day3_semantic_search.py`
- `w5_day3_pdf_rag.py`
- `data/pdfs/journal.pone.0284687.pdf`
- `data/chroma_db/`

## 9. Conclusion

Successfully verified the semantic search workflow using ChromaDB.

The practical demonstrated document embedding, cosine similarity search, metadata filtering, PDF chunk retrieval, and integration with a local LLM through Ollama.

Reusing the existing Day 3 implementation avoided unnecessary code duplication and demonstrated how the same vector store and retrieval pipeline can support multiple semantic search tasks.

## 10. Final Result

**Week 5 – Day 4 practical verification and documentation completed successfully.**
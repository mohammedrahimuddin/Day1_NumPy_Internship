# Week 5 – Day 5: Local Q&A Bot – Ollama + ChromaDB

## 1. Objective

The objective of this project was to develop a local Question and Answer chatbot using Ollama and ChromaDB. The chatbot retrieves relevant information from a research PDF and generates answers using a locally running Large Language Model.

## 2. Technologies Used

- Programming Language: Python
- Vector Database: ChromaDB 1.5.9
- Local LLM Runtime: Ollama
- Language Model: llama3.2:3b
- Embedding Model: all-MiniLM-L6-v2
- HTTP Library: requests
- PDF Processing Library: pypdf

## 3. Project Architecture

The chatbot follows a Retrieval-Augmented Generation (RAG) architecture.

### Workflow

1. User enters a question.
2. ChromaDB searches the PDF collection for relevant document chunks.
3. The top 3 relevant chunks are retrieved.
4. Retrieved context is passed to Ollama.
5. Llama 3.2 generates an answer based on the document context.
6. The answer is displayed in the terminal.

## 4. Knowledge Base

The chatbot uses the research paper:

`journal.pone.0284687.pdf`

The PDF was processed and stored in the ChromaDB collection:

`w5_day3_pdf_documents`

| Parameter | Result |
|---|---:|
| PDF pages | 14 |
| Extracted characters | 45,924 |
| Total chunks | 66 |
| Retrieved chunks per question | 3 |

## 5. Local Q&A Bot Implementation

Created the Python file:

`w5_day5_local_qa_bot.py`

The implementation includes:

- ChromaDB connection.
- Semantic retrieval of relevant PDF chunks.
- Custom system prompt.
- Ollama API integration.
- Interactive question-and-answer loop.
- Error handling for API requests.
- Exit command to stop the chatbot.

## 6. System Prompt

The chatbot was instructed to:

- Act as a helpful research paper assistant.
- Answer using retrieved document context.
- Use simple English and clear explanations.
- Clearly mention when the document does not provide enough information.

## 7. Practical Testing

Tested the chatbot using three questions.

### Test 1: What is the DORIS model?

**Result:** The chatbot identified DORIS as a personalized course recommendation system based on deep learning and provided its mathematical formulation from the retrieved context.

### Test 2: How does the proposed model compare with other baseline methods?

**Result:** The chatbot explained that DORIS achieved better results than the baseline methods and discussed BPR, DSSM, LR, FM and DECOR.

### Test 3: What are the limitations of traditional course recommendation methods?

**Result:** The chatbot explained that traditional methods such as collaborative filtering and content-based recommendation have difficulty accurately recommending courses because of the challenge of modelling students' interests.

## 8. Observations

- The chatbot successfully retrieved relevant information from the research PDF.
- Ollama generated answers using the retrieved context.
- The chatbot answered all three test questions successfully.
- The custom system prompt helped keep responses focused on the research paper.
- The chatbot acknowledged when information was not explicitly available in the retrieved context.

## 9. Project Files

- `w5_day5_local_qa_bot.py` – Interactive local Q&A chatbot.
- `w5_day5_local_qa_bot_report.md` – Project documentation.
- `w5_day3_chromadb_setup.py` – ChromaDB document setup.
- `w5_day3_semantic_search.py` – Semantic search and metadata filtering.
- `w5_day3_pdf_rag.py` – PDF retrieval and Ollama integration.
- `data/chroma_db/` – Persistent vector database.
- `data/pdfs/journal.pone.0284687.pdf` – Research PDF.

## 10. Conclusion

Successfully developed and tested a Local Q&A Bot using Ollama and ChromaDB.

The project demonstrates how a vector database can retrieve relevant information from a PDF and how a locally running LLM can use that information to generate answers.

This practical provided hands-on experience with Retrieval-Augmented Generation, semantic search, vector databases, local LLM inference and interactive chatbot development.

## 11. Final Result

**Week 5 – Day 5 Local Q&A Bot implementation and testing completed successfully.**
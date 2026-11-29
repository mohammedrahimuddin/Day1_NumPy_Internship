
import chromadb
import requests
import tiktoken
from llmlingua import PromptCompressor

# 1. Connect to ChromaDB
client = chromadb.PersistentClient(path="data/chroma_db")

collection = client.get_collection(
    name="w5_day3_pdf_documents"
)

# 2. Load PDF chunks
results = collection.get(include=["documents"])
documents = results["documents"]

# 3. Prepare a RAG context of approximately 2000 tokens
encoding = tiktoken.encoding_for_model("gpt-4o")

context = ""
for document in documents:
    context += document + "\n\n"

tokens = encoding.encode(context)
context = encoding.decode(tokens[:2000])

question = "What is the proposed DORIS model and how does it improve course recommendations?"

original_prompt = f"""
You are a research paper assistant.
Answer the question using the research paper context.

Research Paper Context:
{context}

Question:
{question}

Provide a clear and accurate answer.
"""

# 4. Count original tokens
original_tokens = len(encoding.encode(original_prompt))

print("=" * 70)
print("LLM PROMPT COMPRESSION")
print("=" * 70)
print("Original prompt tokens:", original_tokens)

# 5. Load LLMLingua compressor
print("\nLoading LLMLingua model...")

compressor = PromptCompressor(
    model_name="microsoft/llmlingua-2-bert-base-multilingual-cased",
    device_map="cpu"
)

# 6. Compress prompt at rate 0.4
print("\nCompressing prompt...")

compressed_result = compressor.compress_prompt(
    original_prompt,
    rate=0.4
)

compressed_prompt = compressed_result["compressed_prompt"]

compressed_tokens = len(
    encoding.encode(compressed_prompt)
)

reduction = (
    (original_tokens - compressed_tokens)
    / original_tokens
) * 100

print("\nOriginal tokens:", original_tokens)
print("Compressed tokens:", compressed_tokens)
print(f"Token reduction: {reduction:.2f}%")

# 7. Generate answers using Ollama
def ask_ollama(prompt):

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

    return response.json()["response"]


print("\nGenerating answer from original prompt...")
original_answer = ask_ollama(original_prompt)

print("\nGenerating answer from compressed prompt...")
compressed_answer = ask_ollama(compressed_prompt)

# 8. Display quality comparison
print("\n" + "=" * 70)
print("ORIGINAL PROMPT ANSWER")
print("=" * 70)
print(original_answer)

print("\n" + "=" * 70)
print("COMPRESSED PROMPT ANSWER")
print("=" * 70)
print(compressed_answer)

print("\n" + "=" * 70)
print("COMPRESSION SUMMARY")
print("=" * 70)
print("Original tokens:", original_tokens)
print("Compressed tokens:", compressed_tokens)
print(f"Token reduction: {reduction:.2f}%")
print("\nPrompt compression test completed!")

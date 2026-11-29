
import chromadb
import requests

# 1. Connect to ChromaDB
client = chromadb.PersistentClient(path="data/chroma_db")

collection = client.get_collection(
    name="w5_day3_pdf_documents"
)

# 2. Ollama API configuration
API_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"

SYSTEM_PROMPT = """
You are a helpful research paper assistant.
Answer questions using only the retrieved document context.
Use simple English and clear explanations.
If the answer is not available in the context,
clearly say that the document does not provide enough information.
"""

# 3. Function to retrieve relevant PDF chunks
def retrieve_context(question, top_k=3):

    results = collection.query(
        query_texts=[question],
        n_results=top_k
    )

    documents = results["documents"][0]

    context = "\n\n".join(documents)

    return context


# 4. Function to generate an answer using Ollama
def generate_answer(question, context):

    prompt = f"""
    Document Context:
    {context}

    User Question:
    {question}

    Answer based only on the document context.
    """

    payload = {
        "model": MODEL,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(
        API_URL,
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    return response.json()["response"]


# 5. Interactive Q&A chatbot
def run_chatbot():

    print("=" * 65)
    print("LOCAL RESEARCH PAPER Q&A BOT")
    print("=" * 65)

    print("Model:", MODEL)
    print("Knowledge Base: Research PDF")
    print("\nAsk questions about your PDF.")
    print("Type 'exit' to stop the chatbot.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nChatbot stopped. Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            print("\nRetrieving relevant document chunks...")

            context = retrieve_context(question)

            print("Generating answer using Ollama...")

            answer = generate_answer(question, context)

            print("\nBot:", answer)

        except requests.exceptions.RequestException as error:
            print("\nOllama API Error:", error)

        except Exception as error:
            print("\nError:", error)


if __name__ == "__main__":
    run_chatbot()

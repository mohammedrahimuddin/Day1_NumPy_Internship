
import chromadb

# Connect to persistent ChromaDB
client = chromadb.PersistentClient(path="data/chroma_db")

# Create semantic cache collection
collection = client.get_or_create_collection(
    name="w5_day6_semantic_cache",
    metadata={"hnsw:space": "cosine"}
)

# 20 Question-Answer pairs
qa_pairs = [
    ("What is machine learning?", "Machine learning enables computers to learn patterns from data."),
    ("What is deep learning?", "Deep learning uses neural networks with multiple layers."),
    ("What is artificial intelligence?", "Artificial intelligence enables machines to perform tasks requiring human intelligence."),
    ("What is supervised learning?", "Supervised learning trains models using labelled data."),
    ("What is unsupervised learning?", "Unsupervised learning discovers patterns in unlabelled data."),
    ("What is reinforcement learning?", "Reinforcement learning trains agents using rewards and penalties."),
    ("What is NLP?", "Natural Language Processing helps computers understand human language."),
    ("What is computer vision?", "Computer vision enables computers to understand images and videos."),
    ("What is a neural network?", "A neural network is a computing model inspired by the human brain."),
    ("What is model training?", "Model training adjusts parameters to improve predictions."),
    ("What is overfitting?", "Overfitting occurs when a model learns training data too closely."),
    ("What is underfitting?", "Underfitting occurs when a model fails to learn important patterns."),
    ("What is a dataset?", "A dataset is a collection of data used for analysis or model training."),
    ("What is an embedding?", "An embedding represents text or data as numerical vectors."),
    ("What is semantic search?", "Semantic search finds results based on meaning rather than exact words."),
    ("What is RAG?", "Retrieval-Augmented Generation combines document retrieval with language generation."),
    ("What is ChromaDB?", "ChromaDB is a vector database used to store and retrieve embeddings."),
    ("What is an LLM?", "A Large Language Model generates and understands human-like text."),
    ("What is prompt engineering?", "Prompt engineering designs effective instructions for language models."),
    ("What is tokenization?", "Tokenization divides text into smaller units called tokens.")
]

# Store Q&A pairs
collection.upsert(
    ids=[f"qa_{i}" for i in range(len(qa_pairs))],
    documents=[q for q, a in qa_pairs],
    metadatas=[{"answer": a} for q, a in qa_pairs]
)

print("Semantic cache created successfully!")
print("Total Q&A pairs:", collection.count())


# Semantic cache lookup
def search_cache(question, threshold=0.92):

    results = collection.query(
        query_texts=[question],
        n_results=1
    )

    if not results["documents"][0]:
        print("Cache miss: No matching question found.")
        return

    distance = results["distances"][0][0]
    similarity = 1 - distance

    print("\nUser Question:", question)
    print("Matched Question:", results["documents"][0][0])
    print(f"Cosine Similarity: {similarity:.4f}")

    if similarity >= threshold:
        answer = results["metadatas"][0][0]["answer"]
        print("CACHE HIT!")
        print("Cached Answer:", answer)
    else:
        print("CACHE MISS!")
        print("Similarity is below the threshold.")


# Test semantic cache
print("\n--- Semantic Cache Tests ---")

search_cache("Explain machine learning")
search_cache("What is natural language processing?")
search_cache("Tell me about reinforcement learning")

print("\nSemantic cache testing completed!")

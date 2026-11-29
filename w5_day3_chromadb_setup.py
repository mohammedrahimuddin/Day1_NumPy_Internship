
import chromadb

# 1. Create a persistent ChromaDB client
client = chromadb.PersistentClient(path="data/chroma_db")

# 2. Create or get a collection
collection = client.get_or_create_collection(
    name="w5_day3_documents",
    metadata={"description": "Week 5 Day 3 document embeddings"}
)

# 3. Prepare 20 sample documents
documents = [
    "Artificial Intelligence enables machines to perform tasks that require human intelligence.",
    "Machine Learning is a branch of AI that learns patterns from data.",
    "Deep Learning uses neural networks with multiple layers.",
    "Supervised learning uses labelled training data.",
    "Unsupervised learning finds patterns in unlabelled data.",
    "Reinforcement learning trains agents using rewards and penalties.",
    "Python is a popular programming language for AI and data science.",
    "NumPy provides tools for numerical computing in Python.",
    "Pandas is used for data manipulation and analysis.",
    "Matplotlib is a Python library for creating visualizations.",
    "Natural Language Processing helps computers understand human language.",
    "Computer Vision enables machines to understand images and videos.",
    "A neural network consists of interconnected processing units.",
    "A dataset is a collection of data used for analysis or training.",
    "Model training is the process of learning patterns from data.",
    "Model evaluation measures how well a machine learning model performs.",
    "Overfitting happens when a model learns training data too closely.",
    "Underfitting happens when a model fails to learn important patterns.",
    "Vector embeddings represent text as numerical vectors.",
    "Semantic search finds information based on meaning rather than exact words."
]

# 4. Create document IDs
ids = [f"doc_{i+1}" for i in range(len(documents))]

# 5. Add metadata for every document
metadatas = [
    {
        "category": "AI",
        "source": "AI_ML_Notes"
    }
    for _ in documents
]

# 6. Add documents to ChromaDB
collection.upsert(
    ids=ids,
    documents=documents,
    metadatas=metadatas
)

# 7. Verify stored documents
print("ChromaDB collection created successfully!")
print("Collection name:", collection.name)
print("Total documents:", collection.count())

print("\nStored document IDs:")
print(collection.get()["ids"])

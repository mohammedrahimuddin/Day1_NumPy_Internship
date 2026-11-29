
import chromadb

client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_collection(name="w5_day3_documents")

query = "How do computers learn from examples and data?"

results = collection.query(
    query_texts=[query],
    n_results=5,
    where={"category": "AI"},
    include=["documents", "distances", "metadatas"]
)

print("=" * 70)
print("SEMANTIC SEARCH WITH METADATA FILTER")
print("=" * 70)

print("Query:", query)
print("Filter: category = AI")

for i in range(len(results["ids"][0])):
    print(f"\nResult {i + 1}")
    print("Document ID:", results["ids"][0][i])
    print("Document:", results["documents"][0][i])
    print("Distance:", round(results["distances"][0][i], 4))
    print("Metadata:", results["metadatas"][0][i])

print("\nMetadata filtering completed successfully!")

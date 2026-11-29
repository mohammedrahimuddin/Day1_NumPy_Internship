
import tiktoken

# GPT-4o tokenizer
encoding = tiktoken.encoding_for_model("gpt-4o")

# Five different prompts
prompts = {
    "Prompt 1 - Short": "What is Artificial Intelligence?",
    "Prompt 2 - Medium": "Explain Machine Learning with a real-life example.",
    "Prompt 3 - Coding": "Write a Python program to check whether a number is even or odd.",
    "Prompt 4 - RAG": "Explain how Retrieval Augmented Generation works using ChromaDB and Ollama.",
    "Prompt 5 - Long": """
    You are an AI research assistant.
    Read the provided research paper context carefully.
    Identify the main objective, methodology, proposed model,
    experimental results, limitations and conclusion.
    Provide a structured answer using simple English.
    Use only the supplied document context.
    """
}

# GPT-4o illustrative input price: $5 per 1 million tokens
INPUT_PRICE_PER_MILLION = 5.00

print("=" * 75)
print("LLM TOKEN COST AUDIT")
print("=" * 75)

total_tokens = 0

for name, prompt in prompts.items():

    tokens = encoding.encode(prompt)
    token_count = len(tokens)

    estimated_cost = (
        token_count / 1_000_000
    ) * INPUT_PRICE_PER_MILLION

    total_tokens += token_count

    print(f"\n{name}")
    print("-" * 50)
    print("Prompt:", prompt.strip())
    print("Token Count:", token_count)
    print(f"Estimated Input Cost: ${estimated_cost:.8f}")

print("\n" + "=" * 75)
print("SUMMARY")
print("=" * 75)

print("Total Prompts:", len(prompts))
print("Total Tokens:", total_tokens)
print("Average Tokens:", round(total_tokens / len(prompts), 2))

total_cost = (
    total_tokens / 1_000_000
) * INPUT_PRICE_PER_MILLION

print(f"Total Estimated Input Cost: ${total_cost:.8f}")
print("\nToken counting completed successfully!")

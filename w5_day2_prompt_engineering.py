
import requests
import time

# Ollama API configuration
API_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"

# Custom System Prompt
SYSTEM_PROMPT = """
You are a professional AI and Machine Learning teacher.
Explain concepts in simple English.
Use clear headings, practical examples and step-by-step explanations.
Keep your answers beginner-friendly and accurate.
"""

# Five Prompt Engineering Test Cases
prompts = [
    {
        "name": "Prompt 1 - Basic Prompt",
        "prompt": "What is Artificial Intelligence?"
    },
    {
        "name": "Prompt 2 - Role Based Prompt",
        "prompt": "Act as an AI engineer and explain Machine Learning with a real-life example."
    },
    {
        "name": "Prompt 3 - Step-by-Step Prompt",
        "prompt": "Explain how a chatbot works. Give the explanation in 5 steps."
    },
    {
        "name": "Prompt 4 - Structured Output Prompt",
        "prompt": "Explain the differences between AI, ML and Deep Learning in a table."
    },
    {
        "name": "Prompt 5 - Few-Shot Prompt",
        "prompt": """
        Classify the following examples as AI or Not AI.

        Example 1: Voice assistant like Siri - AI
        Example 2: Simple calculator - Not AI
        Example 3: Self-driving car - AI

        Now classify:
        Example 4: Email spam detection
        Example 5: Traditional light switch
        """
    }
]

def generate_response(prompt):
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


# Execute all five prompts
for test in prompts:
    print("\n" + "=" * 70)
    print(test["name"])
    print("=" * 70)

    start_time = time.time()

    try:
        answer = generate_response(test["prompt"])
        elapsed_time = time.time() - start_time

        print("\nPrompt:", test["prompt"])
        print("\nModel Response:\n")
        print(answer)
        print(f"\nResponse Time: {elapsed_time:.2f} seconds")

    except requests.exceptions.RequestException as error:
        print("API Error:", error)

print("\nAll five prompt tests completed.")

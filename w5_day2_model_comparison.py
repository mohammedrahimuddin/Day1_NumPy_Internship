
import requests
import time

API_URL = "http://localhost:11434/api/generate"

models = ["llama3.2:3b", "qwen2.5:3b"]

system_prompt = """
You are a professional AI/ML teacher.
Explain concepts in simple English.
Use clear examples and structured answers.
"""

questions = [
    "Explain Artificial Intelligence with a real-life example.",
    "Explain the difference between supervised and unsupervised learning.",
    "Write a Python program to check whether a number is even or odd."
]

for question in questions:
    print("\n" + "=" * 70)
    print("QUESTION:", question)

    for model in models:
        print(f"\nMODEL: {model}")

        payload = {
            "model": model,
            "system": system_prompt,
            "prompt": question,
            "stream": False
        }

        start_time = time.time()

        try:
            response = requests.post(
                API_URL,
                json=payload,
                timeout=300
            )
            response.raise_for_status()

            result = response.json()
            elapsed_time = time.time() - start_time

            print("\nResponse:\n")
            print(result["response"])
            print(f"\nResponse Time: {elapsed_time:.2f} seconds")

        except requests.exceptions.RequestException as error:
            print("Error:", error)

print("\nDay 2 Model Comparison Completed.")

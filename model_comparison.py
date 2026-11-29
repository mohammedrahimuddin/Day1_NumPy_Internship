
import requests
import time

models = ["llama3.2:3b", "qwen2.5:3b"]

questions = [
    "Explain Artificial Intelligence in simple English with an example.",
    "What is the difference between supervised and unsupervised learning?",
    "Write a Python program to check whether a number is even or odd."
]

for question in questions:
    print("\n" + "=" * 70)
    print("QUESTION:", question)

    for model in models:
        print(f"\nMODEL: {model}")

        start_time = time.time()

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": question,
                "stream": False
            },
            timeout=300
        )

        elapsed_time = time.time() - start_time

        if response.status_code == 200:
            result = response.json()
            print(result["response"])
            print(f"\nResponse Time: {elapsed_time:.2f} seconds")
        else:
            print("Error:", response.text)

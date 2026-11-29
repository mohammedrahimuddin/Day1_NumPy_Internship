
import requests

url = "http://localhost:11434/api/generate"

payload = {
    "model": "llama3.2:3b",
    "system": "You are a professional AI/ML teacher. Explain every topic in simple English with clear examples. Keep your answers beginner-friendly and well structured.",
    "prompt": "What is Machine Learning? Explain its types with examples.",
    "stream": False
}

response = requests.post(url, json=payload)

if response.status_code == 200:
    result = response.json()
    print("\nCustom System Prompt Response:\n")
    print(result["response"])
else:
    print("Error:", response.status_code)
    print(response.text)

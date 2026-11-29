
# Day 1 - Local LLM Model Comparison

## 1. Objective

The objective of this practical is to compare two locally running Large Language Models using Ollama:

- Llama 3.2 (3B)
- Qwen 2.5 (3B)

Both models were tested using the same three questions to compare response quality, clarity, and generation time.

## 2. Environment and Tools

- Operating System: Windows
- Code Editor: Visual Studio Code
- Programming Language: Python
- Python Library: Requests
- Local LLM Runtime: Ollama
- Model 1: llama3.2:3b
- Model 2: qwen2.5:3b

## 3. Test Questions

1. Explain Artificial Intelligence in simple English with an example.
2. What is the difference between supervised and unsupervised learning?
3. Write a Python program to check whether a number is even or odd.

## 4. Response Time Comparison

| Test Question | Llama 3.2 (3B) | Qwen 2.5 (3B) |
|---|---:|---:|
| AI Explanation | 13.81 seconds | 127.15 seconds |
| Supervised vs Unsupervised Learning | 11.61 seconds | 11.73 seconds |
| Even/Odd Python Program | 10.41 seconds | 5.40 seconds |

## 5. Qualitative Comparison

### Llama 3.2 (3B)

- Provided practical examples while explaining Artificial Intelligence.
- Explained supervised and unsupervised learning with clear definitions and examples.
- Generated a Python program with functions, comments, and a detailed explanation.
- Produced relatively consistent response times in these three tests.

### Qwen 2.5 (3B)

- Explained Artificial Intelligence using a simple robot example.
- Provided more technical details and algorithm names in the machine learning comparison.
- Generated a shorter and simpler Python program.
- Had a much longer response time for the first question but was faster on the third question.

## 6. Key Observations

1. Both models successfully answered all three questions.
2. Llama 3.2 provided more detailed explanations for the Python programming task.
3. Qwen 2.5 provided more technical information for the machine learning question.
4. Qwen 2.5 took significantly longer to answer the first question.
5. Response time varied depending on the question and model.

## 7. Conclusion

Both Llama 3.2 (3B) and Qwen 2.5 (3B) successfully performed local text generation using Ollama.

Llama 3.2 provided consistent response times and detailed explanations in this test. Qwen 2.5 provided useful technical details and generated a concise Python solution.

Based on these three tests, Llama 3.2 was more consistent in response time, while Qwen 2.5 also performed well on specific tasks.

Further testing with additional prompts is required before deciding which model is better overall.

## 8. Practical Outcome

- Successfully installed Ollama.
- Downloaded and executed Llama 3.2 (3B).
- Downloaded and executed Qwen 2.5 (3B).
- Connected Python with the Ollama API.
- Implemented a custom system prompt.
- Tested five different prompts.
- Compared both models using three identical questions.
- Recorded response times and qualitative observations.

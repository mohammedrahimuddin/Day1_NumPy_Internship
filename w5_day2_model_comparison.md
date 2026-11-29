# Week 5 – Day 2: Prompt Engineering & Model Comparison

## 1. Objective

The objective of this task was to understand prompt engineering techniques and learn how system prompts influence the responses of local Large Language Models (LLMs) using Ollama.

## 2. Environment Setup

- **LLM Runtime:** Ollama
- **Model 1:** llama3.2:3b
- **Model 2:** qwen2.5:3b
- **Programming Language:** Python
- **HTTP Library:** Requests
- **API Endpoint:** `http://localhost:11434/api/generate`

## 3. Prompt Engineering Techniques

Five different prompt engineering techniques were tested using the Llama model with a custom system prompt.

| No. | Prompt Technique | Response Time |
|---|---|---:|
| 1 | Basic Prompt | 16.87 sec |
| 2 | Role-Based Prompt | 17.01 sec |
| 3 | Step-by-Step Prompt | 13.23 sec |
| 4 | Structured Output Prompt | 10.49 sec |
| 5 | Few-Shot Prompt | 8.13 sec |

**Average response time:** 13.15 seconds.

### System Prompt Used

The model was instructed to act as a professional AI and Machine Learning teacher, explain concepts in simple English, use clear headings and practical examples, and provide beginner-friendly and accurate answers.

## 4. Model Comparison

Both models were tested using the same three questions and system prompt.

| Question | Llama 3.2:3b | Qwen 2.5:3b |
|---|---:|---:|
| AI explanation | 16.81 sec | 15.80 sec |
| Supervised vs Unsupervised Learning | 10.80 sec | 13.10 sec |
| Python Even/Odd Program | 9.06 sec | 11.61 sec |
| **Average** | **12.22 sec** | **13.50 sec** |

## 5. Observations

- Both models successfully generated responses for all three comparison questions.
- Llama 3.2 provided detailed explanations and was faster on two out of three questions.
- Qwen 2.5 provided structured explanations with practical examples.
- Both models generated Python code for checking whether a number is even or odd.
- Response time varied depending on the question and model.

## 6. Conclusion

This task helped me understand how different prompt engineering techniques improve the structure and usefulness of LLM responses.

I successfully tested five prompt types and compared Llama 3.2 and Qwen 2.5 using the same questions. Both models performed successfully, with Llama showing a lower average response time in this test.

## 7. Files Created

- `w5_day2_prompt_engineering.py`
- `w5_day2_model_comparison.py`
- `w5_day2_model_comparison.md`

## 8. Result

Successfully completed the Day 2 prompt engineering experiments and local LLM model comparison using Ollama.
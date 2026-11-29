
import csv
import os
from datetime import date

# Illustrative API pricing in USD per 1 million tokens.
# Verify provider pricing before using this for real billing.
MODEL_PRICING = {
    "GPT-4o": {
        "input": 5.00,
        "output": 15.00
    },
    "Claude Sonnet": {
        "input": 3.00,
        "output": 15.00
    },
    "Gemini Pro": {
        "input": 1.25,
        "output": 5.00
    }
}

USD_TO_INR = 85.0  # Illustrative exchange rate


def calculate_cost(model, input_tokens, output_tokens):
    pricing = MODEL_PRICING[model]

    input_cost = (input_tokens / 1_000_000) * pricing["input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]

    total_usd = input_cost + output_cost
    total_inr = total_usd * USD_TO_INR

    return total_usd, total_inr


def log_usage(model, input_tokens, output_tokens):
    usd, inr = calculate_cost(model, input_tokens, output_tokens)

    file_exists = os.path.exists("w5_day6_token_usage.csv")

    with open("w5_day6_token_usage.csv", "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "Date",
                "Model",
                "Input Tokens",
                "Output Tokens",
                "Cost USD",
                "Cost INR"
            ])

        writer.writerow([
            date.today(),
            model,
            input_tokens,
            output_tokens,
            round(usd, 8),
            round(inr, 6)
        ])

    print(f"\nModel: {model}")
    print(f"Input tokens: {input_tokens}")
    print(f"Output tokens: {output_tokens}")
    print(f"Cost USD: ${usd:.8f}")
    print(f"Cost INR: Rs. {inr:.6f}")


def show_daily_total():
    total_inr = 0.0

    if not os.path.exists("w5_day6_token_usage.csv"):
        print("No usage records found.")
        return

    with open("w5_day6_token_usage.csv", "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["Date"] == str(date.today()):
                total_inr += float(row["Cost INR"])

    print("\n--- Daily Cost Summary ---")
    print(f"Date: {date.today()}")
    print(f"Total API Cost: Rs. {total_inr:.6f}")


if __name__ == "__main__":
    print("LLM API Cost Tracker")

    # Sample usage records for demonstration
    log_usage("GPT-4o", 1000, 500)
    log_usage("Claude Sonnet", 1200, 600)
    log_usage("Gemini Pro", 1500, 700)

    show_daily_total()

    print("\nCost tracking completed!")


from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# Illustrative pricing assumptions
PRICE_PER_MILLION_TOKENS = 5.00
USD_TO_INR = 85.0
CACHE_HIT_RATE = 0.50

# Token counts measured using tiktoken
prompts = [
    ("Short Prompt", 5),
    ("Medium Prompt", 9),
    ("Coding Prompt", 14),
    ("RAG Prompt", 15),
    ("Long Prompt", 55),
]

wb = Workbook()

# Sheet 1: Cost Audit
ws = wb.active
ws.title = "Cost Audit"

ws.append([
    "Prompt",
    "Baseline Tokens",
    "Baseline Cost (USD)",
    "Baseline Cost (INR)",
    "Optimized Tokens",
    "Optimized Cost (USD)",
    "Optimized Cost (INR)",
    "Estimated Savings (INR)"
])

for name, tokens in prompts:
    baseline_usd = tokens / 1_000_000 * PRICE_PER_MILLION_TOKENS
    baseline_inr = baseline_usd * USD_TO_INR

    # Assumed 50% cache hit rate; no LLMLingua savings included
    optimized_cost = baseline_inr * (1 - CACHE_HIT_RATE)

    ws.append([
        name,
        tokens,
        baseline_usd,
        baseline_inr,
        tokens,
        baseline_usd * (1 - CACHE_HIT_RATE),
        optimized_cost,
        baseline_inr - optimized_cost
    ])

# Total row
total_row = ws.max_row + 1
ws.cell(total_row, 1, "TOTAL")

for col in [2, 3, 4, 5, 6, 7, 8]:
    letter = get_column_letter(col)
    ws.cell(total_row, col, f"=SUM({letter}2:{letter}{total_row-1})")

# Sheet 2: Assumptions
assumptions = wb.create_sheet("Assumptions")

assumption_rows = [
    ["Parameter", "Value"],
    ["API Model", "GPT-4o"],
    ["Illustrative Input Price (USD / 1M tokens)", PRICE_PER_MILLION_TOKENS],
    ["Illustrative USD to INR Rate", USD_TO_INR],
    ["Assumed Semantic Cache Hit Rate", CACHE_HIT_RATE],
    ["LLMLingua Compression", "Pending - PyTorch blocked by Windows policy"],
    ["Compression Savings", "Not included"],
    ["Optimization Method", "Semantic caching only"],
    ["Note", "Optimized costs are scenario estimates, not actual API bills."]
]

for row in assumption_rows:
    assumptions.append(row)

# Apply formatting
for sheet in [ws, assumptions]:
    sheet.freeze_panes = "A2"

    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.alignment = Alignment(horizontal="center")

    for column in sheet.columns:
        max_length = max(
            len(str(cell.value or "")) for cell in column
        )
        sheet.column_dimensions[
            get_column_letter(column[0].column)
        ].width = min(max_length + 4, 48)

for row in ws.iter_rows(min_row=2, max_row=total_row):
    for col in [3, 4, 6, 7, 8]:
        ws.cell(row[0].row, col).number_format = "0.00000000"

# Save workbook
filename = "w5_day6_token_cost_audit.xlsx"
wb.save(filename)

print("Token Cost Audit spreadsheet created successfully!")
print("File:", filename)
print("Prompts analyzed:", len(prompts))
print("Cache hit assumption:", CACHE_HIT_RATE * 100, "%")
print("LLMLingua compression savings: Not included")


import json
import csv
from pathlib import Path

from src.classifier import TicketClassifier


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TRAINING_FILE = BASE_DIR / "data" / "training_examples.json"
TEST_FILE = BASE_DIR / "data" / "test_tickets.json"

RESULTS_DIR = BASE_DIR / "results"

CHECKPOINT_FILE = RESULTS_DIR / "example_order_checkpoint.json"
CSV_FILE = RESULTS_DIR / "example_order_results.csv"


# --------------------------------------------------
# SHARED INSTRUCTIONS
# --------------------------------------------------

BASE_INSTRUCTIONS = """
You are a customer support ticket classification assistant.

Classify the customer's main issue into exactly one category:

1. Billing
2. Technical Support
3. Account Access
4. Refund
5. General Inquiry

Use these decision rules:

- Refund: The customer requests cancellation and/or return of money.
- Billing: The customer reports a charge, payment, or invoice issue without requesting a refund.
- Account Access: The customer cannot log in, has a locked account, or has a password recovery problem.
- Technical Support: The customer reports an application, website, or feature malfunction after accessing the service.
- General Inquiry: The customer asks for information about products, services, or subscriptions.

If multiple issues appear, classify according to the customer's main request.

Return only one category name. Do not provide explanations.
"""


CATEGORIES = [
    "Billing",
    "Technical Support",
    "Account Access",
    "Refund",
    "General Inquiry"
]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# BUILD PROMPT
# --------------------------------------------------

def build_prompt(ticket, examples):
    prompt = BASE_INSTRUCTIONS + "\n\nExamples:\n\n"

    for example in examples:
        prompt += (
            f"Ticket: {example['ticket']}\n"
            f"Category: {example['category']}\n\n"
        )

    prompt += (
        "Now classify this ticket:\n"
        f"Ticket: {ticket}\n"
        "Category:"
    )

    return prompt


# --------------------------------------------------
# NORMALIZE PREDICTION
# --------------------------------------------------

def normalize_prediction(raw_prediction):
    prediction = raw_prediction.strip()

    for category in CATEGORIES:
        if prediction.casefold() == category.casefold():
            return category

    for category in CATEGORIES:
        if category.casefold() in prediction.casefold():
            return category

    return prediction


# --------------------------------------------------
# CHECKPOINT
# --------------------------------------------------

def load_checkpoint():
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    return []


def save_checkpoint(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


# --------------------------------------------------
# RUN ONE ORDER
# --------------------------------------------------

def run_order(classifier, tickets, examples, order_name, results):

    completed = {
        (row["order"], row["ticket_id"])
        for row in results
    }

    for item in tickets:

        key = (order_name, item["id"])

        if key in completed:
            print(f"{order_name}: Ticket {item['id']} already completed.")
            continue

        prompt = build_prompt(item["ticket"], examples)

        print(f"\n{order_name} - Ticket {item['id']}")

        response = classifier.classify(prompt)

        raw_prediction = response["prediction"]
        prediction = normalize_prediction(raw_prediction)

        expected = item["expected_category"]

        result = {
            "order": order_name,
            "ticket_id": item["id"],
            "ticket": item["ticket"],
            "expected_category": expected,
            "prediction": prediction,
            "correct": prediction == expected,
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "total_tokens": response["total_tokens"]
        }

        results.append(result)

        save_checkpoint(results)

        print("Expected:", expected)
        print("Predicted:", prediction)
        print("Correct:", result["correct"])
        print("Tokens:", result["total_tokens"])

    return results


# --------------------------------------------------
# SAVE CSV AND SUMMARY
# --------------------------------------------------

def save_results(results):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "order",
        "ticket_id",
        "ticket",
        "expected_category",
        "prediction",
        "correct",
        "input_tokens",
        "output_tokens",
        "total_tokens"
    ]

    with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\nEXAMPLE ORDER COMPARISON")
    print("-" * 65)

    for order_name in ["Original Order", "Reverse Order"]:

        rows = [
            row for row in results
            if row["order"] == order_name
        ]

        if not rows:
            continue

        accuracy = (
            sum(row["correct"] for row in rows)
            / len(rows)
        ) * 100

        avg_tokens = (
            sum(row["total_tokens"] for row in rows)
            / len(rows)
        )

        print(f"\n{order_name}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Tokens per call: {avg_tokens:.2f}")

    print("\nDetailed results saved to:", CSV_FILE)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 65)
    print("EXAMPLE ORDER EXPERIMENT")
    print("Model: qwen2.5:0.5b")
    print("=" * 65)

    training_examples = load_json(TRAINING_FILE)
    test_tickets = load_json(TEST_FILE)

    # Use exactly the same five examples in both experiments.
    examples = training_examples[:5]

    original_order = examples.copy()
    reverse_order = list(reversed(examples))

    classifier = TicketClassifier()

    results = load_checkpoint()

    run_order(
        classifier,
        test_tickets,
        original_order,
        "Original Order",
        results
    )

    run_order(
        classifier,
        test_tickets,
        reverse_order,
        "Reverse Order",
        results
    )

    save_results(results)

    print("\nEXAMPLE ORDER EXPERIMENT COMPLETED!")


if __name__ == "__main__":
    main()

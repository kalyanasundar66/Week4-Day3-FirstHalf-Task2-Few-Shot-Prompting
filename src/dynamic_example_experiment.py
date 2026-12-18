
import json
import csv
from pathlib import Path

from src.classifier import TicketClassifier
from src.dynamic_examples import DynamicExampleSelector


BASE_DIR = Path(__file__).resolve().parent.parent
TEST_FILE = BASE_DIR / "data" / "test_tickets.json"
RESULTS_DIR = BASE_DIR / "results"

CHECKPOINT_FILE = RESULTS_DIR / "dynamic_example_checkpoint.json"
CSV_FILE = RESULTS_DIR / "dynamic_example_results.csv"

CATEGORIES = [
    "Billing",
    "Technical Support",
    "Account Access",
    "Refund",
    "General Inquiry"
]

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


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_prompt(ticket, examples):
    prompt = BASE_INSTRUCTIONS + "\n\nRelevant examples:\n\n"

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


def normalize_prediction(raw_prediction):
    prediction = raw_prediction.strip()

    for category in CATEGORIES:
        if prediction.casefold() == category.casefold():
            return category

    for category in CATEGORIES:
        if category.casefold() in prediction.casefold():
            return category

    return prediction


def load_checkpoint():
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    return []


def save_checkpoint(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


def run_experiment():
    print("=" * 65)
    print("DYNAMIC FEW-SHOT EXAMPLE SELECTION EXPERIMENT")
    print("Model: qwen2.5:0.5b")
    print("Examples selected per ticket: 3")
    print("=" * 65)

    test_tickets = load_json(TEST_FILE)

    selector = DynamicExampleSelector(top_k=3)
    classifier = TicketClassifier()

    results = load_checkpoint()

    completed_ids = {
        row["ticket_id"] for row in results
    }

    for item in test_tickets:

        if item["id"] in completed_ids:
            print(f"\nTicket {item['id']} already completed. Skipping.")
            continue

        print(f"\nProcessing Ticket {item['id']}...")

        selected_examples = selector.select_examples(
            item["ticket"]
        )

        print("\nSelected examples:")

        for example in selected_examples:
            print(
                f"- {example['ticket']} "
                f"({example['category']}) "
                f"[Similarity: {example['similarity']:.4f}]"
            )

        prompt = build_prompt(
            item["ticket"],
            selected_examples
        )

        response = classifier.classify(prompt)

        prediction = normalize_prediction(
            response["prediction"]
        )

        expected = item["expected_category"]

        result = {
            "ticket_id": item["id"],
            "ticket": item["ticket"],
            "expected_category": expected,
            "prediction": prediction,
            "correct": prediction == expected,
            "selected_examples": " | ".join(
                example["ticket"] for example in selected_examples
            ),
            "similarity_scores": " | ".join(
                f"{example['similarity']:.4f}"
                for example in selected_examples
            ),
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "total_tokens": response["total_tokens"]
        }

        results.append(result)
        save_checkpoint(results)

        print("\nExpected:", expected)
        print("Predicted:", prediction)
        print("Correct:", result["correct"])
        print("Tokens:", result["total_tokens"])

    save_results(results)


def save_results(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "ticket_id",
        "ticket",
        "expected_category",
        "prediction",
        "correct",
        "selected_examples",
        "similarity_scores",
        "input_tokens",
        "output_tokens",
        "total_tokens"
    ]

    with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    if not results:
        print("No experiment results found.")
        return

    accuracy = (
        sum(row["correct"] for row in results) / len(results)
    ) * 100

    average_tokens = (
        sum(row["total_tokens"] for row in results) / len(results)
    )

    print("\n" + "=" * 65)
    print("DYNAMIC EXAMPLE SELECTION RESULTS")
    print("=" * 65)
    print(f"Tickets evaluated: {len(results)}")
    print(f"Correct predictions: {sum(row['correct'] for row in results)}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Average tokens per call: {average_tokens:.2f}")
    print("\nCSV saved to:", CSV_FILE)
    print("Checkpoint saved to:", CHECKPOINT_FILE)


if __name__ == "__main__":
    run_experiment()

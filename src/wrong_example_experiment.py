
import json
import csv
from pathlib import Path

from src.classifier import TicketClassifier


BASE_DIR = Path(__file__).resolve().parent.parent

TRAINING_FILE = BASE_DIR / "data" / "training_examples.json"
TEST_FILE = BASE_DIR / "data" / "test_tickets.json"

RESULTS_DIR = BASE_DIR / "results"

CHECKPOINT_FILE = RESULTS_DIR / "wrong_example_checkpoint.json"
CSV_FILE = RESULTS_DIR / "wrong_example_results.csv"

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


def run_condition(classifier, tickets, examples, condition, results):

    completed = {
        (row["condition"], row["ticket_id"])
        for row in results
    }

    for item in tickets:

        if (condition, item["id"]) in completed:
            print(f"{condition}: Ticket {item['id']} already completed.")
            continue

        prompt = build_prompt(item["ticket"], examples)

        print(f"\n{condition} - Ticket {item['id']}")

        response = classifier.classify(prompt)

        raw_prediction = response["prediction"]
        prediction = normalize_prediction(raw_prediction)

        expected = item["expected_category"]

        result = {
            "condition": condition,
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


def save_results(results):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "condition",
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

    print("\nWRONG EXAMPLE COMPARISON")
    print("-" * 60)

    for condition in ["Correct Examples", "One Wrong Example"]:

        rows = [
            row for row in results
            if row["condition"] == condition
        ]

        if not rows:
            continue

        accuracy = (
            sum(row["correct"] for row in rows) / len(rows)
        ) * 100

        avg_tokens = (
            sum(row["total_tokens"] for row in rows) / len(rows)
        )

        print(f"\n{condition}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Tokens per call: {avg_tokens:.2f}")

    print("\nResults saved to:", CSV_FILE)


def main():

    print("=" * 60)
    print("WRONG EXAMPLE EXPERIMENT")
    print("Model: qwen2.5:0.5b")
    print("=" * 60)

    training_examples = load_json(TRAINING_FILE)
    test_tickets = load_json(TEST_FILE)

    # Use the same first five examples in both conditions.
    correct_examples = [
        example.copy()
        for example in training_examples[:5]
    ]

    wrong_examples = [
        example.copy()
        for example in correct_examples
    ]

    # Deliberately corrupt exactly one example label.
    # The student subscription question is General Inquiry,
    # but we intentionally label it as Billing.
    wrong_examples[4]["category"] = "Billing"

    print("\nDeliberately incorrect example:")
    print("Ticket:", wrong_examples[4]["ticket"])
    print("Correct label: General Inquiry")
    print("Incorrect label:", wrong_examples[4]["category"])

    classifier = TicketClassifier()
    results = load_checkpoint()

    run_condition(
        classifier,
        test_tickets,
        correct_examples,
        "Correct Examples",
        results
    )

    run_condition(
        classifier,
        test_tickets,
        wrong_examples,
        "One Wrong Example",
        results
    )

    save_results(results)

    print("\nWRONG EXAMPLE EXPERIMENT COMPLETED!")


if __name__ == "__main__":
    main()


import json
import csv
from pathlib import Path

from src.classifier import TicketClassifier
from config import CATEGORIES


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "test_tickets.json"
PROMPT_DIR = BASE_DIR / "prompts"
RESULTS_DIR = BASE_DIR / "results"

# Separate files: do not overwrite original experiments.
CHECKPOINT_FILE = RESULTS_DIR / "checkpoint_fair.json"
SUMMARY_FILE = RESULTS_DIR / "fair_experiment_summary.csv"
DETAIL_FILE = RESULTS_DIR / "fair_detailed_results.csv"


# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

EXPERIMENTS = {
    "Zero-shot (0)": "zero_shot.txt",
    "Few-shot (2)": "few_shot_2.txt",
    "Few-shot (3)": "few_shot_3.txt",
    "Few-shot (5)": "few_shot_5.txt"
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_prompt(filename):
    with open(PROMPT_DIR / filename, "r", encoding="utf-8") as file:
        return file.read()


# --------------------------------------------------
# CHECKPOINT MANAGEMENT
# --------------------------------------------------

def load_checkpoint():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    return {}


def save_checkpoint(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


# --------------------------------------------------
# PREDICTION NORMALIZATION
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
# RUN ONE EXPERIMENT
# --------------------------------------------------

def run_experiment(classifier, tickets, experiment_name, filename, all_results):

    template = load_prompt(filename)

    results = all_results.get(experiment_name, [])

    completed_ids = {
        row["ticket_id"] for row in results
    }

    for item in tickets:

        if item["id"] in completed_ids:
            print(f"Ticket {item['id']} already completed. Skipping.")
            continue

        prompt = template.format(ticket=item["ticket"])

        print(f"\n{experiment_name} - Ticket {item['id']}")

        response = classifier.classify(prompt)

        raw_prediction = response["prediction"].strip()
        prediction = normalize_prediction(raw_prediction)

        expected = item["expected_category"]

        result = {
            "experiment": experiment_name,
            "ticket_id": item["id"],
            "ticket": item["ticket"],
            "expected_category": expected,
            "prediction": prediction,
            "raw_prediction": raw_prediction,
            "correct": prediction == expected,
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "total_tokens": response["total_tokens"]
        }

        results.append(result)
        all_results[experiment_name] = results

        save_checkpoint(all_results)

        print("Expected:", expected)
        print("Predicted:", prediction)
        print("Correct:", result["correct"])
        print("Tokens:", result["total_tokens"])

    return results


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

def save_reports(all_results):

    detailed_rows = []
    summary_rows = []

    for experiment_name in EXPERIMENTS:

        rows = all_results.get(experiment_name, [])

        if not rows:
            continue

        detailed_rows.extend(rows)

        total = len(rows)
        correct = sum(row["correct"] for row in rows)

        accuracy = (correct / total) * 100

        average_tokens = (
            sum(row["total_tokens"] for row in rows) / total
        )

        summary_rows.append({
            "experiment": experiment_name,
            "examples": 0 if experiment_name == "Zero-shot (0)"
            else int(experiment_name.split("(")[1].split(")")[0]),
            "total_tickets": total,
            "correct_predictions": correct,
            "accuracy_percent": round(accuracy, 2),
            "average_tokens_per_call": round(average_tokens, 2)
        })

    if detailed_rows:
        with open(DETAIL_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=detailed_rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(detailed_rows)

    if summary_rows:
        with open(SUMMARY_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=summary_rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(summary_rows)

    print("\n" + "=" * 65)
    print("FAIR EXPERIMENT SUMMARY")
    print("=" * 65)

    for row in summary_rows:
        print(
            f"{row['experiment']}: "
            f"Accuracy = {row['accuracy_percent']}%, "
            f"Tokens/call = {row['average_tokens_per_call']}"
        )

    print("\nSummary CSV:", SUMMARY_FILE)
    print("Detailed CSV:", DETAIL_FILE)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 65)
    print("REVISED PROMPT FAIR COMPARISON")
    print("Model: qwen2.5:0.5b (Ollama)")
    print("Test tickets: 10")
    print("=" * 65)

    tickets = load_json(DATA_FILE)

    classifier = TicketClassifier()

    all_results = load_checkpoint()

    for experiment_name, filename in EXPERIMENTS.items():

        print("\n" + "-" * 65)
        print("Running:", experiment_name)
        print("Prompt:", filename)
        print("-" * 65)

        run_experiment(
            classifier,
            tickets,
            experiment_name,
            filename,
            all_results
        )

    save_reports(all_results)

    print("\nFAIR COMPARISON COMPLETED!")


if __name__ == "__main__":
    main()

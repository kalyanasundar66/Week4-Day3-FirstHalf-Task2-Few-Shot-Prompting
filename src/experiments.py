
import json
from pathlib import Path

from src.classifier import TicketClassifier
from src.evaluation import save_results
from config import CATEGORIES


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "test_tickets.json"
PROMPT_DIR = BASE_DIR / "prompts"
RESULTS_DIR = BASE_DIR / "results"

# Keep Ollama results separate from Gemini results.
CHECKPOINT_FILE = RESULTS_DIR / "checkpoint_ollama.json"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_tickets():
    """Load the 10 test tickets."""

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_prompt(filename):
    """Load a prompt template."""

    prompt_path = PROMPT_DIR / filename

    with open(prompt_path, "r", encoding="utf-8") as file:
        return file.read()


# --------------------------------------------------
# CHECKPOINT MANAGEMENT
# --------------------------------------------------

def load_checkpoint():
    """Load previously completed Ollama experiments."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    return {}


def save_checkpoint(all_results):
    """Save progress after every completed ticket."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)


# --------------------------------------------------
# PREDICTION NORMALIZATION
# --------------------------------------------------

def normalize_prediction(raw_prediction):
    """
    Extract a valid category from the model response.

    This handles responses such as:
    'Billing'
    'The correct category is Billing.'
    'Category: Billing'
    """

    prediction = raw_prediction.strip()

    # Exact category match.
    for category in CATEGORIES:
        if prediction.casefold() == category.casefold():
            return category

    # Look for a category mentioned in a longer response.
    prediction_lower = prediction.casefold()

    for category in CATEGORIES:
        if category.casefold() in prediction_lower:
            return category

    # Return the original answer if no category is found.
    return prediction


# --------------------------------------------------
# RUN ONE EXPERIMENT
# --------------------------------------------------

def run_experiment(
    classifier,
    tickets,
    filename,
    experiment_name,
    all_results
):
    """Run one experiment and save progress after each ticket."""

    template = load_prompt(filename)

    results = all_results.get(experiment_name, [])

    completed_ids = {
        row["ticket_id"] for row in results
    }

    for item in tickets:

        if item["id"] in completed_ids:
            print(
                f"Ticket {item['id']} already completed. Skipping."
            )
            continue

        prompt = template.format(
            ticket=item["ticket"]
        )

        print(f"\nProcessing ticket {item['id']}...")

        try:
            response = classifier.classify(prompt)

        except Exception as error:
            print(f"\nOllama error: {error}")
            print("Completed results are saved in the checkpoint.")
            raise

        raw_prediction = response["prediction"].strip()

        prediction = normalize_prediction(raw_prediction)

        expected = item["expected_category"]

        is_correct = prediction == expected

        result = {
            "ticket_id": item["id"],
            "ticket": item["ticket"],
            "expected_category": expected,
            "prediction": prediction,
            "raw_prediction": raw_prediction,
            "correct": is_correct,
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "total_tokens": response["total_tokens"]
        }

        results.append(result)

        # Save immediately after each successful classification.
        all_results[experiment_name] = results
        save_checkpoint(all_results)

        print(f"Expected: {expected}")
        print(f"Predicted: {prediction}")
        print(f"Correct: {is_correct}")
        print(f"Tokens: {response['total_tokens']}")

    return results


# --------------------------------------------------
# RUN ALL EXPERIMENTS
# --------------------------------------------------

def run_all_experiments():
    """Run zero-shot and few-shot experiments."""

    print("=" * 60)
    print("FEW-SHOT PROMPTING EXPERIMENT")
    print("Model: qwen2.5:0.5b (Ollama)")
    print("=" * 60)

    classifier = TicketClassifier()

    tickets = load_tickets()

    all_results = load_checkpoint()

    experiments = {
        "Zero-shot (0)": "zero_shot.txt",
        "Few-shot (2)": "few_shot_2.txt",
        "Few-shot (3)": "few_shot_3.txt",
        "Few-shot (5)": "few_shot_5.txt"
    }

    for experiment_name, filename in experiments.items():

        print("\n" + "=" * 55)
        print(f"Running: {experiment_name}")
        print("=" * 55)

        results = run_experiment(
            classifier=classifier,
            tickets=tickets,
            filename=filename,
            experiment_name=experiment_name,
            all_results=all_results
        )

        all_results[experiment_name] = results

        save_checkpoint(all_results)

    # Generate final CSV reports.
    save_results(all_results)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED!")
    print("=" * 60)

    return all_results


if __name__ == "__main__":
    run_all_experiments()

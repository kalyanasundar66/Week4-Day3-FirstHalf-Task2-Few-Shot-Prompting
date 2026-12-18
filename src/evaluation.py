
import pandas as pd


def calculate_accuracy(results):
    if not results:
        return 0.0

    correct = sum(
        1 for row in results
        if row["prediction"] == row["expected_category"]
    )

    return round((correct / len(results)) * 100, 2)


def build_summary(experiment_results):
    summary = []

    for experiment_name, results in experiment_results.items():

        accuracy = calculate_accuracy(results)

        total_tokens = sum(
            row["total_tokens"] or 0 for row in results
        )

        average_tokens = round(
            total_tokens / len(results), 2
        ) if results else 0

        summary.append({
            "Examples": experiment_name,
            "Accuracy (%)": accuracy,
            "Tokens per call": average_tokens
        })

    return pd.DataFrame(summary)


def save_results(experiment_results):
    detailed_rows = []

    for experiment_name, results in experiment_results.items():
        for row in results:
            detailed_rows.append({
                "Experiment": experiment_name,
                **row
            })

    df = pd.DataFrame(detailed_rows)

    df.to_csv(
        "results/detailed_results.csv",
        index=False
    )

    summary = build_summary(experiment_results)

    summary.to_csv(
        "results/experiment_summary.csv",
        index=False
    )

    print("\nEXPERIMENT SUMMARY")
    print(summary.to_string(index=False))

    print("\nResults saved in the results folder.")

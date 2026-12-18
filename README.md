# Few-Shot Prompting: Zero-Shot vs 2-Shot vs 3-Shot vs 5-Shot

## Project Overview

This project evaluates how the number of examples provided in a prompt affects the performance of a Large Language Model (LLM) on a customer support ticket classification task.

Four prompting strategies were tested:

- Zero-shot prompting (0 examples)
- Few-shot prompting with 2 examples
- Few-shot prompting with 3 examples
- Few-shot prompting with 5 examples

The experiments were conducted using the same 10 customer support tickets and the same local language model to compare classification accuracy and token usage.

The project also explores the trade-off between prompt examples, accuracy, and token consumption.

## Objectives

1. Create prompts containing 2, 3, and 5 examples.
2. Evaluate all prompting strategies using the same 10 test tickets.
3. Measure classification accuracy for each strategy.
4. Record token usage per classification call.
5. Compare how the number of examples affects model performance.
6. Identify the best-performing prompting strategy.
7. Understand the trade-off between accuracy and token cost.
8. Explore how few-shot prompting can improve task performance.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Experiment implementation |
| Ollama | Run the LLM locally |
| Qwen 2.5 0.5B | Ticket classification model |
| JSON | Store training examples and test tickets |
| Pandas | Results processing and reporting |
| Scikit-learn | Embedding similarity for dynamic example selection |
| Sentence Transformers | Semantic embedding generation |
| CSV | Export experiment results |
| Git & GitHub | Version control and project submission |

## Model Configuration

| Parameter | Value |
|---|---|
| Model | `qwen2.5:0.5b` |
| Runtime | Ollama |
| Execution | Local CPU inference |
| Temperature | 0 |
| Test dataset size | 10 tickets |
| Number of experiments | 4 |
| Total classification calls | 40 |

The experiments were executed locally using Ollama, avoiding external LLM API calls and API usage charges.

## Dataset Description

The project uses customer support ticket examples covering five categories.

### Classification Categories

| Category | Description |
|---|---|
| Billing | Payment issues, duplicate charges, and invoice discrepancies |
| Technical Support | Application errors, crashes, and technical problems |
| Account Access | Login issues, forgotten passwords, and locked accounts |
| Refund | Cancellation and requests to return payments |
| General Inquiry | Questions about products, subscriptions, and services |

### Dataset Files

- `training_examples.json` – Contains labeled examples used in few-shot prompts.
- `test_tickets.json` – Contains 10 customer support tickets with expected categories.

All four experiments use the same test dataset to maintain a consistent evaluation basis.

## Project Structure

```text
Few-Shot-Prompting/
│
├── data/
│   ├── training_examples.json
│   └── test_tickets.json
│
├── prompts/
│   ├── zero_shot.txt
│   ├── few_shot_2.txt
│   ├── few_shot_3.txt
│   └── few_shot_5.txt
│
├── src/
│   ├── __init__.py
│   ├── classifier.py
│   ├── experiments.py
│   ├── evaluation.py
│   └── dynamic_examples.py
│
├── results/
│   ├── checkpoint_ollama.json
│   ├── detailed_results.csv
│   └── experiment_summary.csv
│
├── main.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Experiment Methodology

Four experiments were conducted using the same local model and test dataset.

### Experiment 1: Zero-Shot Prompting

The model received classification instructions and a customer support ticket without any labeled examples.

### Experiment 2: Few-Shot Prompting with 2 Examples

Two labeled examples were included in the prompt to demonstrate the expected classification behavior.

### Experiment 3: Few-Shot Prompting with 3 Examples

Three labeled examples were provided to give the model additional classification context.

### Experiment 4: Few-Shot Prompting with 5 Examples

Five labeled examples were included to examine whether increasing the number of examples improved classification accuracy.

### Evaluation Metrics

**Accuracy**

Accuracy was calculated using:

```text
Accuracy = (Correct Predictions / Total Predictions) × 100
```

**Tokens per Call**

Token usage was collected from Ollama's response metadata:

- Input tokens: `prompt_eval_count`
- Output tokens: `eval_count`
- Total tokens: Input tokens + Output tokens

The average total tokens per call were calculated for each experiment.

## Experimental Results

All four experiments were completed successfully using 10 test tickets each.

### Submission Results Table

| Examples | Accuracy | Tokens per Call |
|---|---:|---:|
| Zero-shot (0) | 40% | 149.0 |
| Few-shot (2) | 30% | 128.8 |
| Few-shot (3) | 30% | 142.8 |
| Few-shot (5) | 30% | 176.8 |

### Accuracy Comparison

| Prompting Strategy | Correct Predictions | Incorrect Predictions |
|---|---:|---:|
| Zero-shot | 4 | 6 |
| Few-shot (2) | 3 | 7 |
| Few-shot (3) | 3 | 7 |
| Few-shot (5) | 3 | 7 |

### Token Usage Comparison

| Prompting Strategy | Average Tokens per Call |
|---|---:|
| Zero-shot | 149.0 |
| Few-shot (2) | 128.8 |
| Few-shot (3) | 142.8 |
| Few-shot (5) | 176.8 |

## Results Analysis

### 1. Zero-Shot Prompting

Zero-shot prompting achieved the highest accuracy of 40%, correctly classifying 4 out of 10 tickets.

It performed better than the tested few-shot configurations with this particular model and dataset.

### 2. Few-Shot Prompting with 2 Examples

The 2-example configuration achieved 30% accuracy.

It recorded the lowest average token usage at 128.8 tokens per call.

Although it was the most token-efficient configuration, its classification accuracy was lower than zero-shot prompting.

### 3. Few-Shot Prompting with 3 Examples

The 3-example configuration also achieved 30% accuracy.

Increasing the examples from 2 to 3 did not improve classification accuracy and increased average token consumption.

### 4. Few-Shot Prompting with 5 Examples

The 5-example configuration achieved 30% accuracy and recorded the highest average token usage at 176.8 tokens per call.

Adding more examples did not improve the classification performance in this experiment.

## Key Observations

1. Zero-shot prompting achieved the highest observed accuracy of 40%.
2. Few-shot prompting did not improve accuracy for this particular model and dataset.
3. The 2-example configuration had the lowest average token usage.
4. Increasing the number of examples from 2 to 5 increased token consumption without improving accuracy.
5. More examples do not automatically guarantee better LLM performance.
6. The smaller 0.5B model may have difficulty interpreting examples and distinguishing semantically similar categories.

## Best Number of Examples

Based on the observed results, **zero-shot prompting was the best-performing configuration for accuracy**, achieving 40%.

However, the 2-example configuration was the most token-efficient, using an average of 128.8 tokens per call.

Therefore:

- Best accuracy: Zero-shot (0 examples)
- Lowest token usage: Few-shot (2 examples)
- Best few-shot accuracy: 2, 3, and 5 examples tied at 30%

For this particular experiment, adding more examples did not provide a measurable accuracy benefit.

## When Is Few-Shot Prompting Better Than Zero-Shot Prompting?

1. Few-shot prompting is useful when a task requires specific output formats or classification patterns that may not be obvious from instructions alone.
2. It helps when a model needs examples of ambiguous cases or less common categories.
3. It is useful for specialized tasks where providing labeled examples helps demonstrate the expected behavior.
4. Zero-shot prompting may be preferable for simpler tasks when instructions are already clear and additional examples increase token usage without improving accuracy.

## Limitations

- The experiment used only 10 test tickets, so the results are preliminary.
- The Qwen 2.5 0.5B model is relatively small and may struggle with complex classification decisions.
- Results may vary with a different model, dataset, prompt wording, or example selection.
- Only one example ordering was tested for each few-shot configuration.
- The experiment does not establish that few-shot prompting is generally less effective than zero-shot prompting.
- A larger and more diverse evaluation dataset would provide a more reliable comparison.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/kalyanasundar66/Week4-Day3-FirstHalf-Task2-Few-Shot-Prompting.git
```

### 2. Navigate to the Project

```bash
cd Week4-Day3-FirstHalf-Task2-Few-Shot-Prompting
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Install and Start Ollama

Install Ollama from:

https://ollama.com/

Pull the model:

```bash
ollama pull qwen2.5:0.5b
```

### 7. Run the Experiments

From the project root:

```bash
python -m src.experiments
```

The program runs the four prompting strategies and saves the results.

## Generated Results

The following files are generated inside the `results/` directory:

| File | Description |
|---|---|
| `checkpoint_ollama.json` | Stores completed experiment results and supports resuming |
| `detailed_results.csv` | Contains individual predictions and token usage |
| `experiment_summary.csv` | Contains accuracy and average token usage for each strategy |

## Future Improvements

- Increase the test dataset to at least 100–500 tickets.
- Evaluate larger models to compare classification performance.
- Test different example ordering strategies.
- Introduce an intentionally incorrect example to measure its impact.
- Implement embedding-based dynamic example selection.
- Compare static few-shot prompts against dynamically selected examples.
- Evaluate precision, recall, and F1-score for each category.

## Conclusion

This project compared zero-shot and few-shot prompting using a local Qwen 2.5 0.5B model through Ollama.

Zero-shot prompting achieved the highest accuracy of 40%, while few-shot configurations achieved 30%. The 2-example configuration recorded the lowest average token usage.

The results demonstrate that adding more examples does not necessarily improve classification performance. Prompt quality, example relevance, model capability, and task complexity all influence the effectiveness of few-shot prompting.

The experiment also demonstrates how local LLM execution can be used to evaluate prompt engineering techniques without relying on paid API calls.

---

**Project:** Few-Shot Prompting – Zero-Shot vs Few-Shot Evaluation  
**Author:** Kalyana Sundar  
**GitHub:** [kalyanasundar66](https://github.com/kalyanasundar66)  
**Model:** Qwen 2.5 0.5B  
**Runtime:** Ollama  
**Language:** Python

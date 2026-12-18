# Few-Shot Prompting: Zero-Shot vs Few-Shot Evaluation

## Project Overview

This project evaluates how the number and selection of examples in a prompt affect a Large Language Model (LLM) when classifying customer support tickets.

The experiments compare four prompting strategies:

- Zero-shot prompting (0 examples)
- Few-shot prompting with 2 examples
- Few-shot prompting with 3 examples
- Few-shot prompting with 5 examples

The project also investigates the effect of example ordering, deliberately introducing an incorrect example, and dynamically retrieving examples using embedding similarity.

All classification experiments use the same local language model, Qwen 2.5 0.5B, through Ollama.

## Objectives

1. Compare zero-shot prompting with 2-shot, 3-shot, and 5-shot prompting.
2. Evaluate all configurations using the same 10 test tickets.
3. Measure classification accuracy and average tokens per call.
4. Investigate whether example ordering affects model predictions.
5. Evaluate the effect of introducing one incorrectly labeled example.
6. Implement dynamic example selection using embedding similarity.
7. Identify the best balance between classification accuracy and token consumption.
8. Understand when few-shot prompting may be more useful than zero-shot prompting.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Experiment implementation |
| Ollama | Local LLM execution |
| Qwen 2.5 0.5B | Customer support ticket classification |
| Sentence Transformers | Generate semantic embeddings |
| all-MiniLM-L6-v2 | Embedding model for dynamic retrieval |
| Scikit-learn | Cosine similarity |
| Pandas | Results processing |
| JSON | Store training examples and test tickets |
| CSV | Export experiment results |
| Git and GitHub | Version control |

## Model Configuration

| Parameter | Value |
|---|---|
| LLM | `qwen2.5:0.5b` |
| Runtime | Ollama |
| Execution | Local CPU inference |
| Temperature | 0 |
| Test dataset | 10 tickets |
| Classification categories | 5 |

The experiments were executed locally using Ollama, without relying on paid external LLM API calls.

## Dataset Description

The project uses customer support tickets belonging to five categories.

### Classification Categories

| Category | Description |
|---|---|
| Billing | Payment issues, charges, and invoice discrepancies |
| Refund | Cancellation and requests to return payments |
| Account Access | Login problems, password recovery, and locked accounts |
| Technical Support | Application errors and technical malfunctions |
| General Inquiry | Questions about products, subscriptions, and services |

### Dataset Files

- `data/training_examples.json` – Contains labeled examples used in few-shot prompting.
- `data/test_tickets.json` – Contains the 10 test tickets and their expected categories.

The same test dataset was used for the main prompting comparison to maintain a consistent evaluation basis.

### Edge Cases and Ambiguous Ticket Examples

The training dataset includes examples designed to distinguish between similar customer support requests:

1. **Billing vs Refund:** A duplicate payment without a refund request is classified as Billing, while a duplicate payment with an explicit request to return the money is classified as Refund.
2. **Account Access:** Tickets involving locked accounts, password recovery, or inability to sign in are classified as Account Access.
3. **Technical Support:** Tickets describing application crashes, blank dashboards, or unresponsive website controls are classified as Technical Support.
4. **General Inquiry:** Questions about subscription plans, available features, and product information are classified as General Inquiry.

These examples help demonstrate how few-shot prompting provides reference cases for distinguishing between related categories.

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
│   ├── few_shot_5.txt
│   └── backup/
│
├── src/
│   ├── __init__.py
│   ├── classifier.py
│   ├── experiments.py
│   ├── evaluation.py
│   ├── dynamic_examples.py
│   ├── fair_experiments.py
│   ├── example_order_experiment.py
│   ├── wrong_example_experiment.py
│   └── dynamic_example_experiment.py
│
├── results/
│   ├── fair_experiment_summary.csv
│   ├── fair_detailed_results.csv
│   ├── example_order_results.csv
│   ├── wrong_example_results.csv
│   └── dynamic_example_results.csv
│
├── main.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*Note: Checkpoint JSON files are generated during experiments and may be excluded from Git using `.gitignore`.*

## Experiment Methodology

### Experiment 1: Main Fair Prompt Comparison

Four prompt configurations were tested:

- Zero-shot: Instructions without labeled examples.
- 2-shot: Instructions with two labeled examples.
- 3-shot: Instructions with three labeled examples.
- 5-shot: Instructions with five labeled examples.

The revised prompts use shared classification decision rules. This helps make the comparison more consistent by keeping the task instructions and classification definitions aligned.

Each configuration was evaluated against the same 10 test tickets.

### Evaluation Metrics

**Accuracy**

```text
Accuracy = (Correct Predictions / Total Predictions) × 100
```

**Tokens per Call**

Token usage was collected from Ollama response metadata:

- Input tokens: `prompt_eval_count`
- Output tokens: `eval_count`
- Total tokens: Input tokens + Output tokens

The reported token usage is the average total tokens per classification call.

## Main Experiment Results: Revised Prompts

<-- MAIN SUBMISSION RESULTS -->

| Examples | Accuracy | Average Tokens per Call |
|---:|---:|---:|
| 0 (Zero-shot) | 40% | 224.50 |
| 2 | 30% | 265.90 |
| 3 | 50% | 285.10 |
| 5 | 50% | 325.10 |

### Accuracy Comparison

| Prompting Strategy | Correct Predictions | Incorrect Predictions |
|---|---:|---:|
| Zero-shot | 4 | 6 |
| 2-shot | 3 | 7 |
| 3-shot | 5 | 5 |
| 5-shot | 5 | 5 |

### Results Analysis

**Zero-shot prompting**

- Achieved 40% accuracy.
- Correctly classified 4 out of 10 tickets.
- Used the lowest average number of tokens among the four configurations.

**Few-shot prompting with 2 examples**

- Achieved 30% accuracy.
- Correctly classified 3 out of 10 tickets.
- Used more tokens per call than zero-shot prompting without improving accuracy.

**Few-shot prompting with 3 examples**

- Achieved 50% accuracy.
- Correctly classified 5 out of 10 tickets.
- Improved accuracy by 10 percentage points compared with zero-shot prompting.

**Few-shot prompting with 5 examples**

- Also achieved 50% accuracy.
- Correctly classified 5 out of 10 tickets.
- Used more tokens per call than the 3-example configuration.

### Best Number of Examples

**Three examples provided the best balance between accuracy and token consumption in the main experiment.**

The 3-shot and 5-shot configurations both achieved 50% accuracy. However, the 3-shot configuration used an average of 285.10 tokens per call, compared with 325.10 for 5-shot.

That is approximately 40 fewer tokens per call, or 12.3% less token usage than 5-shot, with the same observed accuracy.

Therefore:

- Best observed accuracy: 3-shot and 5-shot (50%).
- Best balance of accuracy and token usage: 3-shot.
- Lowest token usage: Zero-shot (224.50 tokens per call).

## Experiment 2: Example Order Comparison

This experiment investigated whether changing the order of the same five examples affected classification accuracy.

The original five examples were tested in their original order and then in reverse order. The test tickets and classification model remained the same.

### Results

| Condition | Accuracy | Average Tokens per Call |
|---|---:|---:|
| Original order | 60% | 322.70 |
| Reverse order | 30% | 322.70 |

### Observation

The original ordering achieved 60% accuracy, while the reversed ordering achieved 30%.

The difference was 30 percentage points, even though the average token usage remained the same.

### Conclusion

In this experiment, example ordering influenced the predictions of the Qwen 2.5 0.5B model. However, this result is specific to the selected examples, model, and test dataset. Further testing would be needed to establish whether the same effect occurs consistently.

## Experiment 3: Effect of One Incorrect Example

This experiment evaluated whether one incorrectly labeled example affected classification performance.

The five-example prompt was tested in two conditions:

1. Correct Examples: All five examples had their original labels.
2. One Wrong Example: The student subscription example was deliberately changed from `General Inquiry` to `Billing`.

### Results

| Condition | Accuracy | Average Tokens per Call |
|---|---:|---:|
| Correct Examples | 60% | 322.70 |
| One Wrong Example | 60% | 321.70 |

### Observation

Both conditions achieved 60% accuracy. None of the 10 predictions changed after introducing the incorrect example.

### Conclusion

The deliberately incorrect example did not measurably affect the model's predictions in this particular experiment. However, incorrect examples can still mislead other models or affect different tasks. The result should not be interpreted as evidence that incorrect examples are harmless.

## Experiment 4: Dynamic Example Selection Using Embeddings

### Objective

Instead of using the same fixed examples for every ticket, this experiment dynamically retrieves the three most semantically similar training examples for each incoming ticket.

### Implementation

| Component | Configuration |
|---|---|
| Embedding model | `all-MiniLM-L6-v2` |
| Similarity method | Cosine similarity |
| Training examples | 10 |
| Examples selected per ticket | Top 3 |
| Classification model | `qwen2.5:0.5b` |

### Workflow

1. Load the labeled training examples.
2. Generate embeddings for the training tickets.
3. Generate an embedding for the incoming test ticket.
4. Calculate cosine similarity between the test ticket and training examples.
5. Select the three most similar examples.
6. Add the selected examples to the classification prompt.
7. Classify the ticket using the local LLM.
8. Record predictions, similarity scores, and token usage.

### Results

| Metric | Result |
|---|---:|
| Test tickets | 10 |
| Correct predictions | 3 |
| Accuracy | 30% |
| Average tokens per call | 286.30 |
| Examples retrieved per ticket | 3 |

### Observation

Dynamic selection achieved 30% accuracy and used an average of 286.30 tokens per call.

The dynamic retrieval experiment was conducted separately from the static few-shot experiments. Although its observed token usage was lower than the separate 5-shot example-order and incorrect-example experiments, this should not be interpreted as a controlled performance comparison.

Semantic similarity does not always identify examples with the correct classification label. Some retrieved examples had similar wording but belonged to different categories.

### Conclusion

Embedding-based retrieval provides a way to select relevant examples for each ticket rather than using a fixed prompt. However, semantic similarity alone does not guarantee classification accuracy. Retrieval should also consider label consistency and category relevance.

## Overall Key Observations

1. In the revised main comparison, 3-shot and 5-shot prompting achieved the highest accuracy at 50%.
2. Three examples provided the best balance between accuracy and token consumption.
3. Adding more examples did not improve accuracy beyond the 3-shot result.
4. Example ordering produced a 30-percentage-point accuracy difference in the separate ordering experiment.
5. One deliberately incorrect example did not change predictions in the tested setup.
6. Dynamic embedding-based retrieval achieved 30% accuracy, showing that semantic similarity does not always correspond to the correct classification category.
7. Results may vary with model size, prompt wording, example selection, and dataset composition.

## When Is Few-Shot Prompting Better Than Zero-Shot Prompting?

1. Few-shot prompting is useful when a task requires a specific output format or classification convention.
2. It helps when examples demonstrate ambiguous cases or edge cases that are difficult to explain using instructions alone.
3. It can improve consistency when the model needs to follow a particular labeling pattern.
4. Examples should be accurate, representative, and carefully ordered because unnecessary or misleading examples can increase token usage without improving accuracy.

## Limitations

- The test dataset contains only 10 tickets, so the measured accuracy is preliminary.
- Qwen 2.5 0.5B is a small language model and may struggle with complex classification decisions.
- Results may vary with different models, datasets, prompts, and example selections.
- The ordering experiment tested only the original and reversed order.
- The incorrect-example experiment tested only one deliberately changed example.
- Embedding similarity does not guarantee that retrieved examples have the correct classification label.
- A larger test dataset and repeated experiments would provide more reliable conclusions.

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

```powershell
python -m venv .venv
```

### 4. Activate the Environment

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 6. Install and Start Ollama

Install Ollama from:

https://ollama.com/

Pull the model:

```powershell
ollama pull qwen2.5:0.5b
```

Make sure the Ollama service is running before executing the experiments.

### 7. Run the Experiments

Run the main revised prompt comparison:

```powershell
python -m src.fair_experiments
```

Run the example-order experiment:

```powershell
python -m src.example_order_experiment
```

Run the incorrect-example experiment:

```powershell
python -m src.wrong_example_experiment
```

Run the dynamic example-selection experiment:

```powershell
python -m src.dynamic_example_experiment
```

## Generated Results

The experiments export their results to the `results/` directory.

| File | Description |
|---|---|
| `fair_experiment_summary.csv` | Summary of revised zero-shot and few-shot results |
| `fair_detailed_results.csv` | Individual predictions and token usage for the main comparison |
| `example_order_results.csv` | Original versus reversed example-order results |
| `wrong_example_results.csv` | Correct versus deliberately incorrect example results |
| `dynamic_example_results.csv` | Dynamic retrieval predictions, selected examples, and token usage |

Checkpoint JSON files are also used by the experiments to preserve progress and support resuming.

## Future Improvements

- Increase the test dataset to at least 100–500 tickets.
- Evaluate larger language models.
- Repeat experiments with multiple example orderings.
- Test different incorrectly labeled examples.
- Improve dynamic retrieval by considering both semantic similarity and category relevance.
- Compare static and dynamic few-shot prompting on larger datasets.
- Evaluate precision, recall, and F1-score for each classification category.
- Investigate prompt optimization and improved classification instructions.

## Conclusion

This project compared zero-shot and few-shot prompting using Qwen 2.5 0.5B through Ollama.

In the revised main comparison, zero-shot achieved 40% accuracy, while 3-shot and 5-shot achieved 50%. Three examples provided the best balance between accuracy and token consumption because five examples did not improve accuracy further.

The additional experiments showed that example ordering can affect predictions, while the single deliberately incorrect example tested did not change the results. Dynamic example selection demonstrated the potential of embedding-based retrieval, although its accuracy was 30% in this evaluation.

Overall, the experiments demonstrate that the effectiveness of few-shot prompting depends not only on the number of examples, but also on their relevance, correctness, ordering, and the capabilities of the language model.

---

**Project:** Few-Shot Prompting – Zero-Shot vs Few-Shot Evaluation  
**Author:** Kalyana Sundar  
**GitHub:** [kalyanasundar66](https://github.com/kalyanasundar66)  
**Model:** Qwen 2.5 0.5B  
**Runtime:** Ollama  
**Language:** Python
# Few-Shot Prompting: Zero-Shot vs Few-Shot Evaluation

## Project Overview

This project evaluates how the number, order, correctness, and selection
of examples in a prompt affect a large language model (LLM) when
classifying customer support tickets.

The project compares zero-shot prompting with 2-shot, 3-shot, and 5-shot
prompting. Additional experiments investigate example ordering, one
deliberately incorrect example, and dynamic example retrieval using
embedding similarity.

All classification experiments use the local `qwen2.5:0.5b` model
through Ollama.

## Objectives

1.  Compare zero-shot prompting with 2-shot, 3-shot, and 5-shot
    prompting.
2.  Evaluate the configurations using the same 10 test tickets.
3.  Measure classification accuracy and average total tokens per call.
4.  Investigate whether example ordering affects predictions.
5.  Evaluate the effect of one incorrectly labeled example.
6.  Implement dynamic example selection using embedding similarity.
7.  Identify the best balance between accuracy and token consumption.
8.  Explain when few-shot prompting may be more useful than zero-shot
    prompting.

## Technologies Used

  Technology              Purpose
  ----------------------- ---------------------------------------
  Python                  Experiment implementation
  Ollama                  Local LLM execution
  Qwen 2.5 0.5B           Ticket classification
  Sentence Transformers   Semantic embeddings
  `all-MiniLM-L6-v2`      Embedding model for dynamic retrieval
  Scikit-learn            Cosine similarity
  Pandas                  Results processing
  JSON / CSV              Dataset and experiment results
  Git and GitHub          Version control

## Model Configuration

  Parameter                   Value
  --------------------------- -----------------
  LLM                         `qwen2.5:0.5b`
  Runtime                     Ollama
  Execution                   Local inference
  Temperature                 0
  Test dataset                10 tickets
  Classification categories   5

The experiments were run locally using Ollama rather than paid external
LLM API calls.

## Dataset Description

The project classifies customer support tickets into five categories.

  -----------------------------------------------------------------------
  Category                            Description
  ----------------------------------- -----------------------------------
  Billing                             Payment issues, charges, and
                                      invoice discrepancies

  Refund                              Cancellation and requests to return
                                      payments

  Account Access                      Login problems, password recovery,
                                      and locked accounts

  Technical Support                   Application errors and technical
                                      malfunctions

  General Inquiry                     Questions about products,
                                      subscriptions, and services
  -----------------------------------------------------------------------

### Dataset files

-   `data/training_examples.json` -- Labeled examples used for few-shot
    prompting and dynamic retrieval.
-   `data/test_tickets.json` -- The 10 test tickets and their expected
    categories.

The same 10-ticket test set was used for the main zero-shot and static
few-shot comparison.

### Edge cases

The examples cover related categories that can be confused:

-   A payment issue without an explicit request to return money is
    categorized as Billing.
-   A cancellation or payment-return request is categorized as Refund.
-   Locked accounts and password-recovery problems are categorized as
    Account Access.
-   Application crashes and unresponsive controls are categorized as
    Technical Support.
-   Questions about subscription plans and product features are
    categorized as General Inquiry.

The student-subscription example in the training data was reworded to
avoid an exact duplicate of a test ticket, reducing direct train/test
overlap for that example.

## Project Structure

``` text
Few-Shot-Prompting/
├── data/
│   ├── training_examples.json
│   └── test_tickets.json
├── prompts/
│   ├── zero_shot.txt
│   ├── few_shot_2.txt
│   ├── few_shot_3.txt
│   ├── few_shot_5.txt
│   └── backup/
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
├── results/
│   ├── fair_experiment_summary.csv
│   ├── fair_detailed_results.csv
│   ├── example_order_results.csv
│   ├── wrong_example_results.csv
│   └── dynamic_example_results.csv
├── main.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Checkpoint JSON files may be generated during runs and excluded from
version control.

## Experiment Methodology

### Experiment 1: Main zero-shot and few-shot comparison

Four prompt configurations were evaluated:

-   **Zero-shot:** Instructions without labeled examples.
-   **2-shot:** Instructions with two labeled examples.
-   **3-shot:** Instructions with three labeled examples.
-   **5-shot:** Instructions with five labeled examples.

The configurations use the same classification task and shared decision
rules. Each was evaluated against the same 10 test tickets.

### Evaluation metrics

**Accuracy**

``` text
Accuracy = (Number of Correct Predictions / Total Predictions) × 100
```

**Tokens per call**

Token usage was collected from Ollama response metadata:

-   Input tokens: `prompt_eval_count`
-   Output tokens: `eval_count`
-   Total tokens: input tokens + output tokens

The tables report average total tokens per classification call.

## Main Experiment Results

         Examples   Accuracy   Correct Predictions   Average Tokens per Call
  --------------- ---------- --------------------- -------------------------
    0 (Zero-shot)        40%                  4/10                    224.50
                2        30%                  3/10                    265.90
                3        50%                  5/10                    285.10
                5        50%                  5/10                    325.10

### Results analysis

-   **Zero-shot:** Achieved 40% accuracy and used the fewest tokens per
    call.
-   **2-shot:** Achieved 30% accuracy. Adding two examples did not
    improve performance over zero-shot in this run.
-   **3-shot:** Achieved 50% accuracy, correctly classifying 5 of the 10
    tickets.
-   **5-shot:** Also achieved 50% accuracy, with higher token usage than
    3-shot.

### Best number of examples

**Three examples provided the best observed balance between accuracy and
token consumption in the main experiment.**

Both 3-shot and 5-shot achieved 50% accuracy. However, 3-shot used
285.10 tokens per call, compared with 325.10 for 5-shot. That is 40
fewer tokens per call (approximately 12.3% less) for the same observed
accuracy.

-   Highest observed accuracy: 3-shot and 5-shot (50%).
-   Best accuracy/token balance: 3-shot.
-   Lowest token usage: zero-shot (224.50 tokens per call).

This conclusion applies to this model, prompt setup, and small test set;
it is not a universal rule.

## Experiment 2: Example Order Comparison

This experiment tested whether changing the order of the same five
examples affected classification accuracy. The original and reversed
orders were evaluated using the same test tickets and model.

  Condition          Accuracy   Average Tokens per Call
  ---------------- ---------- -------------------------
  Original order          50%                    320.60
  Reverse order           20%                    320.80

The original order performed 30 percentage points better than the
reversed order, while average token usage was almost identical. This
suggests example order influenced predictions in this particular
experiment. The result is specific to the selected examples, model, and
test set.

## Experiment 3: Effect of One Incorrect Example

This experiment compared a prompt containing correctly labeled examples
with a prompt in which one example was deliberately mislabeled.

Deliberately incorrect example:

-   Ticket:
    `Do you offer discounted subscription plans for university students?`
-   Correct label: `General Inquiry`
-   Deliberately incorrect label: `Billing`

  Condition             Accuracy   Average Tokens per Call
  ------------------- ---------- -------------------------
  Correct examples           50%                    320.60
  One wrong example          50%                    319.90

Both conditions achieved 50% accuracy. However, individual predictions
changed. For example, ticket 1 changed from Billing to Account Access,
and ticket 8 changed from General Inquiry to Account Access. Equal
overall accuracy therefore does not mean the predictions were identical.

The incorrect example affected some predictions but did not change
overall accuracy in this run. This should not be interpreted as evidence
that incorrect examples are harmless.

## Experiment 4: Dynamic Example Selection Using Embeddings

### Objective

Instead of supplying the same fixed examples for every ticket, this
experiment retrieves the three most semantically similar training
examples for each incoming ticket.

### Implementation

  Component                      Configuration
  ------------------------------ --------------------
  Embedding model                `all-MiniLM-L6-v2`
  Similarity method              Cosine similarity
  Training examples              10
  Examples selected per ticket   Top 3
  Classification model           `qwen2.5:0.5b`

### Workflow

1.  Load the labeled training examples.
2.  Generate embeddings for the training tickets.
3.  Generate an embedding for the incoming test ticket.
4.  Calculate cosine similarity between the test ticket and training
    examples.
5.  Select the three most similar examples.
6.  Add the selected examples to the classification prompt.
7.  Classify the ticket using the local LLM.
8.  Record predictions, selected examples, similarity scores, and token
    usage.

### Results

  Metric                            Result
  ------------------------------- --------
  Test tickets                          10
  Correct predictions                    3
  Accuracy                             30%
  Average tokens per call           286.10
  Examples retrieved per ticket          3

Dynamic retrieval selected examples using semantic similarity and
achieved 30% accuracy in this run. Similarity-based retrieval does not
guarantee that retrieved examples have the correct classification label
or provide the most useful context.

This experiment was run separately from the static prompt comparison.
Its token usage should not be treated as a fully controlled comparison
with the static configurations.

## Overall Key Observations

1.  In the main comparison, 3-shot and 5-shot prompting achieved the
    highest accuracy at 50%.
2.  Three examples provided the best observed balance between accuracy
    and token consumption.
3.  Adding two examples did not improve accuracy over zero-shot in this
    run.
4.  Reversing example order reduced accuracy from 50% to 20% in the
    separate order experiment.
5.  The deliberately incorrect example changed some individual
    predictions, although overall accuracy remained 50%.
6.  Dynamic embedding-based retrieval achieved 30% accuracy in this
    evaluation.
7.  Results may vary with model size, prompt wording, example selection,
    example order, and dataset composition.

## When Is Few-Shot Prompting Better Than Zero-Shot Prompting?

1.  Few-shot prompting is useful when a task requires a specific output
    format or classification convention.
2.  It can help when examples demonstrate ambiguous or domain-specific
    cases that are difficult to explain through instructions alone.
3.  It can improve consistency when the model needs to follow a
    particular labeling pattern.
4.  Examples should be accurate and representative because irrelevant or
    misleading examples increase token usage and may reduce performance.

## Limitations

-   The test dataset contains only 10 tickets, so measured accuracy is
    preliminary.
-   Qwen 2.5 0.5B is a small language model and may struggle with
    complex classification decisions.
-   Results may vary with different models, datasets, prompts, and
    example selections.
-   The ordering experiment tested only the original and reversed order.
-   The incorrect-example experiment tested only one deliberately
    mislabeled example.
-   Embedding similarity does not guarantee that retrieved examples have
    the correct classification label.
-   A larger test set and repeated experiments would provide more
    reliable conclusions.

## How to Run the Project

### 1. Clone the repository

``` bash
git clone https://github.com/kalyanasundar66/Week4-Day3-FirstHalf-Task2-Few-Shot-Prompting.git
```

### 2. Navigate to the project directory

``` bash
cd Week4-Day3-FirstHalf-Task2-Few-Shot-Prompting
```

### 3. Create and activate a virtual environment

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

``` powershell
python -m pip install -r requirements.txt
```

### 5. Install and start Ollama

Install Ollama from <https://ollama.com/>, then pull the model:

``` powershell
ollama pull qwen2.5:0.5b
```

Make sure the Ollama service is running before executing the
experiments.

### 6. Run the experiments

Main zero-shot and few-shot comparison:

``` powershell
python -m src.fair_experiments
```

Example-order experiment:

``` powershell
python -m src.example_order_experiment
```

Incorrect-example experiment:

``` powershell
python -m src.wrong_example_experiment
```

Dynamic example-selection experiment:

``` powershell
python -m src.dynamic_example_experiment
```

## Generated Results

The experiments export results to the `results/` directory.

  -----------------------------------------------------------------------
  File                                Description
  ----------------------------------- -----------------------------------
  `fair_experiment_summary.csv`       Summary of zero-shot and few-shot
                                      results

  `fair_detailed_results.csv`         Individual predictions and token
                                      usage for the main comparison

  `example_order_results.csv`         Original versus reversed
                                      example-order results

  `wrong_example_results.csv`         Correct versus deliberately
                                      incorrect example results

  `dynamic_example_results.csv`       Dynamic retrieval predictions,
                                      selected examples, and token usage
  -----------------------------------------------------------------------

Checkpoint JSON files may also be generated to preserve progress and
support resuming experiments.

## Future Improvements

-   Increase the test dataset to at least 100--500 tickets.
-   Evaluate larger language models.
-   Repeat experiments with multiple example orderings.
-   Test different incorrectly labeled examples.
-   Improve dynamic retrieval by considering both semantic similarity
    and category relevance.
-   Compare static and dynamic few-shot prompting on a larger,
    consistently evaluated test set.
-   Evaluate precision, recall, and F1-score for each classification
    category.
-   Investigate prompt optimization and improved classification
    instructions.

## Conclusion

This project compared zero-shot and few-shot prompting using Qwen 2.5
0.5B through Ollama. In the main comparison, zero-shot achieved 40%
accuracy, while 3-shot and 5-shot achieved 50%. Three examples provided
the best observed balance between accuracy and token consumption because
five examples did not improve accuracy further.

The additional experiments showed that example ordering affected
predictions. Introducing one deliberately incorrect example changed some
individual predictions but did not change overall accuracy in this run.
Dynamic example selection demonstrated the use of embedding-based
retrieval, although it achieved 30% accuracy in this evaluation.

Overall, the experiments show that few-shot prompting depends not only
on the number of examples, but also on their relevance, correctness, and
order, as well as the capabilities of the model.

------------------------------------------------------------------------

**Project:** Few-Shot Prompting -- Zero-Shot vs Few-Shot Evaluation\
**Author:** Kalyana Sundar\
**GitHub:** [kalyanasundar66](https://github.com/kalyanasundar66)\
**Model:** Qwen 2.5 0.5B\
**Runtime:** Ollama\
**Language:** Python

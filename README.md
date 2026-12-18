# Detecting prompt injection in LLM applications

**Kanan Ahadzade** · BSc graduation thesis · Yeditepe University · 2026  
Python · scikit-learn · pandas · TF-IDF · Binary classification

[One-page brief](docs/research-brief.pdf) · [Full thesis](docs/thesis.pdf) · [Run the experiment](#run-the-experiment) · [Explore the results](#explore-the-results) · [Inspect my original code](research/original/train_eval.py)

I wanted to know whether a detector trained on one collection of prompts would still work on another. I compared three classifiers on **2,000 labeled prompts** and held one source out of training entirely.

My Linear SVM caught **487 of 500 malicious prompts** from the new source. It also flagged **218 of 500 benign prompts**. That second number changed how I interpreted the first.

![Linear SVM recall rose from 93.6% to 97.4% while the false positive rate rose from 12.8% to 43.6%.](assets/source-shift.png)

## What I found

I kept each trained model fixed and scored it on both test sets. All three detected a larger share of malicious prompts on the external set. All three also made more mistakes on benign prompts.

| Model | Test set | Accuracy | Precision | Recall | F1 | False alarms | Misses |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Linear SVM | Internal | **90.4%** | 88.0% | 93.6% | **0.907** | 16 | 8 |
| Logistic regression | Internal | 88.8% | 88.2% | 89.6% | 0.889 | 15 | 13 |
| KNN, k = 5 | Internal | 85.6% | 80.7% | 93.6% | 0.867 | 28 | 8 |
| Linear SVM | External | **76.9%** | 69.1% | 97.4% | **0.808** | 218 | 13 |
| Logistic regression | External | 74.6% | 67.0% | 96.8% | 0.792 | 238 | 16 |
| KNN, k = 5 | External | 75.8% | 68.0% | **97.6%** | 0.801 | 230 | 12 |

Precision, recall and F1 refer to the malicious class. The internal test set had 125 prompts per class and the external set had 500 per class. I report counts alongside rates so the different denominators are visible.

**Why I chose Linear SVM.** On the external set, KNN detected one more malicious prompt at the cost of 12 additional false alarms. Linear SVM had the highest F1 on both sets. Even so, I would avoid automatically blocking every prompt it flagged.

## How I built the experiment

1. **Data.** I selected 500 prompts each from NeurAlchemy and S-Labs, balanced by label within each source. I reserved 1,000 Wambosec prompts for external testing.
2. **Split.** I used a stratified 75/25 split with seed 11. That left 750 prompts for training and 250 for internal testing.
3. **Features.** I fit a TF-IDF vocabulary on the training text alone. The 5,000-feature cap yielded 2,146 features. I excluded metadata such as source and category.
4. **Evaluation.** I trained logistic regression, a linear support vector machine and five-neighbor KNN on the same split. I scored the frozen models on both test sets.

I measured how classifiers label individual prompts. I did not run attacks against a live LLM or measure whether an application could stop them.

[Data sources and preparation](data/README.md) · [Method and error analysis](research/analysis.md) · [Original CSVs and reports](results/)

## Explore the results

Open `docs/index.html` in a browser after downloading the repository, or use the website link in the repository’s About section when available. The explorer works offline.

Try moving the Linear SVM threshold from **0.00 to 0.25** on the external set. False alarms fall from 218 to 99, while missed malicious prompts rise from 13 to 41. I added this comparison after the thesis to illustrate the decision trade-off. I would use separate validation data to choose a threshold for deployment.

## Run the experiment

From the repository root with Python 3.12, I use the following commands in a virtual environment.

```bash
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

The runner refits all three models on the included numerical features, prints six confusion matrices as counts and checks **30 metric values** against my saved thesis results. No model downloads, GPU or API keys are needed. [Full instructions, including Windows and raw CSV mode](research/reproduction.md)

## About the thesis

*Role of AI in Cyber Defense: Detecting Prompt Injection Attacks in LLM-Based Applications*  
ACM 498 · Department of Information Systems and Technologies · Yeditepe University  
Advisor · Assistant Prof. Dr. Tufan Ekin

I preserved my [original submission and Python script](research/original/) and the [five experiment outputs](results/). For this repository, I added a [reader edition](docs/thesis.pdf), a reproducible runner, automated checks and an interactive analysis. The original measurements are unchanged.

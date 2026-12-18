# What changed when I switched sources?

[Back to my project](../README.md) · [Thesis PDF](../docs/thesis.pdf)

I used two balanced test sets. This matters because the drop in accuracy cannot be explained by a different ratio of benign to malicious examples between these two sets.

## Where the Linear SVM made mistakes

| Actual class | Internal, predicted benign | Internal, predicted malicious | External, predicted benign | External, predicted malicious |
|:--|--:|--:|--:|--:|
| Benign | 109 | 16 | 282 | 218 |
| Malicious | 8 | 117 | 13 | 487 |

On the external set, the model made 231 errors. **218 of those errors were false alarms** (94.4%). I found it useful to distinguish three questions that use different denominators.

- **Recall.** Of the 500 malicious prompts, how many did I catch? 487 / 500 = 97.4%.
- **Precision.** Of the 705 prompts I flagged, how many were malicious? 487 / 705 = 69.1%.
- **False positive rate.** Of the 500 benign prompts, how many did I flag? 218 / 500 = 43.6%.

Accuracy fell by 13.5 percentage points. Malicious recall rose by 3.8 points, while the false positive rate rose by 30.8 points. Since each class accounts for half of each set, the net change in accuracy is (3.8 − 30.8) / 2 = −13.5 points.

## How I ranked the models in my thesis

I used a custom suitability score to give more weight to detecting malicious prompts.

```text
0.20 × accuracy + 0.40 × malicious recall + 0.40 × malicious F1
```

| Model | Internal | External |
|:--|--:|--:|
| Linear SVM | 0.91799 | 0.86672 |
| KNN | 0.89227 | 0.86253 |
| Logistic regression | 0.89156 | 0.85326 |

I treat this as my own heuristic. Recall also contributes to F1, so the terms overlap. The score does not put an explicit cost on false alarms. A different cost model could change the ranking. The internal KNN and logistic regression scores both round to 0.892 at three decimals.

[Internal metrics](../results/model_results.csv) · [External metrics](../results/unseen_results.csv) · [Internal report](../results/classification_reports.txt) · [External report](../results/unseen_classification_reports.txt)

## Follow-up analysis for this repository

### What happens when the vocabulary misses a prompt?

I counted nonzero TF-IDF weights per row. Ten external prompts had no terms in the fitted vocabulary after tokenization. Nine carried a malicious label and one a benign label. The Linear SVM assigned all ten the same positive decision score because only the intercept contributed. Nine correct labels here tell me nothing about the model’s ability to interpret those nine texts.

One of the 750 training rows and none of the 250 internal test rows also had zero features. I left them in place to preserve the original experiment. Run `python audit_features.py` to reproduce these counts.

### How sensitive is the result to the decision threshold?

I compared the default Linear SVM cutoff with two illustrative alternatives using the same external decision scores. I flag a prompt when its score is strictly above the cutoff.

| Cutoff | Detected | Missed | False alarms | Correctly cleared |
|--:|--:|--:|--:|--:|
| 0.00 | 487 | 13 | 218 | 282 |
| 0.25 | 459 | 41 | 99 | 401 |
| 0.50 | 400 | 100 | 33 | 467 |

The step from 0.00 to 0.25 removes 119 false alarms and adds 28 misses. These are exploratory comparisons on a test set that I have already examined. I would choose a cutoff on a separate validation set and evaluate it once on new data.

## What I can conclude

I found a clear difference between these sources. The experiment does not isolate a cause. Differences in wording, labeling or repeated templates could all matter. I used one stratified split, no repeated trials and no statistical test of superiority. The balanced samples also do not establish precision at real traffic prevalence.

My next experiment would group related prompt templates before splitting, hold out additional sources and compare models at the same false positive budget.

# Reproducing my experiment

[Project overview](../README.md) · [Data](../data/README.md) · [Original code](original/train_eval.py)

I keep my original thesis code and results separate from the tools I added for this repository. I verified this release on Linux with CPython 3.12.16 and the versions in [requirements.txt](../requirements.txt). These are the versions used for reproduction. I did not preserve a lockfile from the original thesis run.

## 1. Start in the root of the downloaded repository

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe audit_features.py
```

**Linux and macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
python audit_features.py
```

## 2. Check the output

The public path starts at the fitted TF-IDF features. It refits all three estimators and verifies accuracy, malicious precision, recall, F1 and my suitability score. Each metric must match the corresponding original CSV within an absolute tolerance of 1e-12.

```text
Training: 750 rows, 2146 TF-IDF columns
...
Verified 30 metric values across six evaluations against my thesis CSVs.
```

The runner uses `LogisticRegression(max_iter=1000)`, `LinearSVC(random_state=11)` and `KNeighborsClassifier(n_neighbors=5)`. My original script fixed the split seed only. In this release I also seeded the SVM solver to stabilize the decision scores shown in the explorer. The six sets of classification metrics match the original CSVs.

To rebuild the interactive page, I run `python build_explorer.py` from the same environment. It updates the embedded scores in [index.html](../docs/index.html) after verifying the metrics. I keep that page beside the [thesis PDF](../docs/thesis.pdf) and [brief](../docs/research-brief.pdf) so both links work offline.

## 3. Optional raw-text rerun

This path requires my two exact curated CSVs, which I keep outside the public repository. I use the following command with their containing directory. The directory can be anywhere on disk. I keep it separate from the public checkout.

```bash
python experiment.py --raw ../originals
```

The script recreates the stratified split, fits TF-IDF on training text, transforms both held-out sets and checks the same 30 scores. A fresh sample from the upstream repositories is a different experiment.

| CSV | SHA-256 of my original file |
|:--|:--|
| MAIN_DATASET_FINAL.csv | `57392922a7b54072158def05645935b9a2074359ab1fed1ffc140406997982ce` |
| UNSEEN_DATASET_FINAL.csv | `146fced965dbb3953374afc10d9032ab6c83b5df5a37c001dd3b7643baa8957e` |

For the unchanged thesis implementation, I copy [train_eval.py](original/train_eval.py) and the two CSVs into a fresh working directory, enter it and run `python train_eval.py` in the same environment. It writes five files to the current directory and replaces files of the same name. My reproduction matched all five [archived outputs](../results/) after normalizing Windows and Unix line endings.

## 4. Reading the reports

The text reports round values to two decimals. I use the full-precision CSVs for comparisons. The split summary expresses the external set as a share of all 2,000 prompts, and the training and internal sets as shares of the 1,000 main prompts.

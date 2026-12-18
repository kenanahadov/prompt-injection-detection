# Data and provenance

[Project overview](../README.md) · [Reproduction steps](../research/reproduction.md)

I assembled a balanced sample of 2,000 labeled prompts from three sources. I used the labels supplied with my curated CSVs. The upstream datasets were created by their respective authors.

| Source in my files | Source on Hugging Face | Benign | Malicious | Role |
|:--|:--|--:|--:|:--|
| `neuralchemy_core` | [NeurAlchemy, core](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) | 250 | 250 | Main |
| `S-Labs` | [S-Labs](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset) | 250 | 250 | Main |
| `wambosec` | [Wambosec](https://huggingface.co/datasets/wambosec/prompt-injections) | 500 | 500 | External evaluation |

The source links identify the dataset cards. I did not record revision hashes for the upstream snapshots. Downloading their latest versions will not automatically reproduce the selection or row order of my thesis CSVs.

## From text to features

I used only the text column as model input. I mapped benign to 0 and malicious to 1. I pooled the two main sources and split the curated rows using scikit-learn, stratified by label. The upstream split metadata was not used to define my experiment.

I fit `TfidfVectorizer(max_features=5000)` once on the training text for the repository export. I used the fitted vectorizer to transform both test sets. The original script creates an equivalent vectorizer inside each classifier pipeline. I verified the public feature matrices and labels against the raw CSV rerun.

| Files, by prefix | Rows | Benign | Malicious | TF-IDF columns |
|:--|--:|--:|--:|--:|
| `training` | 750 | 375 | 375 | 2,146 |
| `internal_test` | 250 | 125 | 125 | 2,146 |
| `unseen_wambosec` | 1,000 | 500 | 500 | 2,146 |

Each `.npz` holds a SciPy sparse matrix. The matching `_labels.npy` holds its integer labels in the same row order. The three matrices use the same column mapping. I omitted prompt strings, the token dictionary and original metadata. These numerical representations support refitting the three classifiers. They cannot tokenize new prompts on their own and should not be treated as a formal privacy guarantee.

## Scope of my checks

- I found no missing text or labels and no exact duplicate prompts among the 2,000 rows. I also found no duplicates after Unicode NFKC normalization, case folding and collapsing whitespace.
- I checked for repeated strings, not semantic duplicates. Similar prompts or related templates could still occur on both sides of the internal split.
- Both evaluation sets are balanced by design. I would expect precision to depend on the class balance in a different application.
- The malicious class includes several kinds of adversarial prompts. These results concern the sampled labels, not the success of any action against a live system.

## Attribution and reuse

I selected subsets, combined two sources, prepared binary labels and transformed the text into numeric TF-IDF matrices. The NeurAlchemy card lists Apache-2.0 and identifies additional upstream sources with separate terms, including research data. The S-Labs and Wambosec cards list MIT. See the [source notices](notices.md). I keep the raw CSVs and original appendix archive outside this public repository.

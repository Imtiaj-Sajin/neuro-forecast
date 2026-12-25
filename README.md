# Time-Restricted Evidence Retrieval for Predicting Neuroscience Experimental Results with LLMs

## Overview

BrainBench gives a language model two versions of a 2023 *Journal of Neuroscience* abstract that differ only in their results, and asks it to identify the published one. Existing models decide from parametric knowledge alone. This project adds retrieval of prior literature, restricted to papers published before each test article, and scores only the result-sentence tokens conditioned on the retrieved abstracts and the background text.

Research questions:

1. Does conditioning on time-restricted prior abstracts improve accuracy compared with scoring without retrieval?
2. How does the effect depend on the retriever, the number of retrieved abstracts and the retrieval quality?
3. How much would accuracy be inflated if the time restriction were removed, and how much of this comes from retrieving the test article itself?

## Repository structure

```
prepare_data.py          data cleaning, PubMed corpus download, cited-reference download
released_baselines.py    zero-shot accuracy from the released BrainBench perplexities
retrieval.py             BM25 and MedCPT retrieval with date filtering
rerank.py                reranking with the MedCPT cross-encoder
scoring.py               result-token scoring with a causal LLM
prompted.py              prompted zero-shot baseline
evaluate.py              result tables from the saved runs
retrieval_quality.py     relation between cited-reference recall and accuracy
relevance_sheet.py       sheet for the hand-judged relevance
relevance_analysis.py    summary of the relevance labels
change_type_analysis.py  agreement on the type of change
error_sheet.py           sheet for the hand categorisation of errors
error_batches.py         blinded batches for labelling errors
expand_corpus.py         19 more journals and cited papers from any journal
controls.py              random and cited papers as control contexts
token_scores.py          log-probability of every result token
analysis.py              all detailed test-set numbers from the saved runs
quantise.py              saves a 4-bit copy of a model
config.json, prompts/    settings and prompt templates
tests/                   checks of the core functions
requirements.txt
data/raw/                BrainBench CSV files (downloaded, not committed)
data/processed/          cleaned test/dev sets, corpus, relevance labels (generated, not committed)
outputs/                 saved runs, labels, result tables and statistics
```

## Reproduce

There are two ways to reproduce the results.

- **From the saved runs, without a GPU:** follow *Setup*, *Data preparation* and *Results from the saved runs*. The scores of every item are in `outputs/runs/`.
- **From scratch:** also follow *Model runs*. This needs a CUDA GPU with about 8 GB of memory.

## Setup

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional: set `NCBI_API_KEY` as an environment variable to raise the PubMed rate limit. Keys are never written into the code.

## Data preparation

```
python prepare_data.py download
python prepare_data.py tests
python prepare_data.py corpus --start 2010 --end 2024
python prepare_data.py refs
```

Outputs are written to `data/processed/`.

## Results from the saved runs

```
python tests/test_core.py                 # checks of BM25, the date filter and the result spans
python retrieval.py bm25
python retrieval.py medcpt
python rerank.py
python expand_corpus.py refs              # cited papers from any journal
python expand_corpus.py journals          # 19 more journals
python expand_corpus.py rank
python controls.py                        # random and cited papers
python evaluate.py --split test           # accuracy, retrieval and baseline tables
python retrieval_quality.py --split test
python relevance_analysis.py
python change_type_analysis.py
python analysis.py                        # all detailed numbers, written to outputs/analysis.json
```

## Model runs

Do the retrieval steps above first. Delete or move `outputs/runs/` to score from scratch; an interrupted run continues where it stopped. Repeat the commands with `--model pythia` and `--model mistral`. `--model_path` loads a local copy of a model.

```
python quantise.py --source facebook/galactica-6.7b --target models/galactica-4bit      # optional, loads faster

python scoring.py --model galactica --split test --k 0
python scoring.py --model galactica --split test --k 1 3 5 --retriever bm25 medcpt --query Q1 Q2 Q3
python scoring.py --model galactica --split test --k 5 --retriever bm25 medcpt --query Q1 Q2 Q3 --condition no_self all
python scoring.py --model galactica --split test --k 5 --retriever rerank random bm25_multi medcpt_multi --query Q1 Q2 Q3
python scoring.py --model galactica --split test --k 5 --retriever cited cited_any --query Q2
python prompted.py --model galactica --split test
python token_scores.py --model galactica --model_path models/galactica-4bit
```

## Results

Test accuracy (%) with five retrieved abstracts, mean over the three query variants:

| Setting | Galactica-6.7B | Pythia-6.9B | Mistral-7B-v0.1 (possibly contaminated) |
|---|---|---|---|
| No retrieval | 81.5 | 75.5 | 81.5 |
| Random earlier papers (control) | 79.7 | 75.0 | 80.7 |
| BM25, time-restricted | 78.0 | 76.2 | 81.3 |
| MedCPT, time-restricted | 80.8 | 73.7 | 81.3 |
| MedCPT + reranking, time-restricted | 79.7 | 75.5 | 81.2 |
| Earlier papers cited by the test article (control) | 81.0 | 76.0 | 84.0 |
| BM25, 20 journals, time-restricted | 77.8 | 76.2 | 82.0 |
| MedCPT, 20 journals, time-restricted | 78.0 | 75.8 | 82.7 |
| Earlier cited papers from any journal (control) | 80.0 | 75.0 | 83.0 |
| BM25, all documents except the test article | 78.5 | 75.8 | 82.3 |
| MedCPT, all documents except the test article | 80.0 | 74.0 | 81.7 |
| BM25, all documents | 93.0 | 90.5 | 90.3 |
| MedCPT, all documents | 94.2 | 89.3 | 90.0 |

Retrieved earlier abstracts do not reliably improve accuracy, with one journal or with 20, and random ones do about as well. The large rise with all documents comes from the test article itself. Later papers are seldom retrieved, so their effect is not well tested.

## Notes

- All 100 development articles are also in the test set, with other altered versions except for 8 items. `analysis.py` therefore also reports accuracy on the 100 test items outside the development set.
- Mistral-7B-v0.1 was released after the test articles were published and may have seen them.
- The labels in `outputs/relevance_llm.csv` and `outputs/change_types_llm.csv` were made by a language model (Claude Opus 5.6). The author labelled 101 relevance pairs and 100 types of change as a check (`outputs/relevance_human.csv`, `outputs/change_types_human.csv`).

## Released baselines

```
git clone --depth 1 https://github.com/braingpt-lovelab/brainbench_experiments
python released_baselines.py --brainbench_dir brainbench_experiments
```

| Model | Accuracy (%) | Errors |
|---|---|---|
| Llama-2-7B | 81.5 | 37 |
| Galactica-6.7B | 83.0 | 34 |
| Mistral-7B-v0.1 (possibly contaminated) | 83.0 | 34 |
| BrainGPT, Mistral-7B-v0.1 with LoRA (possibly contaminated) | 86.0 | 28 |

## Licences

Code in this repository: MIT. BrainBench test cases: Apache-2.0 (human-written set). PubMed abstracts are downloaded by the scripts and not redistributed.

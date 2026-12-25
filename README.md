# Time-Restricted Evidence Retrieval for Predicting Neuroscience Experimental Results with LLMs

CSC5515 Natural Language Processing, Fall 2026-27, American International University-Bangladesh
Group G24 (individual project) · Md. Imtiaj Alam Sajin (26-94090-2) · Project type C (retrieval-augmented generation)

## Overview

BrainBench gives a language model two versions of a 2023 *Journal of Neuroscience* abstract that differ only in their results, and asks it to identify the published one. Existing models decide from parametric knowledge alone. This project adds retrieval of prior literature, restricted to papers published before each test article, and scores only the result-sentence tokens conditioned on the retrieved abstracts and the background text.

Research questions:

1. Does conditioning on time-restricted prior abstracts improve accuracy compared with scoring without retrieval?
2. How does the effect depend on the retriever, the number of retrieved abstracts and the retrieval quality?
3. How much would accuracy be inflated if the time restriction were removed, and how much of this comes from retrieving the test article itself?

The full plan is in `docs/proposal/CSC5515_G24_Proposal.pdf`.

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
paper_tables.py          all tables of the report
figure_method.py         Figure 1 of the report
figure_results.py        Figures 2 and 3 of the report
quantise.py              saves a 4-bit copy of a model
config.json, prompts/    settings and prompt templates
tests/                   checks of the core functions
requirements.txt
data/raw/                BrainBench CSV files (downloaded, not committed)
data/processed/          cleaned test/dev sets, corpus, relevance labels (generated, not committed)
outputs/                 results tables and statistics
docs/proposal/           initial and final proposal (PDF and LaTeX)
docs/feedback/           instructor feedback on the proposals
docs/report/             report (LaTeX, bibliography, tables, figures, PDF)
docs/work_log.md         when each step was done
research/                topic selection, dataset checks, related work and design notes
```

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

## Experiments

```
python tests/test_core.py                 # checks of BM25, the date filter and the result spans
python retrieval.py bm25
python retrieval.py medcpt
python rerank.py                          # after retrieval.py medcpt
python scoring.py --model galactica --split dev --k 0 1 3 5 --retriever bm25 medcpt --query Q1 Q2 Q3
python prompted.py --model galactica --split dev
python evaluate.py --split dev            # all tables, from the saved runs
python retrieval_quality.py --split dev
python controls.py                        # then scoring.py with --retriever random or cited
python expand_corpus.py refs              # then journals, then rank; scoring.py with --retriever cited_any, bm25_multi or medcpt_multi
python token_scores.py --model galactica --model_path PATH_TO_4BIT_MODEL
python paper_tables.py                    # report tables, after evaluate.py and retrieval_quality.py with --split test
python figure_method.py
python figure_results.py
```

Settings are in `config.json` and prompts in `prompts/`. Scoring runs are saved per item in `outputs/runs/`, and an interrupted run continues where it stopped. `--model_path` loads a local copy of a model. PyTorch needs a CUDA build.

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

## Changes from the proposal

- Pythia-6.9B replaces Llama-2-7B, whose weights need manual approval. Pythia was trained on the Pile (released in December 2020), before any test article was published. Llama-2-7B is still reported in the released baselines below.

- Mistral-7B-v0.1, two control contexts, a corpus of 20 journals and token-level scores were added. BrainGPT was not run.
- All 100 development articles are also in the test set (with other altered versions, except 8 items), so the development set is not independent. The main results are also reported on the 100 test items outside it, and errors are pooled over the two models on the test set only.
- Relevance and error categories are first labelled by a language model (`outputs/relevance_llm.csv`); the author labelled 101 relevance pairs and 100 types of change as a check (`outputs/relevance_human.csv`, `outputs/change_types_human.csv`).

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

## Progress

| Week | Task | Status |
|---|---|---|
| 4 | Initial proposal | Submitted 4 Nov; topic approved |
| 6 | Final proposal; data cleaning script; released baselines | Done |
| 6 | PubMed corpus and cited-reference download | Done (16,545 abstracts) |
| 7 | BM25 and MedCPT indexes with date filtering; zero-shot and BM25 baselines on the development set | Done |
| 8 | Result-token scoring with retrieved context; choice of k on the development set | Done |
| 9-10 | Test runs, query variants, leakage conditions, ablations, retrieval quality, calibration | Done |
| 11 | Relevance and change-type labels; error analysis; code package | LLM labels done; human check of both done; evidence labels open |
| 12 | Control contexts, third model, token-level analysis | Done |
| 12 | Final report | Third draft |

## Licences

Code in this repository: MIT. BrainBench test cases: Apache-2.0 (human-written set). PubMed abstracts are downloaded by the scripts and not redistributed.

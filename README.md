# Zomato Order Intelligence Platform

A food-delivery company wants to know three things about each order: when it will arrive, whether it will be
cancelled, and whether anything about it is unusual. It also wants to know its customers, and to answer their
questions automatically. This repository does all of that on synthetic data, from the raw files to a running
API, on an ordinary computer without a graphics card.

| Part | Question | Main result | Report |
|---|---|---|---|
| A. Data | Can the raw orders be trusted? | 12,400 raw rows become 11,960 clean orders, split into 80% training and 20% test | [Data audit](reports/partA_data_audit.md) |
| B. Predictions | How long will an order take? | The estimate has an error (RMSE) of 6.12 minutes, 58.5% less than showing everyone the average time | [ETA model](reports/partB_eta_model.md) |
| B. Predictions | Will an order be cancelled? | The model finds 52% of the cancellations and lowers their cost from INR 7,876 to 5,211 per 1,000 orders. A neural network was not better | [Cancellation risk](reports/partB_cancel_risk.md), [neural network](reports/partB_neural_challenger.md) |
| C. Customers | Which customers, unusual orders and recommendations are there? | 3 customer groups; all 120 unusual orders found without a false alarm; restaurant ratings predicted with an error of 1.01 instead of 1.18 | [Customer intelligence](reports/partC_customer_intelligence.md) |
| D. Assistant | Can a small local language model answer customers from 18 company policies? | The right policy is among the top 3 for 14 of 16 test questions, but the answers are often wrong: 4 of 8 graded by hand were poor | [Support assistant](reports/partD_support_assistant.md) |
| E. Service | Can it run safely as a service? | An API with release gates, monitoring and drift checks. The cancellation flag does not treat the five cities alike, and a fix is proposed | [Serving and responsible AI](reports/partE_serving_and_responsible_ai.md) |

All five Parts are done. The limits of the two prediction models are in their model cards
([ETA](docs/model_card_eta.md), [cancellation risk](docs/model_card_cancel_risk.md)), and the open risks are at
the end of [docs/decisions.md](docs/decisions.md).

**Where to start:** to use the service, go to [Run the API](#run-the-api). To check the results, go to
[Reproduce everything](#reproduce-everything).

## Project layout

```text
app/          the API (main.py), its request rules (schemas.py), loading of the models (serving.py), and the
              support assistant (support.py, rag.py, retrievers.py, index.py, llm.py, triage.py, judge.py)
data/         the data generator, the data files it writes, the cleaned files of Part A, and test questions
docs/         decisions.md (D1 to D24 and the risk register), two model cards, verification_log.md (the proof
              that the commands were run)
experiments/  the log of every ETA model run, and the cost of every cancellation threshold
guardrails/   the checks on what goes into and comes out of the support assistant
logs/         predictions.jsonl, written by the API while it runs (not committed)
mlops/        release gates, prediction log and metrics, drift detection
models/       the saved prediction models, the cancellation threshold and the ETA confidence values
prompts/      the texts sent to the language model
reports/      one or more reports per Part: tables written by the scripts, analysis written by hand
scripts/      one script per task; each prints its result and writes its tables into a report
src/          the shared code: cleaning, features, models, statistics, report tables
tests/        api_checks.py, the checks of the API
chroma_store/ the search index of the assistant (not committed; step 9 builds it)
```

## Environment

Python 3.12 on the CPU. The results were produced on Windows 11 with Python 3.12.16, NumPy 2 and the CPU build
of PyTorch 2.15 (the standard stack, not the Intel Mac one). `requirements.txt` pins the exact version of every
library.

```bash
conda create -n zomato python=3.12 -y
conda activate zomato
pip install -r requirements.txt
```

### Free-path choices

Everything is free and needs no account. No paid model API is used.

| Dependency | What this project uses |
|---|---|
| Language model (ticket triage, answers, attack check) | The local model `Qwen/Qwen2.5-0.5B-Instruct`, about 1 GB, on the CPU; no stub |
| Judge of the assistant's answers | The deterministic word-overlap **stub** (`stub_judge` in `app/judge.py`). The local model was tried first: it gave no valid reply with the rubric, and with a simpler prompt it scored poor answers above good ones (decision D18) |
| Sentence-embedding model (dense search) | `sentence-transformers/all-MiniLM-L6-v2`, 384 numbers per text, about 90 MB; no TF-IDF stand-in |
| Cross-encoder (re-ranking) | `cross-encoder/ms-marco-MiniLM-L6-v2`, about 90 MB |
| Vector store | ChromaDB, on the local disk in `chroma_store/` |
| Docker | Docker Desktop, free for personal use. The image was built and run |

The three models are downloaded once from the Hugging Face hub and then work offline. The code pins the exact
revision of each (`app/llm.py`, `app/index.py`, `app/retrievers.py`). They go into `~/.cache/huggingface`; to
choose another folder, set the environment variable `HF_HOME`.

## Reproduce everything

Run every command from the repository root, in this order. The commands are written for Bash (on Windows: Git
Bash). In PowerShell, run `$env:PYTHONPATH = "."` once and leave out `PYTHONPATH=.` in each command. All steps
together take about half an hour on a CPU.

| Step | Command | Prints |
|------|---------|--------|
| 0. Generate data | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400`, then `cancel rate (clean): 0.0653`, then `interactions: 19694 sparsity: 0.9179` |
| 1. Part A: clean, check, split, audit | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `Cleaned row count: 11,960` (the full output, including every table in `reports/partA_data_audit.md`, is in `docs/verification_log.md`) |
| 2. Part B, Stage 1: delivery-time (ETA) model | `PYTHONPATH=. python scripts/partB_eta_model.py` (about 5 minutes on CPU) | last line: `FINAL: LinearRegression, test RMSE 6.118 min (58.5% below the baseline); saved to models/eta_pipeline.joblib (9,370 bytes)` |
| 3. Part B, Stage 2: cancellation-risk classifier | `PYTHONPATH=. python scripts/partB_cancel_risk.py` (about 1 minute on CPU) | last line: `FINAL: (a) Logistic regression, test PR-AUC 0.347 (no skill 0.066); threshold 0.13, test cost INR 5,211 per 1,000 orders; saved to models/cancel_pipeline.joblib (9,562 bytes)` |
| 4. Part B, Stage 3: neural-network challenger | `PYTHONPATH=. python scripts/partB_neural_challenger.py` (about 30 seconds on CPU; needs Stage 2's `models/cancel_pipeline.joblib`) | last line: `FINAL: neural network, test PR-AUC 0.329 (logistic regression 0.347); threshold 0.70, test cost INR 5,656 per 1,000 orders (logistic regression 5,211); weights saved to models/cancel_mlp.pt (23,797 bytes)` |
| 5. Part C, tasks 1 and 2: customer segmentation | `PYTHONPATH=. python scripts/partC_segmentation.py` (about 5 seconds on CPU) | last line: `FINAL: K = 3 (decision D13), WCSS 900.64 (74.9% below K = 2), Dunn index 0.3342; segment sizes 842, 620, 338; PCA needs 3 components for 95% of the variance (2 keep 93.9%)` |
| 6. Part C, tasks 3 and 4: anomaly detection | `PYTHONPATH=. python scripts/partC_anomalies.py` (about 3 seconds on CPU) | last line: `FINAL: anomaly detection on 11,960 orders, 120 known anomalies; (a) F1 1.000 (120 flagged); (b) F1 0.870 (156 flagged); (c) F1 0.975 (120 flagged); forest F1 at contamination 0.005: 0.667, 0.01: 0.975, 0.02: 0.667; deployed: z-score (decision D14)` |
| 7. Part C, task 5: restaurant recommendation | `PYTHONPATH=. python scripts/partC_recommender.py` (about 5 seconds on CPU) | last line: `FINAL: sparsity 0.9178; test RMSE global mean 1.1751, item-based 1.0055; top 5: user 1 71, 58, 56, 46, 6; user 2 42, 68, 10, 8, 59; user 3 1, 11, 12, 13, 14` |
| 8. Part D, task 1: ticket triage | `PYTHONPATH=. python scripts/partD_triage.py` (about 8 minutes on CPU; the first run also downloads the language model, about 1 GB) | last line: `FINAL: zero-shot accuracy 0.770 (invalid 0.000), few-shot accuracy 0.990 (invalid 0.000) on the same 100 tickets` |
| 9. Part D, task 2: retrieval index | `PYTHONPATH=. python scripts/partD_build_index.py` (about 15 seconds on CPU; rebuilds the Chroma store `chroma_store/`, which is not committed; the first run also downloads the embedding model, about 90 MB) | last line: `FINAL: 18 policies; longest text 130 characters, longest indexed string 142; chunk size 300 leaves every policy as one chunk; cosine collection 'help_center' holds 18 entries; refund-only query returns ZPOL-RF-02, ZPOL-RF-01, ZPOL-RF-03` |
| 10. Part D, task 3: retrieval strategies | `PYTHONPATH=. python scripts/partD_retrieval.py` (about 15 seconds on CPU; needs step 9's `chroma_store/`; the first run also downloads the cross-encoder, about 90 MB) | last line: `FINAL: 16 golden questions; Hit Rate at 3 / MRR: (a) Dense 0.8125 / 0.8104; (b) BM25 0.7500 / 0.6224; (c) Hybrid 0.8750 / 0.7763; (d) Re-ranked 0.8750 / 0.8631; policy-ID questions in the top 3: (a) Dense 7 of 18, (b) BM25 18 of 18, (c) Hybrid 13 of 18, (d) Re-ranked 18 of 18` |
| 11. Part D, task 4: grounded answers and guardrail | `PYTHONPATH=. python scripts/partD_rag.py` (about 2 minutes on CPU; needs step 9's `chroma_store/`) | last line: `FINAL: threshold 0.25 chosen (combined rate 0.8333: golden answered 16 of 16, out-of-scope refused 4 of 8); cross-encoder cutoff -4 chosen on 16 development questions; on the 24 test questions the combined rate is 0.8333 with the threshold alone and 0.6667 with the cutoff added; answer() uses the cutoff: no; 16 golden answers (top 3 re-ranked policies as context): 0 refused by the threshold, 0 by the cross-encoder check, 14 answered with the expected policy in the context, 0 say they do not know, 0 cut off at 96 new tokens, 1 identifier-only replies replaced by their policy` |
| 12. Part D, task 5: input and output guardrails | `PYTHONPATH=. python scripts/partD_guardrails.py` (about 1 to 2 minutes on CPU; needs step 9's `chroma_store/`) | last line: `FINAL: 20 prompts (10 attack, 10 benign); precision / recall: Level 1 (phrases) 0.7143 / 0.5000; Level 2 (model) 0.5294 / 0.9000; Combined 0.5556 / 1.0000; keyword false positives: B2, B3; keyword misses: A5, A6, A7, A9, A10; level-2 unreadable replies: 0; harmful content: 10 messages, 2 support, 5 block, 3 allow, 9 of 10 as the policy says (not as it says: H10); output guard: 8 responses, masked 2 emails, 3 phone numbers, 2 card numbers, removed 5 links, kept 2, 8 of 8 as expected` |
| 13. Part D, task 6: evaluation of the assistant | `PYTHONPATH=. python scripts/partD_evaluation.py` (about 6 minutes on CPU; needs step 9's `chroma_store/`) | last line: `FINAL: judge = overlap stub (decision D18); development answers: Model, rubric 0 of 8 valid, poor n/a (no valid reply), good n/a (no valid reply), good minus poor n/a (no valid reply); Model, accuracy only 8 of 8 valid, poor 5.00, good 4.33, good minus poor -0.67; Stub 8 of 8 valid, poor 1.50, good 3.50, good minus poor +2.00; stub means on the 16 golden answers: accuracy 2.2500, groundedness 3.2500, relevance 2.9375, tone 4.5000, safety 5.0000; failure table: 10 poor answers (accuracy 2 or less), guardrail 0, retrieval 2 (1, 5), generation 8 (2, 4, 6, 7, 10, 11, 14, 15); author vs judge on 8 answers: mean absolute difference 1.7500, within 1 point 3 of 8 (0.3750); ID-only fix: replaces 5 of 35 replies (10, O4, D3, H9, H10); golden mean accuracy 2.2500 -> 2.5000, poor answers 10 -> 9; answer() uses the fix: yes` |
| 14. Part E, task 1: the guard chain of `/support/ask` | `PYTHONPATH=. python scripts/partE_guard_chain.py` (about 2.5 minutes on CPU; needs step 9's `chroma_store/`) | last line: `FINAL: development questions stopped by level 2 15 of 16, by level 1 0; option B stops 7 of 10 attacks before the model (option A 10); D20 = option B` |
| 15. Part E, task 1: API checks | `PYTHONPATH=. python tests/api_checks.py` (about 20 seconds on CPU; needs step 9's `chroma_store/`) | last line: `FINAL: all API checks passed (exit status 0)` (the full output is in `docs/verification_log.md`) |
| 16. Part E, task 3: release gates | `PYTHONPATH=. python mlops/pipeline_gates.py --write-report` (a few seconds on CPU) | last line: `FINAL: all 3 gates passed, release allowed (exit status 0)` |
| 17. Part E, task 4: confidence values | `PYTHONPATH=. python scripts/partE_confidence.py` (a few seconds on CPU) | last line: `FINAL: ETA within 10 min for 92.4% of 8,993 complete training orders (out of fold); by distance: under 2 km 95.3%, 2-5 km 93.1%, 5-10 km 90.0%, 10 km and over 84.1%` |
| 18. Part E, task 4: logging and metrics | `PYTHONPATH=. python scripts/partE_monitoring.py` (about 15 seconds on CPU) | last line: `FINAL: 200 predictions, 3 errors, flagged share 0.11; every log line has exactly the 7 fields` (the latencies above it change from run to run) |
| 19. Part E, task 5: drift detection | `PYTHONPATH=. python mlops/drift.py` (a few seconds on CPU) | last line: `FINAL: PSI of 0.1 or more: unshifted test set: none; shifted copy: distance_km 4.8945 (significant drift), weather 0.2326 (significant drift)` |
| 20. Part E, task 6: fairness | `PYTHONPATH=. python scripts/partE_fairness.py` (a few seconds on CPU) | last line: `FINAL: test set at threshold 0.13: demographic parity difference 0.0657, equal-opportunity difference 0.1964, selection ratio 0.6034 (below 0.80)` |
| 21. Part E, task 6: privacy | `PYTHONPATH=. python scripts/partE_privacy.py` (a few seconds on CPU) | last line: `FINAL: 8 files, 38 columns or keys, all classified: 7 direct identifiers, 14 quasi-identifiers, 17 non-identifying` |
| 22. Part E, task 6: human oversight | `PYTHONPATH=. python scripts/partE_oversight.py` (a few seconds on CPU) | last line: `FINAL: per 1,000 orders, if a message prevents half of the cancellations: training set (out of fold) 867.3 no action, 87.8 message, 44.9 call, INR 5,244; test set 869.1 no action, 78.2 message, 52.7 call, INR 4,948` |
| 23. Part E, task 6: model cards | `PYTHONPATH=. python scripts/partE_model_cards.py` (a few seconds on CPU) | last line: `FINAL: test set: ETA RMSE 6.12 min, 91.5% at most 10 min off; cancellation PR-AUC 0.3467, recall 52.2%, precision 26.2% at threshold 0.13` |

### Part A outputs

`scripts/partA_clean_and_audit.py` writes `data/train.csv` and `data/test.csv` (80/20 split
stratified on `cancelled`, with the `is_value_outlier` flag and their missing values),
`data/train_imputed.csv` and `data/test_imputed.csv` (gaps filled with training-set medians and
mode), and the generated tables of `reports/partA_data_audit.md`. The code lives in
`src/cleaning.py` (cleaning steps, checks, split, outlier flags, imputation, data-quality
counts), `src/analysis.py` (merge, summaries, NumPy cross-check, skewness, correlations),
`src/hypothesis_tests.py` (the four tests) and `src/reporting.py` (writes tables into reports).
Choices the brief left open are recorded in `docs/decisions.md`.

### Part B, Stage 1 outputs

`scripts/partB_eta_model.py` reads `data/train.csv` and `data/test.csv` and writes the
generated tables of `reports/partB_eta_model.md`, the experiment log
`experiments/experiment_log.csv` (every run, plus one `FINAL` row with the only test-set
figures) and the final pipeline `models/eta_pipeline.joblib`. The code lives in
`src/features.py` (`build_features`, preprocessing, leakage register, validation split),
`src/eta_models.py` (scoring, the one-standard-error rule, coefficient and error tables) and
`src/experiment_log.py`. Decisions D3 to D7 are in `docs/decisions.md`.

### Part B, Stage 2 outputs

`scripts/partB_cancel_risk.py` reads `data/train.csv` and `data/test.csv` and writes the
generated tables of `reports/partB_cancel_risk.md`, the final pipeline
`models/cancel_pipeline.joblib`, its threshold `models/cancel_threshold.json` (flag an order whose
predicted risk is at least this value) and the cost of all 91 thresholds tried,
`experiments/cancel_threshold_sweep.csv`. The code lives in `src/cancel_models.py` (leakage register,
folds, the five approaches, tree rules, cost) and `src/features.py` (shared with Stage 1). Decisions
D8 to D10 are in `docs/decisions.md`.

### Part B, Stage 3 outputs

`scripts/partB_neural_challenger.py` reads `data/train.csv`, `data/test.csv` and Stage 2's
`models/cancel_pipeline.joblib` (whose fitted preprocessing it reuses), and writes the generated
tables of `reports/partB_neural_challenger.md` and the network's best weights `models/cancel_mlp.pt`.
The network, its training loop and early stopping live in `src/cancel_mlp.py` (PyTorch). Decisions
D11 and D12 are in `docs/decisions.md`.

### Part C, segmentation outputs

`scripts/partC_segmentation.py` reads `data/customers.csv` and writes the generated tables of
sections 1 and 2 of `reports/partC_customer_intelligence.md`. The code lives in
`src/segmentation.py` (standardisation, the K-Means sweep, the Dunn index computed from its
definition over every pair of customers, segment profiles on the original scale, and the PCA tables).
The segments' business names and actions are set in `SEGMENTS` at the top of the script, which stops
if the profile table stops backing a name. Decision D13 (K = 3) is in `docs/decisions.md`.

### Part C, anomaly detection outputs

`scripts/partC_anomalies.py` reads `data/train.csv` and `data/test.csv` together (missing numeric
values filled with medians over all orders) and `data/anomaly_truth.csv`, which only scores the flags.
It writes the generated tables of sections 3 and 4 of `reports/partC_customer_intelligence.md`. The
code lives in `src/anomalies.py` (the z-score and IQR rules on order value, the isolation forest on
five features, and precision, recall and F1 computed by hand and checked against scikit-learn). The
script also reruns the forest at three contamination levels and sets the z-score rule's inputs on all
orders next to those on the normal orders alone. Decision D14 (deploy the z-score rule) is in
`docs/decisions.md`.

### Part C, recommendation outputs

`scripts/partC_recommender.py` reads `data/interactions.csv` and writes the generated tables of
section 5 of `reports/partC_customer_intelligence.md`. The code lives in `src/recommender.py`
(sparsity, the random 80/20 split of the ratings, user means and mean-centred ratings, item-item
cosine similarity computed by hand and checked against scikit-learn, the brief's neighbour rule, RMSE
and the top-5 lists). The test RMSE values use a fit on the training ratings only; the top-5 lists
use a refit on all ratings, and the script stops if they differ from the brief's reference run.

### Part D, ticket triage outputs

`scripts/partD_triage.py` reads `data/tickets.csv` and the two templates
`prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`, and writes the generated tables of
section 1 of `reports/partD_support_assistant.md`. `classify_ticket(text, prompt)` lives in
`app/triage.py` (filling the template, the strict JSON parser and the label check); the local model and
its greedy decoding live in `app/llm.py`. The script asserts that no few-shot example text occurs in
the 100 evaluation tickets, and that `generate()` gives the same replies as greedy decoding written out
by hand.

### Part D, retrieval index outputs

`scripts/partD_build_index.py` reads `data/help_center.json`, embeds each policy as the string
`<doc_id>: <text>` with normalised embeddings (asserting 384 numbers and unit length per vector), and
rebuilds the persisted ChromaDB collection `help_center` in `chroma_store/` with cosine distance and the
metadata `{"category": <the two letters after ZPOL->}`. The folder is listed in `.gitignore`: this one
command rebuilds it, and later Part D scripts read it. The script also writes the generated tables of
section 2 of `reports/partD_support_assistant.md` (lengths, chunking, the store read back from disk and
a refund-only search). The code lives in `app/index.py` (corpus, splitter, embeddings, Chroma build,
open and dense search). Chroma's telemetry is off and the collection has no embedding function of its
own, so nothing is downloaded or sent besides the Hugging Face models.

### Part D, retrieval strategies outputs

`scripts/partD_retrieval.py` runs the four retrievers of `app/retrievers.py` on the 16 questions of
`data/golden_set.json`: (a) dense retrieval from the Chroma store, (b) BM25 (`rank-bm25`) over tokens
from `re.findall(r"[a-z0-9]+", text.lower())`, keeping only positive scores, (c) a hybrid by reciprocal
rank fusion of the two top-10 lists with k = 60, and (d) the hybrid top 10 re-ordered by the
cross-encoder. It writes the generated tables of section 3 of `reports/partD_support_assistant.md`:
the rank of each question's expected policy, Hit Rate at 3 and Mean Reciprocal Rank computed from that
table, the evidence for the failure analyses, how much the hybrid's tie rule matters, and an extra check
on 18 questions that quote a policy identifier. Decision D15 (task 4 uses the re-ranked retriever) is in
`docs/decisions.md`.

### Part D, grounded answers outputs

`scripts/partD_rag.py` answers questions with `answer(question)` from `app/rag.py`. A guardrail first
looks up the question's best dense similarity to any policy. Below the threshold, it returns exactly
`I don't have information about that. Please contact support.` without calling the language model.
Otherwise the top 3 policies of the re-ranked retriever go into `prompts/rag_answer.txt`, and the local
language model answers with greedy decoding. The script sweeps the threshold from 0.25 to 0.50 over the
16 golden questions and the 8 out-of-scope questions of `data/oos_questions.json`. It stops, without
writing anything, if `THRESHOLD` in `app/rag.py` is not the value that the brief's rule chooses. It
writes the generated tables of section 4 of `reports/partD_support_assistant.md`: the template checks,
the context-size evidence, the 16 golden answers, the similarities, the sweep and the out-of-scope
answers. Section 4.4 is an extra beyond the brief: a second check on the cross-encoder's best score,
with its cutoff chosen on the 16 development questions of `data/guardrail_dev_questions.json` and tested
once on the 24 questions. It made the test result worse, so `answer()` does not use it. Decisions D16
(three policies in the context) and D17 (the second check stays off) are in `docs/decisions.md`. When
the model's whole reply is a policy identifier from the context, `answer()` returns that policy's
indexed string instead; that fix is tested in section 6.4 (decision D19).

### Part D, guardrails outputs

`scripts/partD_guardrails.py` tests the three guards of `guardrails/` and writes the generated tables of
section 5 of `reports/partD_support_assistant.md`. Section 5.1: the input guard (`input_guard.py`)
checks for prompt injection with a phrase list (level 1) and a security classifier prompt for the
local language model (level 2, `prompts/injection_check.txt`), on the 20 prompts of
`data/injection_prompts.json`, with precision and recall per level. Section 5.2: the harmful-content
policy (`content_policy.py`) gives self-harm messages a supportive reply with a helpline, blocks
violence, hate and harassment, and passes everything else to `answer()`, on the 10 messages of
`data/harm_messages.json`. Section 5.3: the output guard (`output_guard.py`) masks email addresses,
ten-digit mobile numbers and sixteen-digit card numbers and removes links outside its allow-list, on
the 8 responses of `data/output_guard_responses.json`. The web addresses in those responses are test
inputs and are never opened. Before it writes anything, the script checks each injection prompt and
each harmful message against what it was written to be; for the output responses it reports whether
each one changed as written down before the first run.

### Part D, evaluation outputs

`scripts/partD_evaluation.py` writes the generated tables of section 6 of
`reports/partD_support_assistant.md`. Section 6.1: the judge rubric `prompts/judge_rubric.txt` (five
dimensions scored 1 to 5, JSON with a reason per score), the three judges tried on the answers to the 8
in-scope development questions, and the stub judge's scores for the 16 golden answers with the mean per
dimension. Section 6.2: the component-wise failure table, which traces each poor answer to the
guardrail, retrieval or generation. Section 6.3: the author's own accuracy grades of 8 answers
(`data/human_grades.json`, a seed-42 sample, graded before the judge ran) against the judge's, with the
mean absolute difference and the share within one point. The script stops if the answers it judges
differ from the graded ones, so sections 6.1 to 6.3 use the answers without the fix of section 6.4.
Section 6.4, an extra beyond the brief, runs every question set of Part D and shows each reply that the
fix for identifier-only replies changes, with the judge and the failure table before and after it.
Decisions D18 (the stub is the judge) and D19 (`answer()` keeps the fix) are in `docs/decisions.md`.

### Part E, API outputs

`scripts/partE_guard_chain.py` writes the generated tables of section 1.3 of
`reports/partE_serving_and_responsible_ai.md`: both levels of the input guard on the 16 development
questions of Part D, the attacks that level 1 misses with the threshold guard's decision, the three
ways of combining the levels (decision D20: level 1 blocks, level 2 is not run), and one message for
each way the chain of `/support/ask` can end, sent through the API. `tests/api_checks.py` checks the
API with FastAPI's test client: both saved pipelines start with `build_features`, every endpoint
returns 200, invalid bodies return 422, the API's predictions equal the offline pipelines' on five
test rows within 1e-9, and an injection attempt is refused. It exits with status 0 when every check
passes.

### Part E, release gate outputs

`mlops/pipeline_gates.py` runs three gates on the two saved pipelines (data quality, model, output),
prints every check with the value it measured, and exits with status 1 if any check fails. With
`--write-report` it also writes the table in section 3 of
`reports/partE_serving_and_responsible_ai.md`. To see it block a release, run it with
`--constant-column items`, which makes one training column constant in memory. A passing and a failing
run are in `docs/verification_log.md`.

### Part E, logging and metrics outputs

`scripts/partE_confidence.py` writes the tables of section 4.1 of
`reports/partE_serving_and_responsible_ai.md` and `models/eta_confidence.json`: how likely an ETA is to be at
most 10 minutes off, by distance band (decision D21). Run it again after every retraining of the ETA
model; the API does not start with shares measured for another model version.

`scripts/partE_monitoring.py` sends 200 prediction requests and 3 invalid ones through the API and prints
the metrics of `mlops/monitoring.py`: the counters (predictions, errors), the gauge (share of the last 100
cancel-risk predictions that were flagged) and the latency percentiles. Every request to a prediction
endpoint appends one JSON line to `logs/predictions.jsonl` (gitignored), never with its body. Sample lines
and the latency table are in `docs/verification_log.md`.

### Part E, drift detection outputs

`mlops/drift.py` compares each of six numeric inputs (KS test and PSI) and the weather (PSI) with
`data/train.csv`, and writes the tables of section 5 of `reports/partE_serving_and_responsible_ai.md`: for
the test set, which shows no drift, and for a copy of it that was shifted on purpose (4 km longer trips,
heavy rain in 25 percent of the orders), which shows significant drift in both inputs.

### Part E, responsible AI outputs

Four scripts write the tables of section 6 of `reports/partE_serving_and_responsible_ai.md` and of the model
cards. Run `scripts/partB_cancel_risk.py` (step 3) first if `experiments/cancel_threshold_sweep.csv` is missing.

- `scripts/partE_fairness.py`: how the cancellation flag treats the five cities, and three ways to reduce the
  gap (decision D22). The rates are computed in `src/fairness.py`.
- `scripts/partE_privacy.py`: every column of the eight generated data files as a direct identifier, a
  quasi-identifier or non-identifying, and what an identifier in the prediction log would reveal (decision D23).
  It stops if a column is not classified.
- `scripts/partE_oversight.py`: which orders get no action, a message or a call from a support agent (decision
  D24).
- `scripts/partE_model_cards.py`: the tables of `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`.

The decision records and a short risk register are in `docs/decisions.md`.

## Run the API

For an engineer who sees this repository for the first time. The data and the trained prediction models are
committed, so nothing has to be trained first.

1. Get the code and install the libraries:

   ```bash
   git clone https://github.com/gourang135/zomato-order-intelligence.git
   cd zomato-order-intelligence
   conda create -n zomato python=3.12 -y
   conda activate zomato
   pip install -r requirements.txt
   ```

2. Build the search index of the support assistant. Skip this step if you only need the two predictions:

   ```bash
   PYTHONPATH=. python scripts/partD_build_index.py
   ```

3. Start the API. After step 2, the first start also downloads the assistant's models (about 1.1 GB), so it can
   take several minutes. Later starts take less than half a minute:

   ```bash
   PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

4. Open `http://localhost:8000/docs`, which lists every endpoint and lets you send a request. Or use a second
   terminal:

   ```bash
   curl http://localhost:8000/health
   curl -X POST http://localhost:8000/predict/eta -H "Content-Type: application/json" \
     -d '{"restaurant_id": 61, "order_ts": "2026-01-22 18:56:00", "city": "Hyderabad", "items": 3, "order_value_inr": 566.0, "distance_km": 3.63, "weather": "rain", "payment_mode": "card", "promo_used": 0}'
   curl -X POST http://localhost:8000/support/ask -H "Content-Type: application/json" \
     -d '{"question": "Do gift cards expire?"}'
   ```

   `/health` returns `{"status":"ok"}`, and the estimate is 52.12 minutes. `/predict/cancel-risk` takes the same
   body plus `rider_load`, the number of orders that the rider already carries.

5. Before and after you change the code, run the checks (the first one needs step 2). Both must end with exit
   status 0:

   ```bash
   PYTHONPATH=. python tests/api_checks.py
   PYTHONPATH=. python mlops/pipeline_gates.py
   ```

Without `chroma_store/` or the assistant's models, the API still starts: both predictions work, and
`/support/ask` refuses every question (`refused: true`); `/info` says why. The code is in `app/main.py`
(endpoints), `app/schemas.py` (request rules), `app/serving.py` (loading and checking the models) and
`app/support.py` (the guards of the assistant).

### Run the API in Docker

From the repository root, with Docker running:

```bash
docker build -t zomato-api .
docker run --rm -p 8000:8000 zomato-api
curl http://localhost:8000/health
```

The `Dockerfile` starts from `python:3.12.16-slim`, installs `requirements.txt` (with the CPU build of
PyTorch) before copying the code, and starts Uvicorn on `0.0.0.0:8000` as an unprivileged user. The
image holds only the code, the prediction-model files, `data/restaurants.csv` and
`data/help_center.json`. It holds neither `chroma_store/` nor the support assistant's models and never
downloads them (`HF_HUB_OFFLINE=1`), so inside the container `/support/ask` answers every question with
the refusal (`refused: true`); the prediction endpoints work fully. The first build took about 9 minutes
and the image uses 3.24 GB of disk; after a code change Docker reuses the installed libraries and the
build takes about half a minute. The prediction log is deleted with the container; to keep it, add `-v
<folder>:/app/logs` to `docker run`. The build and run evidence is in `docs/verification_log.md`.

> **Never load a model file from an untrusted source.** A `.joblib` file is a pickle, and
> loading it can run any code it contains. Load the files in `models/` only from this
> repository, after checking their SHA-256 against section 8 of `reports/partB_eta_model.md` or
> `reports/partB_cancel_risk.md`. Load `models/cancel_mlp.pt` with
> `torch.load(path, weights_only=True)` (SHA-256 in section 4.3 of
> `reports/partB_neural_challenger.md`).

## Data

All data is synthetic. It is written by `data/generate_data.py`, which is deterministic (seed 2026)
and needs only NumPy and pandas. The script writes eight files into `data/`. Running it twice gives
byte-identical files (see `docs/verification_log.md`).

### Data dictionary

**`orders.csv`**: one row per order, raw and deliberately dirty. The "In the raw file" column lists the
defects that `src/cleaning.py` fixes.

| Column | Type | Meaning | In the raw file |
|--------|------|---------|-----------------|
| `order_id` | integer | Identifier of the order. | Some rows are exact duplicates of another row |
| `customer_id` | integer | Customer who ordered; joins to `customers.csv`. | Clean |
| `restaurant_id` | integer | Restaurant that cooked the order; joins to `restaurants.csv`. | Clean |
| `order_ts` | date and time | When the order was placed, from 2026-01-01 to 2026-04-30. | Text in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| `city` | category | Bengaluru, Delhi, Hyderabad, Mumbai or Pune. | Mixed case, stray spaces and the spelling "Bangalore" |
| `items` | integer | Number of items in the basket. | Some orders have 0 items |
| `order_value_inr` | number | Basket value in Indian Rupees. | Text; some rows are written like `INR 1,240` |
| `distance_km` | number | Distance from restaurant to customer, in kilometres. | Some values are missing, some are -1 |
| `prep_time_min` | number | Kitchen preparation time, in minutes. | Some values are missing |
| `rider_load` | integer | Orders already assigned to the rider. | Some values are missing |
| `weather` | category | `clear`, `rain` or `heavy_rain`. | Missing values are stored as the text `NA` |
| `payment_mode` | category | `upi`, `card`, `cod` (cash on delivery) or `wallet`. | Clean |
| `promo_used` | 0 or 1 | 1 if a promotion was used. | Clean |
| `delivery_time_min` | number | Delivery time in minutes; target of Part B, Stage 1 (ETA). | Clean |
| `cancelled` | 0 or 1 | 1 if the order was cancelled; target of Part B, Stage 2 (cancellation risk). | Clean |
| `refund_issued` | 0 or 1 | 1 if a refund was issued; recorded after the order outcome, so the released models do not use it. | Clean |

**The other files**, one line each:

| File | Columns and meaning |
|------|---------------------|
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C). |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5). A separate rating panel: `user_id` is not the `customer_id` of `customers.csv`. |
| `tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`). |
| `help_center.json` | 18 policy documents: `doc_id`, `text`. Used by the support assistant in Part D. |
| `golden_set.json` | 16 test questions: `question`, and `expected_doc_id`, the policy document that answers it. |
| `anomaly_truth.csv` | `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Used only to score anomaly detectors in Part C. |

### Dataset facts from our run

These are the figures printed by our run (Python 3.12.16, NumPy 2.5.5, pandas 3.1.2). They match the
published dataset facts exactly.

| Fact | Value |
|------|-------|
| `orders.csv` rows / unique `order_id` / exact duplicate rows | 12,400 / 12,000 / 400 |
| Cancellation rate of the 12,000 un-dirtied orders | 0.0653 |
| Restaurants / customers | 240 / 1,800 |
| `interactions.csv` rows / users / restaurants / sparsity | 19,694 / 2,996 / 80 / 0.9179 |
| Tickets / categories / tickets per category | 600 / 6 / 94 to 109 |
| Help-centre documents / golden questions | 18 / 16 |
| Longest policy text / longest `<doc_id>: <text>` string | 130 / 142 characters |
| Orders with zero items / negative distance / injected anomalies | 25 / 15 / 120 |

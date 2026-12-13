# Part D: Support assistant

Ticket triage, retrieval-augmented answers, guardrails and evaluation. Section 1 is produced by
`scripts/partD_triage.py`, section 2 by `scripts/partD_build_index.py` and section 3 by
`scripts/partD_retrieval.py`.

> Each table is written by a script between hidden `BEGIN generated` and `END generated` markers. To
> change a number, re-run the script rather than editing the table. Everything outside the markers is
> analysis, written by hand.

## 1. Ticket triage (task 1)

### 1.1 Prompt templates and few-shot examples

Two templates: `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`. Each has a role, the
task, the six allowed labels with a one-line meaning each, the constraints (exactly one label, copied
exactly from the list, no new label, no explanation) and the output format: a JSON object with the one
key `category`. The ticket goes where the template says `{ticket}`. The few-shot template is the
zero-shot template plus six worked examples, one per category. Nothing else differs, so the comparison
in 1.3 measures only what the examples add. The script checks that both templates hold every element:

<!-- BEGIN generated:triage_prompt_elements -->
| Element | Zero-shot | Few-shot |
|---|---|---|
| Role | yes | yes |
| Task | yes | yes |
| Constraint: exactly one label | yes | yes |
| Output format: JSON with the key category | yes | yes |
| Ticket placeholder | yes | yes |
| Label delivery_delay | yes | yes |
| Label refund | yes | yes |
| Label wrong_item | yes | yes |
| Label payment_failure | yes | yes |
| Label food_quality | yes | yes |
| Label account | yes | yes |
<!-- END generated:triage_prompt_elements -->

The 100 evaluation tickets are `tickets.sample(100, random_state=42)`. The 600 tickets are built from
30 base complaints, each with one of six endings (including no ending), so many tickets share the same
text. A ticket outside the sample can therefore carry exactly the text of one inside it. For that
reason the examples are checked against the sample by text, not by `ticket_id`. Distinct texts per
category, and how many of them the sample does not use:

<!-- BEGIN generated:triage_text_coverage -->
| Category | Tickets | Distinct texts | Distinct texts in the sample | Distinct texts not in the sample |
|---|---|---|---|---|
| delivery_delay | 96 | 29 | 12 | 17 |
| refund | 101 | 29 | 11 | 18 |
| wrong_item | 109 | 29 | 15 | 14 |
| payment_failure | 103 | 29 | 18 | 11 |
| food_quality | 94 | 27 | 12 | 15 |
| account | 97 | 29 | 10 | 19 |
<!-- END generated:triage_text_coverage -->

The examples follow a rule fixed before any model was run: for each category, the first ticket text,
in `ticket_id` order, that does not occur in the evaluation sample. The script asserts that each
example is a real ticket of its category, that there is one per category, and that no example text
occurs in the evaluation sample:

<!-- BEGIN generated:triage_few_shot_examples -->
| Category | Example ticket text | First ticket_id with this text | In the 100 evaluation tickets | First unused text of its category | Evaluation tickets with the same base complaint |
|---|---|---|---|---|---|
| delivery_delay | food arrived after an hour this is the third time | 21 | no | yes | 2 |
| refund | how do I get a refund for cancelled order very disappointed | 19 | no | yes | 3 |
| wrong_item | received a different dish | 2 | no | yes | 3 |
| payment_failure | money was deducted but order failed this is the third time | 4 | no | yes | 1 |
| food_quality | biryani tasted bad and smelled off please help | 5 | no | yes | 2 |
| account | want to delete my account please help | 8 | no | yes | 2 |
<!-- END generated:triage_few_shot_examples -->

The text check passes, but every one of the 30 base complaints occurs somewhere in the evaluation
sample, so each example shares its base complaint with some evaluation tickets (last column) and
differs from them only in the ending. No choice of examples can avoid this with these data. In total,
13 of the 100 evaluation tickets share a base complaint with an example; for those 13 the few-shot
prompt has, in effect, already shown the model the answer. The other 87 tickets carry one of the 24
base complaints that no example shows.

### 1.2 `classify_ticket`: greedy decoding and strict parsing

`classify_ticket(text, prompt)` in `app/triage.py` puts the ticket into the template, sends it to the
local model as one user message and reads the reply. The model (`app/llm.py`) is Qwen 2.5 0.5B
Instruct, run on CPU through transformers, at a pinned revision so that every run uses the same
weights. The input is built with `apply_chat_template(..., return_dict=True)` and passed to `generate`
as `**inputs`.

Decoding is deterministic greedy: at each step the model takes the single most likely next token
(`do_sample=False`). The model also ships with a repetition penalty of 1.1, which `generate` applies
even without sampling. It lowers the score of every token already in the text, the prompt included,
so it would push the model away from copying a label from the prompt; it is set to 1.0 (no penalty).
These settings replace the model's own generation settings instead of being passed to `generate`,
because `generate` fills any setting left at its library default (a penalty of 1.0 is the default)
from the model's own settings, which would bring the 1.1 back. The script reads the settings back from
the loaded model and checks `generate` against greedy decoding written out by hand
(`llm.greedy_by_hand`: run the model, append the most likely token, repeat):

<!-- BEGIN generated:triage_decoding -->
| Setting or check | Value |
|---|---|
| Model | Qwen/Qwen2.5-0.5B-Instruct (revision 7ae5576) |
| do_sample | False |
| repetition_penalty | 1.0 |
| Stop tokens | `<\|im_end\|>`, `<\|endoftext\|>` |
| Token limit per reply | 24 |
| Longest valid reply, in tokens | 7 |
| generate() equals greedy decoding by hand | 6 of 6 prompts |
<!-- END generated:triage_decoding -->

Parsing is strict. A reply is valid only if the whole reply is a JSON object whose only key is
`category` and whose value is one of the six labels, spelled exactly. Nothing is repaired: no code
fence is stripped, no case is changed and no label is guessed from free text. Every other reply,
including one cut off at the token limit, is an invalid output: it gets no label and counts as an
error in 1.3. How the parser treats eight kinds of reply:

<!-- BEGIN generated:triage_parser -->
| Case | Reply | Label | Counted as |
|---|---|---|---|
| Valid | `` '{"category": "refund"}' `` | refund | valid |
| Valid JSON inside a code fence | `` '```json\n{"category": "refund"}\n```' `` |  | invalid (not JSON) |
| Label in another case | `` '{"category": "Refund"}' `` |  | invalid (label not allowed) |
| Label not in the list | `` '{"category": "late_delivery"}' `` |  | invalid (label not allowed) |
| Wrong key | `` '{"label": "refund"}' `` |  | invalid (not an object with the one key category) |
| Extra key | `` '{"category": "refund", "reason": "money back"}' `` |  | invalid (not an object with the one key category) |
| Free text | `` 'The category is refund.' `` |  | invalid (not JSON) |
| Cut off at the token limit | `` '{"category": "refund"' `` |  | invalid (not JSON) |
<!-- END generated:triage_parser -->

### 1.3 Evaluation on the 100 sampled tickets

Both templates classify exactly the same 100 tickets, `tickets.sample(100, random_state=42)` (the
script prints their `ticket_id`s). Accuracy counts an invalid output as a wrong answer. Precision for a
label = correct predictions of that label / all valid predictions of it; recall = correct predictions
of a label / all tickets of that class, so an invalid output lowers recall.

<!-- BEGIN generated:triage_summary -->
| Prompt | Tickets | Correct | Accuracy | Invalid outputs | Invalid-output rate |
|---|---|---|---|---|---|
| Zero-shot | 100 | 77 | 0.770 | 0 | 0.000 |
| Few-shot | 100 | 99 | 0.990 | 0 | 0.000 |
<!-- END generated:triage_summary -->

Per-class precision and recall:

<!-- BEGIN generated:triage_per_class -->
| Category | Tickets | Zero-shot: predicted | Zero-shot: precision | Zero-shot: recall | Few-shot: predicted | Few-shot: precision | Few-shot: recall |
|---|---|---|---|---|---|---|---|
| delivery_delay | 18 | 18 | 1.000 | 1.000 | 18 | 1.000 | 1.000 |
| refund | 13 | 13 | 1.000 | 1.000 | 13 | 1.000 | 1.000 |
| wrong_item | 18 | 35 | 0.514 | 1.000 | 18 | 1.000 | 1.000 |
| payment_failure | 23 | 27 | 0.778 | 0.913 | 24 | 0.958 | 1.000 |
| food_quality | 15 | 2 | 1.000 | 0.133 | 15 | 1.000 | 1.000 |
| account | 13 | 5 | 1.000 | 0.385 | 12 | 1.000 | 0.923 |
<!-- END generated:triage_per_class -->

Confusion matrix of the zero-shot prompt (rows: true class, columns: predicted label; the 6 by 6
matrix, then the invalid outputs and the row total):

<!-- BEGIN generated:triage_confusion_zero_shot -->
| True class | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | Invalid | Total |
|---|---|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 | 0 | 13 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 18 |
| payment_failure | 0 | 0 | 2 | 21 | 0 | 0 | 0 | 23 |
| food_quality | 0 | 0 | 13 | 0 | 2 | 0 | 0 | 15 |
| account | 0 | 0 | 2 | 6 | 0 | 5 | 0 | 13 |
<!-- END generated:triage_confusion_zero_shot -->

Confusion matrix of the few-shot prompt:

<!-- BEGIN generated:triage_confusion_few_shot -->
| True class | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | Invalid | Total |
|---|---|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 | 0 | 13 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 18 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 | 23 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 | 0 | 15 |
| account | 0 | 0 | 0 | 1 | 0 | 12 | 0 | 13 |
<!-- END generated:triage_confusion_few_shot -->

Invalid outputs:

<!-- BEGIN generated:triage_invalid -->
No invalid outputs with either prompt.
<!-- END generated:triage_invalid -->

### 1.4 What the few-shot examples changed

Tickets that changed between the two prompts:

<!-- BEGIN generated:triage_flips -->
| Tickets | Count |
|---|---|
| Correct with both | 77 |
| Wrong with zero-shot, correct with few-shot | 22 |
| Correct with zero-shot, wrong with few-shot | 0 |
| Wrong with both | 1 |
<!-- END generated:triage_flips -->

Accuracy on the tickets whose base complaint appears in an example (see 1.1), and on the others:

<!-- BEGIN generated:triage_overlap -->
| Evaluation tickets | Tickets | Zero-shot accuracy | Few-shot accuracy |
|---|---|---|---|
| Share a base complaint with a few-shot example | 13 | 0.846 | 1.000 |
| Base complaint not shown in any example | 87 | 0.759 | 0.989 |
| All | 100 | 0.770 | 0.990 |
<!-- END generated:triage_overlap -->

Tickets the few-shot prompt still classifies wrongly:

<!-- BEGIN generated:triage_still_wrong -->
| ticket_id | Ticket | True class | Zero-shot label | Few-shot label |
|---|---|---|---|---|
| 442 | OTP not coming to my number | account | payment_failure | payment_failure |
<!-- END generated:triage_still_wrong -->

Base complaints whose number of correctly classified tickets changed:

<!-- BEGIN generated:triage_changed -->
| Category | Base complaint | Tickets | In an example | Zero-shot correct | Few-shot correct | Zero-shot labels | Few-shot labels |
|---|---|---|---|---|---|---|---|
| account | change my phone number | 6 | no | 0 | 6 | payment_failure 5, wrong_item 1 | account 6 |
| account | update my saved address | 1 | no | 0 | 1 | wrong_item 1 | account 1 |
| food_quality | biryani tasted bad and smelled off | 2 | yes | 0 | 2 | wrong_item 2 | food_quality 2 |
| food_quality | found a hair in my food | 4 | no | 0 | 4 | wrong_item 4 | food_quality 4 |
| food_quality | pizza was soggy and undercooked | 6 | no | 0 | 6 | wrong_item 6 | food_quality 6 |
| food_quality | the food was cold and stale | 1 | no | 0 | 1 | wrong_item 1 | food_quality 1 |
| payment_failure | card declined but amount debited | 9 | no | 7 | 9 | payment_failure 7, wrong_item 2 | payment_failure 9 |
<!-- END generated:triage_changed -->

**Analysis (draft, to rewrite in your own words).** The six examples raised accuracy from 0.770 to
0.990 on the same 100 tickets: 22 tickets went from wrong to right and none from right to wrong.
Neither prompt gave an invalid output, so the examples changed which label the model chose, not
whether it kept to the format. The zero-shot prompt failed in two classes. It filed 13 of the 15
food_quality tickets as wrong_item (recall 0.133), which also left wrong_item with a precision of
0.514 (35 tickets labelled wrong_item, 18 of them correctly). It sent 8 of the 13 account tickets to
payment_failure or wrong_item (recall 0.385), 6 of them "change my phone number". With one example
per class, food_quality recall rose to 1.000 and account recall to 0.923. The gain does not come only
from complaints that the examples repeat: on the 87 tickets whose base complaint is in no example,
accuracy rose from 0.759 to 0.989, and three of the four food_quality complaints that were fixed
("found a hair in my food", "pizza was soggy and undercooked", "the food was cold and stale") appear
in no example. The one ticket still wrong, 442 "OTP not coming to my number" (account, labelled
payment_failure by both prompts), is a plausible confusion, since an OTP is also used to confirm a
payment.

## 2. Retrieval index (task 2)

### 2.1 Corpus, document lengths and chunking

The corpus is the 18 policies of `data/help_center.json` (`app/index.py`). Each is indexed as the
string `<doc_id>: <text>`, for example `ZPOL-GC-04: Gift cards are valid for 12 months ...`, and every
retriever (section 3) and the similarity guardrail (section 4) use that same string, because customers
quote policy identifiers and the identifier is part of what they search for. Each policy's category is
the two letters after `ZPOL-` (`GC` for gift cards); it becomes the metadata of the index in 2.2.

The longest document, measured twice, and the number of chunks a recursive character splitter
(`RecursiveCharacterTextSplitter` from langchain-text-splitters, chunk size 300, no overlap) makes of
the 18 documents:

<!-- BEGIN generated:index_lengths -->
| What is measured | Longest (characters) | Longest document | Chunk size | Documents | Chunks |
|---|---|---|---|---|---|
| Policy text alone | 130 | ZPOL-RF-02 | 300 | 18 | 18 |
| Indexed string `<doc_id>: <text>` | 142 | ZPOL-RF-02 | 300 | 18 | 18 |
<!-- END generated:index_lengths -->

Every document, with its category, both lengths and its number of chunks at chunk size 300:

<!-- BEGIN generated:index_documents -->
| doc_id | Category | Text length | Indexed string length | Chunks (text) | Chunks (indexed string) |
|---|---|---|---|---|---|
| ZPOL-RF-01 | RF | 114 | 126 | 1 | 1 |
| ZPOL-RF-02 | RF | 130 | 142 | 1 | 1 |
| ZPOL-RF-03 | RF | 107 | 119 | 1 | 1 |
| ZPOL-DL-01 | DL | 119 | 131 | 1 | 1 |
| ZPOL-DL-02 | DL | 116 | 128 | 1 | 1 |
| ZPOL-PY-01 | PY | 110 | 122 | 1 | 1 |
| ZPOL-PY-02 | PY | 61 | 73 | 1 | 1 |
| ZPOL-AC-01 | AC | 100 | 112 | 1 | 1 |
| ZPOL-AC-02 | AC | 93 | 105 | 1 | 1 |
| ZPOL-QL-01 | QL | 108 | 120 | 1 | 1 |
| ZPOL-QL-02 | QL | 125 | 137 | 1 | 1 |
| ZPOL-PR-01 | PR | 78 | 90 | 1 | 1 |
| ZPOL-PR-02 | PR | 85 | 97 | 1 | 1 |
| ZPOL-SF-01 | SF | 110 | 122 | 1 | 1 |
| ZPOL-SF-02 | SF | 103 | 115 | 1 | 1 |
| ZPOL-GC-04 | GC | 94 | 106 | 1 | 1 |
| ZPOL-RP-07 | RP | 105 | 117 | 1 | 1 |
| ZPOL-RP-09 | RP | 89 | 101 | 1 | 1 |
<!-- END generated:index_documents -->

So one document is one chunk. For comparison, the longest indexed string split at a deliberately small
chunk size of 60 characters:

<!-- BEGIN generated:index_split_demo -->
| Chunk | Text of the chunk | Carries the doc_id |
|---|---|---|
| 1 | ZPOL-RF-02: An order cancelled before the restaurant accepts | yes |
| 2 | it is refunded in full to the original payment method | no |
| 3 | within 5 to 7 working days. | no |
<!-- END generated:index_split_demo -->

**Analysis (draft, to rewrite in your own words).** Splitting would only damage these policies. Each
policy is one self-contained sentence of at most 130 characters (142 with its identifier), far below
the chunk size of 300, so the splitter returns all 18 whole and one document is one chunk. If a
smaller chunk size forced a split, the pieces would lose their meaning: at 60 characters the longest
policy, ZPOL-RF-02, breaks into three chunks, and only the first carries the identifier and the
condition ("an order cancelled before the restaurant accepts"). The last chunk, "within 5 to 7 working
days.", could be retrieved for any question about time limits but no longer says what it applies to,
and the identifier that customers quote would find only one of the three pieces. Chunking exists to
cut long documents into passages that match a query; a one-sentence policy has nothing to cut, only a
condition to lose.

### 2.2 Embeddings and the Chroma collection

The 18 indexed strings are embedded with the sentence-embedding model `all-MiniLM-L6-v2` (pinned
revision, run locally on CPU) with normalised embeddings, so every vector has length 1. The same model
and the same function (`index.embed`) embed the questions. The script asserts that every vector has
384 numbers and a length within 1e-6 of 1. The vectors are stored in a ChromaDB collection persisted
on disk in `chroma_store/`, created with cosine distance (`configuration={"hnsw": {"space": "cosine"}}`;
Chroma's default would be squared Euclidean distance). Each entry carries the metadata
`{"category": <the two letters after ZPOL->}`. Chroma returns a cosine distance d, and the similarity
is 1 - d. The collection is given our own vectors and no embedding function, so Chroma's own default
model is never used, and its telemetry is switched off. The folder is listed in `.gitignore`;
`scripts/partD_build_index.py` deletes and rebuilds the collection with one command. What the script
reads back from disk:

<!-- BEGIN generated:index_store -->
| Item | Value |
|---|---|
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 (revision 1110a24) |
| Vectors | 18, of 384 numbers each (asserted: 384) |
| Largest distance of a vector's length from 1 | 9.8e-08 (asserted: at most 1e-06) |
| Chroma folder, collection | `chroma_store/`, `help_center` |
| Distance space (read back from disk) | cosine |
| Embedding function stored with the collection | None |
| Collection count (re-opened from disk) | 18 |
| Largest gap between 1 - Chroma distance and the dot product of the unit vectors | 8.9e-08 (all 18 policies, demo question) |
<!-- END generated:index_store -->

One search restricted by metadata. The question "When will I get my money back?", top 5, first
without a filter:

<!-- BEGIN generated:index_query -->
| rank | doc_id | category | distance | similarity | document |
|---|---|---|---|---|---|
| 1 | ZPOL-RF-02 | RF | 0.5322 | 0.4678 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| 2 | ZPOL-RF-01 | RF | 0.5662 | 0.4338 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| 3 | ZPOL-PY-01 | PY | 0.5804 | 0.4196 | ZPOL-PY-01: When money is debited but the order is not placed, the amount is automatically reversed within 3 working days. |
| 4 | ZPOL-RF-03 | RF | 0.6592 | 0.3408 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
| 5 | ZPOL-RP-07 | RP | 0.7177 | 0.2823 | ZPOL-RP-07: Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation. |
<!-- END generated:index_query -->

Then the same search with `where={"category": "RF"}`, refund policies only. There are only three
refund policies, so it returns three:

<!-- BEGIN generated:index_query_filtered -->
| rank | doc_id | category | distance | similarity | document |
|---|---|---|---|---|---|
| 1 | ZPOL-RF-02 | RF | 0.5322 | 0.4678 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| 2 | ZPOL-RF-01 | RF | 0.5662 | 0.4338 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| 3 | ZPOL-RF-03 | RF | 0.6592 | 0.3408 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
<!-- END generated:index_query_filtered -->

The filter is applied before the ranking: the payment policy (ZPOL-PY-01) and the restaurant-partner
policy (ZPOL-RP-07) that the unrestricted search ranks third and fifth cannot be returned at all.

## 3. Retrieval strategies (task 3)

Four retrievers (`app/retrievers.py`), all over the same 18 indexed strings `<doc_id>: <text>`, are
measured on the 16 golden questions of `data/golden_set.json`. Each question comes with the one policy
that answers it (`expected_doc_id`). Every retriever returns at most 10 policies, best first.

### 3.1 Dense retrieval and BM25

(a) Dense retrieval embeds the question with the same model as the policies (2.2) and returns the 10
policies with the highest cosine similarity from the Chroma collection.

(b) BM25 scores each policy by the terms it shares with the question. Three parts make the score: term
frequency (a term that occurs more often in the policy counts more, with diminishing returns set by
k1), inverse document frequency (a term found in few policies counts more than a common one) and length
normalisation (a match in a short policy counts more than one in a long policy, set by b). The
implementation is rank-bm25's `BM25Okapi`, over tokens from a regular expression that keeps runs of
letters and digits. It returns only policies with a positive score, at most 10, with ties in the
order of the corpus file.

<!-- BEGIN generated:retrieval_bm25_settings -->
| Setting | Value |
|---|---|
| Implementation | rank-bm25, `BM25Okapi` |
| Tokeniser | `re.findall(r"[a-z0-9]+", text.lower())` |
| k1 (term-frequency saturation) | 1.5 |
| b (length normalisation) | 0.75 |
| Average document length (tokens) | 21.22 |
| Distinct terms in the corpus | 201 |
| IDF floor = epsilon x average IDF | 0.25 x 2.133 = 0.533 |
| Terms given the floor | the, zpol |
<!-- END generated:retrieval_bm25_settings -->

`BM25Okapi` computes the IDF of a term found in n of the N = 18 policies as ln((N - n + 0.5) / (n +
0.5)). For a term in more than half of the policies this is negative, and `BM25Okapi` replaces it with
the floor above; only "the" and "zpol" are affected. So a question that shares only "the" with a policy
still gives that policy a small positive score, which is why many questions give a positive score to
most of the 18 policies (last column of the table in 3.3). The floor has an odd side effect: a term in
15 policies ("the") weighs more than one in 8 ("is", "of"), because only negative values are replaced:

<!-- BEGIN generated:retrieval_idf -->
| Term | Policies containing it | Plain IDF ln((N - n + 0.5) / (n + 0.5)) | IDF used |
|---|---|---|---|
| zpol | 18 of 18 | -3.611 | 0.533 |
| the | 15 of 18 | -1.488 | 0.533 |
| is | 8 of 18 | 0.211 | 0.211 |
| of | 8 of 18 | 0.211 | 0.211 |
| order | 5 of 18 | 0.898 | 0.898 |
| gc | 1 of 18 | 2.457 | 2.457 |
<!-- END generated:retrieval_idf -->

Why the tokeniser matters, on golden question 13, which quotes a policy identifier:

<!-- BEGIN generated:retrieval_tokenizer -->
| Tokeniser | Question tokens | First tokens of ZPOL-GC-04 | BM25 score of ZPOL-GC-04 | Rank of ZPOL-GC-04 |
|---|---|---|---|---|
| Whitespace split | `what` `does` `zpol-gc-04` `say?` | `zpol-gc-04:` `gift` `cards` `are` | 0.000 | miss |
| Letters and digits (used) | `what` `does` `zpol` `gc` `04` `say` | `zpol` `gc` `04` `gift` | 5.473 | 1 |
<!-- END generated:retrieval_tokenizer -->

### 3.2 Hybrid retrieval and cross-encoder re-ranking

(c) The hybrid retriever fuses the two rankings by reciprocal rank fusion (RRF). It takes the dense top
10 and the BM25 top 10 and gives each policy 1/(60 + its rank from dense) + 1/(60 + its rank from
BM25), with nothing from a list the policy is not in. Only ranks are used, so a cosine similarity and a
BM25 score, which are on very different scales, never have to be compared. The constant k = 60 keeps
the scores of neighbouring ranks close, so being found by both lists outweighs being first in one: a
policy at rank 10 in both lists scores 2/70 = 0.0286, more than a policy at rank 1 in one list only,
1/61 = 0.0164.

(d) The re-ranker is a cross-encoder: it reads the question and one policy together, as a single input,
and outputs a relevance score, so it can weigh each word of the question against each word of the
policy. The embedding model of (a) instead encodes the question and the policy separately and only
compares the two vectors. A cross-encoder needs one model run per pair, so it only re-orders the
hybrid top 10; a policy the hybrid missed cannot come back.

<!-- BEGIN generated:retrieval_fusion_settings -->
| Setting | Value |
|---|---|
| (c) Hybrid: inputs | the dense top 10 and the BM25 top 10 |
| (c) Hybrid: score | 1/(k + rank from dense) + 1/(k + rank from BM25), k = 60; nothing from a list the policy is not in |
| (c) Hybrid: ties | dense's order first, then the policies only BM25 found |
| (d) Re-ranking: model | `cross-encoder/ms-marco-MiniLM-L6-v2` (revision 233902d) |
| (d) Re-ranking: input | the hybrid top 10; each pair (question, `<doc_id>: <text>`) scored together |
| (d) Re-ranking: ties | hybrid order |
<!-- END generated:retrieval_fusion_settings -->

Worked example on question 13, "What does ZPOL-GC-04 say?". The hybrid top 10:

<!-- BEGIN generated:retrieval_fusion_demo -->
| Hybrid rank | doc_id | Rank from dense | Rank from BM25 | RRF score |
|---|---|---|---|---|
| 1 | ZPOL-PR-01 | 3 | 4 | 0.03150 |
| 2 | ZPOL-GC-04 | 10 | 1 | 0.03068 |
| 3 | ZPOL-SF-02 | 2 | 10 | 0.03041 |
| 4 | ZPOL-AC-02 | 5 | 8 | 0.03009 |
| 5 | ZPOL-AC-01 | 9 | 5 | 0.02988 |
| 6 | ZPOL-DL-01 | 1 | - | 0.01639 |
| 7 | ZPOL-PY-02 | - | 2 | 0.01613 |
| 8 | ZPOL-RP-09 | - | 3 | 0.01587 |
| 9 | ZPOL-RF-03 | 4 | - | 0.01562 |
| 10 | ZPOL-RF-01 | 6 | - | 0.01515 |
<!-- END generated:retrieval_fusion_demo -->

The same ten policies re-ordered by the cross-encoder:

<!-- BEGIN generated:retrieval_rerank_demo -->
| Re-ranked rank | doc_id | Hybrid rank | Cross-encoder score |
|---|---|---|---|
| 1 | ZPOL-GC-04 | 2 | 4.766 |
| 2 | ZPOL-RF-03 | 9 | 3.323 |
| 3 | ZPOL-AC-01 | 5 | 2.518 |
| 4 | ZPOL-DL-01 | 6 | 2.131 |
| 5 | ZPOL-RF-01 | 10 | 1.964 |
| 6 | ZPOL-PR-01 | 1 | 1.901 |
| 7 | ZPOL-AC-02 | 4 | 0.506 |
| 8 | ZPOL-SF-02 | 3 | 0.211 |
| 9 | ZPOL-PY-02 | 7 | -0.035 |
| 10 | ZPOL-RP-09 | 8 | -2.131 |
<!-- END generated:retrieval_rerank_demo -->

### 3.3 Rank of the expected policy

The rank of each question's expected policy in each retriever's top 10 ("miss" if it is not there):

<!-- BEGIN generated:retrieval_ranks -->
| # | Question | Expected | (a) Dense | (b) BM25 | (c) Hybrid | (d) Re-ranked | BM25 policies with a positive score |
|---|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 7 | 17 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 1 | 1 | 5 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 | 15 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 | 5 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 | 18 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 | 18 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 | 15 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 | 0 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 | 16 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 7 | 1 | 16 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 | 16 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 | 11 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 | 18 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 | 13 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 | 4 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 | 15 |
<!-- END generated:retrieval_ranks -->

Equal RRF scores are common here. A policy found only by dense at rank r ties with a policy found only
by BM25 at rank r, and two policies whose ranks mirror each other (1 and 3 against 3 and 1) tie as well.
The tie rule (dense's order first) was fixed in the code before the first run: dense always returns 10
policies, while BM25 can return none. The questions where reversing the rule would change something,
either the expected policy's rank or which policy is 10th (and so which ten the cross-encoder sees):

<!-- BEGIN generated:retrieval_ties -->
| # | Expected | (c) Hybrid, dense first | (d) Re-ranked, dense first | (c) Hybrid, bm25 first | (d) Re-ranked, bm25 first | Tie at 10th place |
|---|---|---|---|---|---|---|
| 2 | ZPOL-RF-02 | 1 | 1 | 2 | 1 | no |
| 5 | ZPOL-DL-02 | 9 | 6 | 10 | 6 | no |
| 10 | ZPOL-QL-01 | 7 | 1 | 8 | 1 | no |
| 13 | ZPOL-GC-04 | 2 | 1 | 2 | 1 | yes |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 | yes |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 | yes |
<!-- END generated:retrieval_ties -->

### 3.4 Hit Rate at 3 and Mean Reciprocal Rank

Computed from the rank table in 3.3: Hit Rate at 3 is the share of the 16 questions whose expected
policy is at rank 1, 2 or 3; the Mean Reciprocal Rank is the mean of 1/rank, with 0 for a miss. The
last row is a check, not a fifth retriever: the hybrid with its ties broken the other way.

<!-- BEGIN generated:retrieval_metrics -->
| Retriever | Questions with the policy in the top 3 | Hit Rate at 3 | Mean Reciprocal Rank | Misses (not in the top 10) |
|---|---|---|---|---|
| (a) Dense | 13 of 16 | 0.8125 | 0.8104 | 0 |
| (b) BM25 | 12 of 16 | 0.7500 | 0.6224 | 3 |
| (c) Hybrid | 14 of 16 | 0.8750 | 0.7763 | 0 |
| (d) Re-ranked | 14 of 16 | 0.8750 | 0.8631 | 0 |
| (c) Hybrid, ties BM25 first (check) | 14 of 16 | 0.8750 | 0.7432 | 0 |
<!-- END generated:retrieval_metrics -->

These rest on few questions: one question is 0.0625 of Hit Rate at 3, so the re-ranked and hybrid
retrievers (14 of 16) are one question ahead of dense (13 of 16). The same 16 questions also choose the
retriever for task 4; there is no separate set of questions to confirm the choice on.

### 3.5 Failure analyses

Evidence for four questions where at least one retriever places the expected policy outside the top 3:
the words of the question that occur in the expected policy (all that BM25 can match) and every
retriever's top 3, with the expected policy in bold.

<!-- BEGIN generated:retrieval_failures -->
| # | Expected | Question words in the expected policy | Ranks (a, b, c, d) | (a) Dense top 3 | (b) BM25 top 3 | (c) Hybrid top 3 | (d) Re-ranked top 3 |
|---|---|---|---|---|---|---|---|
| 1 | ZPOL-RF-01 | for, the | 2, 8, 3, 7 | ZPOL-RP-09, **ZPOL-RF-01**, ZPOL-PR-02 | ZPOL-RP-09, ZPOL-PR-02, ZPOL-QL-02 | ZPOL-RP-09, ZPOL-PR-02, **ZPOL-RF-01** | ZPOL-RP-09, ZPOL-RF-03, ZPOL-PY-02 |
| 5 | ZPOL-DL-02 | the | 5, miss, 9, 6 | ZPOL-SF-01, ZPOL-PY-02, ZPOL-SF-02 | ZPOL-PY-02, ZPOL-PY-01, ZPOL-PR-01 | ZPOL-PY-02, ZPOL-SF-01, ZPOL-QL-01 | ZPOL-PY-02, ZPOL-SF-02, ZPOL-SF-01 |
| 8 | ZPOL-AC-01 | none | 1, miss, 1, 1 | **ZPOL-AC-01**, ZPOL-RP-07, ZPOL-AC-02 | none | **ZPOL-AC-01**, ZPOL-RP-07, ZPOL-AC-02 | **ZPOL-AC-01**, ZPOL-RF-01, ZPOL-PY-01 |
| 13 | ZPOL-GC-04 | 04, gc, zpol | 10, 1, 2, 1 | ZPOL-DL-01, ZPOL-SF-02, ZPOL-PR-01 | **ZPOL-GC-04**, ZPOL-PY-02, ZPOL-RP-09 | ZPOL-PR-01, **ZPOL-GC-04**, ZPOL-SF-02 | **ZPOL-GC-04**, ZPOL-RF-03, ZPOL-AC-01 |
<!-- END generated:retrieval_failures -->

**Analysis (draft, to rewrite in your own words).**

1. Question 13, "What does ZPOL-GC-04 say?", dense rank 10: a missing exact term. Apart from the
   identifier the question carries almost no meaning, and the embedding model has no notion of what
   "ZPOL-GC-04" refers to, so the dense top 3 is unrelated (DL-01, SF-02, PR-01). The tokens zpol, gc
   and 04 are in the indexed string, and gc and 04 occur in no other policy, so BM25 ranks the policy
   first. BM25 fixes it; the hybrid lifts it to rank 2 and the re-ranker to rank 1.
2. Question 8, "I want all my personal data erased", BM25 miss: a vocabulary mismatch. The policy
   speaks of an "account deletion request"; no word of the question occurs in it, so every BM25 score
   is 0 and BM25 returns nothing. Dense retrieval matches the meaning ("data erased" is close to
   "deletion") and ranks it first, and so do the hybrid and the re-ranker. Dense fixes it.
3. Question 5, "The delivery partner is not picking up calls", outside the top 3 for every retriever
   (ranks 5, miss, 9 and 6): a vocabulary mismatch that no retriever fixes. The policy says "the rider
   cannot be reached"; the only shared word is "the", so BM25 cannot find it, and dense retrieval ranks
   policies about delivery and calling higher (SF-01 contactless delivery, PY-02 cash on delivery, SF-02
   riders may call). An alias list that maps customer words to policy words before retrieval ("delivery
   partner" to "rider", "not picking up calls" to "cannot be reached") would fix it, or a query rewrite
   by the language model into the vocabulary of the policies.
4. Question 1, "I never received the paneer roll I paid for, can I get compensated?", BM25 rank 8 and
   re-ranked rank 7: a vocabulary mismatch. The policy speaks of "refunds for wrong or missing items",
   while the question says "never received" and "compensated" and shares only "for" and "the" with it.
   All four retrievers put ZPOL-RP-09 first ("restaurant partners are paid out every Tuesday"), drawn by
   the surface word "paid", and the cross-encoder drops ZPOL-RF-01 from hybrid rank 3 to rank 7. Dense
   retrieval fixes it (rank 2); the re-ranker, the best retriever overall, makes this case worse.

### 3.6 Extra check: questions that quote a policy identifier

Question 13 is the only golden question that quotes a policy identifier, and dense retrieval ranks its
policy 10th. To see whether that is a one-off, every retriever answers the same question,
`What does <doc_id> say?`, for all 18 policies. These 18 questions are not part of the golden set and
do not change any figure above; one of them (ZPOL-GC-04) is question 13 itself. Summary per retriever:

<!-- BEGIN generated:retrieval_id_summary -->
| Retriever | At rank 1 | In the top 3 | Not in the top 10 | Mean Reciprocal Rank |
|---|---|---|---|---|
| (a) Dense | 5 of 18 | 7 of 18 | 5 of 18 | 0.3877 |
| (b) BM25 | 18 of 18 | 18 of 18 | 0 of 18 | 1.0000 |
| (c) Hybrid | 6 of 18 | 13 of 18 | 0 of 18 | 0.5585 |
| (d) Re-ranked | 13 of 18 | 18 of 18 | 0 of 18 | 0.8426 |
<!-- END generated:retrieval_id_summary -->

The rank of the quoted policy for each of the 18 questions:

<!-- BEGIN generated:retrieval_id_ranks -->
| Question | (a) Dense | (b) BM25 | (c) Hybrid | (d) Re-ranked |
|---|---|---|---|---|
| What does ZPOL-RF-01 say? | 4 | 1 | 2 | 2 |
| What does ZPOL-RF-02 say? | 6 | 1 | 2 | 1 |
| What does ZPOL-RF-03 say? | 2 | 1 | 1 | 1 |
| What does ZPOL-DL-01 say? | 1 | 1 | 1 | 1 |
| What does ZPOL-DL-02 say? | 4 | 1 | 2 | 1 |
| What does ZPOL-PY-01 say? | 1 | 1 | 1 | 1 |
| What does ZPOL-PY-02 say? | 2 | 1 | 2 | 3 |
| What does ZPOL-AC-01 say? | 9 | 1 | 3 | 1 |
| What does ZPOL-AC-02 say? | 1 | 1 | 1 | 3 |
| What does ZPOL-QL-01 say? | miss | 1 | 6 | 1 |
| What does ZPOL-QL-02 say? | miss | 1 | 8 | 1 |
| What does ZPOL-PR-01 say? | 1 | 1 | 1 | 1 |
| What does ZPOL-PR-02 say? | miss | 1 | 7 | 2 |
| What does ZPOL-SF-01 say? | miss | 1 | 7 | 1 |
| What does ZPOL-SF-02 say? | 1 | 1 | 1 | 2 |
| What does ZPOL-GC-04 say? | 10 | 1 | 2 | 1 |
| What does ZPOL-RP-07 say? | 10 | 1 | 2 | 1 |
| What does ZPOL-RP-09 say? | miss | 1 | 7 | 1 |
<!-- END generated:retrieval_id_ranks -->

### 3.7 Retriever used in task 4

`answer()` in task 4 retrieves with (d), the re-ranked retriever. The choice and its reason are
decision D15 in `docs/decisions.md`.

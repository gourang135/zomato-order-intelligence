# Part D: Support assistant

Ticket triage, retrieval-augmented answers, guardrails and evaluation. Section 1 is produced by
`scripts/partD_triage.py`.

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

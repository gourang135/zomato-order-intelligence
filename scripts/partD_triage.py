"""Part D, task 1: prompt-engineered ticket triage.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_triage.py

Reads data/tickets.csv and the two templates in prompts/, and writes the generated tables of section 1
of reports/partD_support_assistant.md.

Task 1.1 checks the templates and the few-shot examples. Task 1.2 checks the decoding and the parser
of classify_ticket. Task 1.3 classifies the 100 evaluation tickets with both templates and scores them.
The evaluation sample is drawn once, in evaluation_sample(), and the same 100 tickets are used
everywhere. Takes about 7 minutes on CPU.

The model is downloaded on the first run (about 1 GB) into the Hugging Face cache; set HF_HOME to
choose where.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app import llm, triage
from src import reporting

SEED = 42
N_EVAL = 100
REPORT = "reports/partD_support_assistant.md"
TICKETS_PATH = "data/tickets.csv"
ZERO_SHOT = "prompts/triage_zero_shot.txt"
FEW_SHOT = "prompts/triage_few_shot.txt"

# The endings data/generate_data.py adds to the 30 base complaints (the empty ending is not listed).
ENDINGS = [" please help", " this is the third time", " urgent", " order placed yesterday", " very disappointed"]

# Elements every triage template must contain (task 1.1), with the text that shows each one.
REQUIRED = {
    "Role": "Role:",
    "Task": "Task:",
    "Constraint: exactly one label": "exactly one label",
    "Output format: JSON with the key category": '{"category": "<label>"}',
    "Ticket placeholder": triage.PLACEHOLDER,
    **{f"Label {label}": f"- {label}:" for label in triage.LABELS},
}


def evaluation_sample(tickets: pd.DataFrame) -> pd.DataFrame:
    """The 100 evaluation tickets of task 1.3, exactly as the brief draws them."""
    return tickets.sample(N_EVAL, random_state=SEED)


def base_complaint(text: str) -> str:
    """The ticket text without the ending the generator added."""
    for ending in ENDINGS:
        if text.endswith(ending):
            return text[: -len(ending)]
    return text


def element_table(templates: dict[str, str]) -> pd.DataFrame:
    """Which required element each template contains; fails if one is missing."""
    rows = []
    for element, marker in REQUIRED.items():
        row = {"Element": element}
        for name, text in templates.items():
            assert marker in text, f"{name} template is missing: {element}"
            row[name] = "yes"
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_table(tickets: pd.DataFrame, eval_texts: set[str]) -> pd.DataFrame:
    """Per category: tickets, distinct texts, and distinct texts that are not in the evaluation sample."""
    rows = []
    for label in triage.LABELS:
        texts = tickets.loc[tickets["category"] == label, "text"]
        unused = set(texts) - eval_texts
        rows.append({"Category": label, "Tickets": len(texts), "Distinct texts": texts.nunique(),
                     "Distinct texts in the sample": texts.nunique() - len(unused),
                     "Distinct texts not in the sample": len(unused)})
    return pd.DataFrame(rows)


def example_table(examples: list[tuple[str, str]], tickets: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Each few-shot example, checked against the evaluation sample by text."""
    eval_texts = set(sample["text"])
    unused = tickets[~tickets["text"].isin(eval_texts)].sort_values("ticket_id")
    first_unused = unused.groupby("category")["text"].first()
    sample_bases = sample["text"].map(base_complaint)
    rows = []
    for text, label in examples:
        matches = tickets[tickets["text"] == text]
        # The example must be a real ticket text of the category it is shown with.
        assert set(matches["category"]) == {label}, f"'{text}' is not a {label} ticket"
        rows.append({"Category": label, "Example ticket text": text,
                     "First ticket_id with this text": str(matches["ticket_id"].min()),
                     "In the 100 evaluation tickets": "yes" if text in eval_texts else "no",
                     "First unused text of its category": "yes" if first_unused[label] == text else "no",
                     "Evaluation tickets with the same base complaint": int((sample_bases == base_complaint(text)).sum())})
    return pd.DataFrame(rows)


# Replies a model could give, and how the strict parser of classify_ticket treats each one (task 1.2).
PARSER_CASES = [
    ("Valid", '{"category": "refund"}'),
    ("Valid JSON inside a code fence", '```json\n{"category": "refund"}\n```'),
    ("Label in another case", '{"category": "Refund"}'),
    ("Label not in the list", '{"category": "late_delivery"}'),
    ("Wrong key", '{"label": "refund"}'),
    ("Extra key", '{"category": "refund", "reason": "money back"}'),
    ("Free text", "The category is refund."),
    ("Cut off at the token limit", '{"category": "refund"'),
]
N_GREEDY_CHECK = 3  # evaluation tickets whose replies are also decoded by hand, with both templates
INVALID = "invalid"  # the prediction recorded for an invalid output (task 1.3)


def parser_table() -> pd.DataFrame:
    rows = []
    for case, reply in PARSER_CASES:
        label, error = triage.parse_label(reply)
        rows.append({"Case": case, "Reply": f"`` {reply!r} ``", "Label": label or "",
                     "Counted as": "valid" if label else f"invalid ({error})"})
    return pd.DataFrame(rows)


def decoding_table(templates: dict[str, str], sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The decoding settings read from the loaded model, and generate() checked against greedy_by_hand()."""
    tokenizer, model = llm.load()
    config = model.generation_config
    checks = []
    for name, template in templates.items():
        for text in sample["text"].head(N_GREEDY_CHECK):
            prompt = triage.fill_prompt(template, text)
            reply = llm.generate(prompt, max_new_tokens=triage.MAX_NEW_TOKENS)
            by_hand = llm.greedy_by_hand(prompt, max_new_tokens=triage.MAX_NEW_TOKENS)
            checks.append({"Template": name, "Ticket": text, "generate()": reply, "By hand": by_hand,
                           "Same": reply == by_hand})
    checks = pd.DataFrame(checks)
    assert checks["Same"].all(), "generate() is not greedy"
    longest = max(len(tokenizer(f'{{"category": "{label}"}}')["input_ids"]) for label in triage.LABELS)
    settings = pd.DataFrame([
        ("Model", f"{llm.MODEL_ID} (revision {llm.REVISION[:7]})"),
        ("do_sample", str(config.do_sample)),
        ("repetition_penalty", f"{config.repetition_penalty}"),
        # The tokens contain "|", which would split a Markdown table cell, so it is escaped.
        ("Stop tokens", ", ".join(f"`{t.replace('|', chr(92) + '|')}`"
                                  for t in tokenizer.convert_ids_to_tokens(config.eos_token_id))),
        ("Token limit per reply", f"{triage.MAX_NEW_TOKENS}"),
        ("Longest valid reply, in tokens", f"{longest}"),
        ("generate() equals greedy decoding by hand", f"{int(checks['Same'].sum())} of {len(checks)} prompts"),
    ], columns=["Setting or check", "Value"])
    return settings, checks


def classify_sample(template: str, sample: pd.DataFrame) -> pd.DataFrame:
    """classify_ticket on every evaluation ticket: the reply, the label (or INVALID) and the reason.

    Decoding is greedy, so the same text always gets the same reply (task 1.2 checks it). Each distinct
    text is therefore sent to the model once, and its result is used for every ticket with that text:
    78 model calls instead of 100, with the same result. Every one of the 100 tickets is still scored.
    """
    results = {text: triage.classify_ticket(text, template) for text in sample["text"].unique()}
    rows = [results[text] for text in sample["text"]]
    return pd.DataFrame({"reply": [r["reply"] for r in rows],
                         "predicted": [r["category"] or INVALID for r in rows],
                         "error": [r["error"] or "" for r in rows]}, index=sample.index)


def summary_row(name: str, y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Accuracy counts an invalid output as a wrong answer."""
    return {"Prompt": name, "Tickets": len(y_true), "Correct": int((y_true == y_pred).sum()),
            "Accuracy": (y_true == y_pred).mean(), "Invalid outputs": int((y_pred == INVALID).sum()),
            "Invalid-output rate": (y_pred == INVALID).mean()}


def per_class_table(y_true: pd.Series, predictions: dict[str, pd.Series]) -> pd.DataFrame:
    """Precision and recall per label for each prompt.

    Precision = correct predictions of the label / all valid predictions of the label ("n/a" if the
    label was never predicted). Recall = correct predictions of the label / all tickets of that class,
    so an invalid output lowers recall.
    """
    table = pd.DataFrame({"Category": triage.LABELS,
                          "Tickets": [int((y_true == label).sum()) for label in triage.LABELS]})
    for name, y_pred in predictions.items():
        precision, recall, _, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=triage.LABELS, zero_division=np.nan)
        table[f"{name}: predicted"] = [int((y_pred == label).sum()) for label in triage.LABELS]
        table[f"{name}: precision"] = ["n/a" if np.isnan(p) else f"{p:.3f}" for p in precision]
        table[f"{name}: recall"] = [f"{r:.3f}" for r in recall]
    return table


def confusion_table(y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    """The 6 by 6 confusion matrix (rows: true class, columns: predicted label), plus a column of
    invalid outputs and a row total, so each row adds up to the tickets of its class."""
    columns = triage.LABELS + [INVALID]
    matrix = confusion_matrix(y_true, y_pred, labels=columns)[: len(triage.LABELS)]
    table = pd.DataFrame(matrix, columns=[*triage.LABELS, "Invalid"])
    table.insert(0, "True class", triage.LABELS)
    table["Total"] = table[[*triage.LABELS, "Invalid"]].sum(axis=1)
    return table


def label_counts(y_pred: pd.Series) -> str:
    """'refund 3, wrong_item 1': the labels given, most frequent first (ties alphabetical)."""
    counts = y_pred.value_counts()
    counts = counts.sort_index().sort_values(ascending=False, kind="stable")
    return ", ".join(f"{label} {n}" for label, n in counts.items())


def change_tables(sample: pd.DataFrame, zero: pd.Series, few: pd.Series,
                  examples: list[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """What the few-shot examples changed: flips, accuracy by overlap with the examples, and the base
    complaints whose number of correct tickets changed."""
    y_true = sample["category"]
    zero_ok, few_ok = zero == y_true, few == y_true
    flips = pd.DataFrame([
        ("Correct with both", int((zero_ok & few_ok).sum())),
        ("Wrong with zero-shot, correct with few-shot", int((~zero_ok & few_ok).sum())),
        ("Correct with zero-shot, wrong with few-shot", int((zero_ok & ~few_ok).sum())),
        ("Wrong with both", int((~zero_ok & ~few_ok).sum())),
    ], columns=["Tickets", "Count"])

    bases = sample["text"].map(base_complaint)
    example_bases = {base_complaint(text) for text, _ in examples}
    shares = bases.isin(example_bases)
    overlap = pd.DataFrame([
        {"Evaluation tickets": name, "Tickets": int(mask.sum()),
         "Zero-shot accuracy": zero_ok[mask].mean(), "Few-shot accuracy": few_ok[mask].mean()}
        for name, mask in [("Share a base complaint with a few-shot example", shares),
                           ("Base complaint not shown in any example", ~shares),
                           ("All", shares | ~shares)]])

    rows = []
    for (label, base), group in sample.groupby(["category", bases]):
        idx = group.index
        if zero_ok[idx].sum() != few_ok[idx].sum():
            rows.append({"Category": label, "Base complaint": base, "Tickets": len(idx),
                         "In an example": "yes" if base in example_bases else "no",
                         "Zero-shot correct": int(zero_ok[idx].sum()), "Few-shot correct": int(few_ok[idx].sum()),
                         "Zero-shot labels": label_counts(zero[idx]), "Few-shot labels": label_counts(few[idx])})
    changed = pd.DataFrame(rows).sort_values(["Category", "Base complaint"]) if rows else pd.DataFrame()
    return flips, overlap, changed


def still_wrong_table(sample: pd.DataFrame, zero: pd.Series, few: pd.Series) -> pd.DataFrame:
    """The tickets the few-shot prompt still classifies wrongly, with both prompts' labels."""
    wrong = sample.index[few != sample["category"]]
    return pd.DataFrame({"ticket_id": sample.loc[wrong, "ticket_id"].astype(str), "Ticket": sample.loc[wrong, "text"],
                         "True class": sample.loc[wrong, "category"], "Zero-shot label": zero[wrong],
                         "Few-shot label": few[wrong]})


def main() -> None:
    tickets = pd.read_csv(TICKETS_PATH)
    sample = evaluation_sample(tickets)
    eval_texts = set(sample["text"])
    templates = {"Zero-shot": triage.load_prompt(ZERO_SHOT), "Few-shot": triage.load_prompt(FEW_SHOT)}

    # Task 1.1: both templates hold every required element.
    elements = element_table(templates)

    # Task 1.1: six worked examples, one per category, none of them in the evaluation sample by text.
    assert triage.few_shot_examples(templates["Zero-shot"]) == [], "the zero-shot template has examples"
    examples = triage.few_shot_examples(templates["Few-shot"])
    assert sorted(label for _, label in examples) == sorted(triage.LABELS), "need one example per category"
    overlap = [text for text, _ in examples if text in eval_texts]
    assert not overlap, f"few-shot examples found in the evaluation sample: {overlap}"

    coverage = coverage_table(tickets, eval_texts)
    assert coverage["Distinct texts not in the sample"].min() >= 6
    example_rows = example_table(examples, tickets, sample)

    reporting.write_section(REPORT, "triage_prompt_elements", reporting.to_markdown(elements))
    reporting.write_section(REPORT, "triage_text_coverage", reporting.to_markdown(coverage))
    reporting.write_section(REPORT, "triage_few_shot_examples", reporting.to_markdown(example_rows))

    # Task 1.2: deterministic greedy decoding and the strict parser of classify_ticket.
    parser = parser_table()
    settings, checks = decoding_table(templates, sample)
    reporting.write_section(REPORT, "triage_decoding", reporting.to_markdown(settings))
    reporting.write_section(REPORT, "triage_parser", reporting.to_markdown(parser))

    # Task 1.3: both templates on exactly the same 100 tickets.
    assert len(sample) == N_EVAL and sample["ticket_id"].is_unique
    y_true = sample["category"]
    results = {"Zero-shot": classify_sample(templates["Zero-shot"], sample),
               "Few-shot": classify_sample(templates["Few-shot"], sample)}
    predictions = {name: result["predicted"] for name, result in results.items()}
    summary = pd.DataFrame([summary_row(name, y_true, y_pred) for name, y_pred in predictions.items()])
    per_class = per_class_table(y_true, predictions)
    confusion = {name: confusion_table(y_true, y_pred) for name, y_pred in predictions.items()}
    invalid = pd.concat([result.loc[result["predicted"] == INVALID].assign(Prompt=name)
                         for name, result in results.items()])
    invalid = pd.DataFrame({"Prompt": invalid["Prompt"], "ticket_id": sample.loc[invalid.index, "ticket_id"].astype(str),
                            "Ticket": sample.loc[invalid.index, "text"],
                            "Reply": [f"`` {r!r} ``" for r in invalid["reply"]], "Reason": invalid["error"]})
    flips, overlap, changed = change_tables(sample, predictions["Zero-shot"], predictions["Few-shot"], examples)
    still_wrong = still_wrong_table(sample, predictions["Zero-shot"], predictions["Few-shot"])

    reporting.write_section(REPORT, "triage_summary", reporting.to_markdown(summary, decimals=3))
    reporting.write_section(REPORT, "triage_per_class", reporting.to_markdown(per_class))
    reporting.write_section(REPORT, "triage_confusion_zero_shot", reporting.to_markdown(confusion["Zero-shot"]))
    reporting.write_section(REPORT, "triage_confusion_few_shot", reporting.to_markdown(confusion["Few-shot"]))
    reporting.write_section(REPORT, "triage_invalid",
                            reporting.to_markdown(invalid) if len(invalid) else "No invalid outputs with either prompt.")
    reporting.write_section(REPORT, "triage_flips", reporting.to_markdown(flips))
    reporting.write_section(REPORT, "triage_overlap", reporting.to_markdown(overlap, decimals=3))
    reporting.write_section(REPORT, "triage_changed",
                            reporting.to_markdown(changed) if len(changed) else "No base complaint changed.")
    reporting.write_section(REPORT, "triage_still_wrong",
                            reporting.to_markdown(still_wrong) if len(still_wrong) else "None.")

    n_bases = tickets["text"].map(base_complaint).nunique()
    n_bases_sample = sample["text"].map(base_complaint).nunique()
    print(f"tickets: {len(tickets)}, distinct texts: {tickets['text'].nunique()}, "
          f"base complaints: {n_bases}")
    print(f"evaluation sample: {len(sample)} tickets, {len(eval_texts)} distinct texts, "
          f"{n_bases_sample} of {n_bases} base complaints")
    print()
    print(elements.to_string(index=False))
    print()
    print(coverage.to_string(index=False))
    print()
    print(example_rows.to_string(index=False))
    print("evaluation tickets that share a base complaint with an example:",
          example_rows["Evaluation tickets with the same base complaint"].sum())
    print()
    print(settings.to_string(index=False))
    print()
    print(checks.to_string(index=False))
    print()
    print(parser.drop(columns="Reply").assign(Reply=[repr(r) for _, r in PARSER_CASES]).to_string(index=False))
    print()
    print("evaluation ticket_ids (sample order):", " ".join(map(str, sample["ticket_id"])))
    print(f"model calls per prompt: {sample['text'].nunique()} distinct texts for {len(sample)} tickets")
    print()
    print(summary.to_string(index=False))
    print()
    print(per_class.to_string(index=False))
    for name, table in confusion.items():
        print(f"\n{name} confusion matrix (rows: true class, columns: predicted)")
        print(table.to_string(index=False))
    print()
    print(invalid.to_string(index=False) if len(invalid) else "No invalid outputs with either prompt.")
    print()
    print(flips.to_string(index=False))
    print()
    print(overlap.to_string(index=False))
    print()
    print(changed.to_string(index=False) if len(changed) else "No base complaint changed.")
    print()
    print(still_wrong.to_string(index=False) if len(still_wrong) else "No ticket is wrong with the few-shot prompt.")
    print()
    z, f = summary.set_index("Prompt").loc["Zero-shot"], summary.set_index("Prompt").loc["Few-shot"]
    print(f"FINAL: zero-shot accuracy {z['Accuracy']:.3f} (invalid {z['Invalid-output rate']:.3f}), "
          f"few-shot accuracy {f['Accuracy']:.3f} (invalid {f['Invalid-output rate']:.3f}) "
          f"on the same {len(sample)} tickets")


if __name__ == "__main__":
    main()

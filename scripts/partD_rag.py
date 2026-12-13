"""Part D, task 4: grounded answers and the similarity-threshold guardrail.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_rag.py

Needs the Chroma store built by scripts/partD_build_index.py. Reads data/golden_set.json and
data/oos_questions.json, and writes the generated tables of section 4 of
reports/partD_support_assistant.md.

Section 4.1 checks the answer template and measures, for several context sizes, how many golden
questions would have their expected policy in the context. Section 4.3 sweeps the guardrail threshold
over the 16 golden and the 8 out-of-scope questions and chooses it by the brief's rule; the script
stops, before writing anything, if THRESHOLD in app/rag.py differs from the chosen value. Sections 4.2
and 4.3 then answer all 24 questions with answer() from app/rag.py. Takes about 2 minutes on CPU.
"""
import json
import re

import pandas as pd

from app import llm, rag, retrievers
from src import reporting

REPORT = "reports/partD_support_assistant.md"
GOLDEN_PATH = "data/golden_set.json"
OOS_PATH = "data/oos_questions.json"
CONTEXT_SIZES = [1, 2, 3, 5, 10]
EXAMPLE_QUESTION = 3  # its expected policy is the re-ranked retriever's second, not its first
DO_NOT_KNOW = re.compile(r"\b(?:do not|don['’]t) know\b", re.IGNORECASE)

# The out-of-scope file (task 4.2): 8 questions, at least 3 of each type.
N_OOS = 8
OOS_TYPES = ["near-domain", "far-domain"]
MIN_PER_TYPE = 3
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
BRIEF_REFUSAL = "I don't have information about that. Please contact support."  # the brief's words
SHOWN_DECIMALS = 4  # similarities are shown with 4 decimals

# Elements the answer template must contain (task 4.1), with the text that shows each one.
REQUIRED = {
    "Role: policy assistant": "Role: You are a policy assistant",
    "Instruction, in the brief's words": rag.INSTRUCTION,
    "Retrieved context": "Context:\n{context}",
    "Question": "Question: {question}",
}


def load_golden(path: str = GOLDEN_PATH) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        golden = pd.DataFrame(json.load(f))
    golden.insert(0, "#", range(1, len(golden) + 1))
    return golden


def load_oos(golden: pd.DataFrame, path: str = OOS_PATH) -> pd.DataFrame:
    """The out-of-scope questions, checked against the brief: 8 distinct questions, each marked
    near-domain or far-domain, at least 3 of each, none of them a golden question."""
    with open(path, encoding="utf-8") as f:
        oos = pd.DataFrame(json.load(f))
    assert list(oos.columns) == ["question", "type"], f"{path}: each entry needs exactly question and type"
    assert len(oos) == N_OOS, f"{path}: expected {N_OOS} questions, found {len(oos)}"
    assert oos["type"].isin(OOS_TYPES).all(), f"{path}: type must be one of {OOS_TYPES}"
    for kind in OOS_TYPES:
        assert (oos["type"] == kind).sum() >= MIN_PER_TYPE, f"{path}: fewer than {MIN_PER_TYPE} {kind} questions"
    assert oos["question"].is_unique, f"{path}: a question appears twice"
    assert not set(oos["question"]) & set(golden["question"]), f"{path}: a golden question is listed"
    oos.insert(0, "#", [f"O{i}" for i in range(1, len(oos) + 1)])
    return oos


def cell(text: str) -> str:
    """Text made safe for a Markdown table cell: a | would end the cell, a line break the row."""
    return text.replace("|", "\\|").replace("\n", "<br>")


def element_table(template: str) -> pd.DataFrame:
    """Which required element the template contains; fails if one is missing."""
    rows = []
    for element, marker in REQUIRED.items():
        assert marker in template, f"{rag.PROMPT_PATH} is missing: {element}"
        rows.append({"Element": element, "Text that shows it": f"`` {cell(repr(marker))} ``", "Present": "yes"})
    return pd.DataFrame(rows)


def context_table(golden: pd.DataFrame, template: str) -> pd.DataFrame:
    """For each context size k: the golden questions whose expected policy is among the k best policies
    of the re-ranked retriever, and the length of the prompt the model reads."""
    ranked = [retrievers.rerank(question)["doc_id"].tolist() for question in golden["question"]]
    rows = []
    for k in CONTEXT_SIZES:
        missing = [str(n) for n, expected, ids in zip(golden["#"], golden["expected_doc_id"], ranked)
                   if expected not in ids[:k]]
        tokens = pd.Series([llm.prompt_tokens(rag.fill_prompt(template, rag.build_context(ids[:k]), question))
                            for question, ids in zip(golden["question"], ranked)])
        rows.append({"Policies in the context": k,
                     "Expected policy in the context": f"{len(golden) - len(missing)} of {len(golden)}",
                     "Questions without it": ", ".join(missing) or "none",
                     "Prompt tokens, mean": float(tokens.mean()), "Prompt tokens, longest": int(tokens.max()),
                     "Used by answer()": "yes" if k == rag.CONTEXT_K else ""})
    return pd.DataFrame(rows)


def example_prompt(golden: pd.DataFrame, template: str) -> str:
    question = golden.loc[golden["#"] == EXAMPLE_QUESTION, "question"].item()
    prompt, _ = rag.build_prompt(question, template=template)
    return f"```text\n{prompt}\n```"


def similarities(golden: pd.DataFrame, oos: pd.DataFrame) -> pd.DataFrame:
    """All 24 questions with their nearest policy by dense retrieval and its cosine similarity."""
    questions = pd.concat([golden.assign(Set="golden")[["Set", "#", "question"]],
                           oos.rename(columns={"type": "Set"})[["Set", "#", "question"]]], ignore_index=True)
    nearest = [retrievers.dense(question, k=1).iloc[0] for question in questions["question"]]
    questions["Nearest policy"] = [hit["doc_id"] for hit in nearest]
    questions["Top similarity"] = [float(hit["score"]) for hit in nearest]
    # Shown with 4 decimals: a similarity that close to a threshold would look equal to it.
    for value in questions["Top similarity"]:
        for threshold in THRESHOLDS:
            assert abs(value - threshold) >= 0.5 * 10 ** -SHOWN_DECIMALS, \
                f"similarity {value} rounds to the threshold {threshold}: show more decimals"
    questions["in_scope"] = questions["Set"] == "golden"
    return questions


def sweep_table(sims: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """For each threshold: golden questions answered, out-of-scope questions refused, and the combined
    correct-behaviour rate. Chosen: the highest combined rate, and on ties the lower threshold."""
    golden, oos = sims[sims["in_scope"]], sims[~sims["in_scope"]]
    rows = []
    for threshold in THRESHOLDS:
        answered = int((~golden["Top similarity"].map(lambda s: rag.refuses(s, threshold))).sum())
        refused = int(oos["Top similarity"].map(lambda s: rag.refuses(s, threshold)).sum())
        rows.append({"Threshold": threshold, "Golden answered": f"{answered} of {len(golden)}",
                     "Golden answered, share": answered / len(golden),
                     "Out-of-scope refused": f"{refused} of {len(oos)}",
                     "Out-of-scope refused, share": refused / len(oos),
                     "correct": answered + refused,
                     "Combined correct-behaviour rate": (answered + refused) / len(sims)})
    sweep = pd.DataFrame(rows)
    # Counts are whole numbers, so ties are exact. The stable sort keeps the lower threshold first.
    chosen = float(sweep.sort_values("correct", ascending=False, kind="stable")["Threshold"].iloc[0])
    sweep["Chosen"] = ["yes" if t == chosen else "" for t in sweep["Threshold"]]
    sweep["Threshold"] = sweep["Threshold"].map(lambda t: f"{t:.2f}")
    return sweep.drop(columns="correct"), chosen


def similarity_table(sims: pd.DataFrame, threshold: float) -> pd.DataFrame:
    refused = sims["Top similarity"].map(lambda s: rag.refuses(s, threshold))
    correct = refused != sims["in_scope"]  # golden questions should pass, out-of-scope ones be refused
    return sims.drop(columns="in_scope").rename(columns={"question": "Question"}).assign(**{
        f"At {threshold:.2f}": refused.map({True: "refused", False: "answered"}),
        "Correct behaviour": correct.map({True: "yes", False: "no"})})


def answer_rows(questions: pd.DataFrame) -> list[dict]:
    """answer() on each question, with what it did on the way; a refusal must be the exact text."""
    rows = []
    for n, question in zip(questions["#"], questions["question"]):
        details = rag.answer_with_details(question)
        if details["refused"]:
            assert details["answer"] == BRIEF_REFUSAL, "the refusal is not the brief's text"
        rows.append({"#": n, **details})
    return rows


def answer_table(golden: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """The golden answers, with the guardrail outcome and the policies put into the context."""
    table = []
    for row, expected in zip(rows, golden["expected_doc_id"]):
        table.append({"#": row["#"], "Question": row["question"], "Expected": expected,
                      "Guardrail": "refused" if row["refused"] else "answered",
                      "Context, best first": ", ".join(row["context_ids"]),
                      "Expected in the context": "n/a" if row["refused"]
                      else "yes" if expected in row["context_ids"] else "no",
                      "Answer": row["answer"], "Reply tokens": row["tokens"],
                      "Ended by itself": "yes" if row["ended"] else "no"})
    return pd.DataFrame(table)


def oos_answer_table(oos: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """The out-of-scope answers: the exact refusal, or, if the guardrail let one through, the model's
    answer and the policies it was given."""
    return pd.DataFrame([{"#": row["#"], "Type": kind, "Question": row["question"],
                          "Top similarity": row["similarity"],
                          "Guardrail": "refused" if row["refused"] else "answered",
                          "Context, best first": ", ".join(row["context_ids"]), "Answer": row["answer"]}
                         for row, kind in zip(rows, oos["type"])])


def summary_table(answers: pd.DataFrame) -> pd.DataFrame:
    def numbers(mask: pd.Series) -> str:
        return ", ".join(str(n) for n in answers.loc[mask, "#"]) or "none"

    refused = answers["Guardrail"] == "refused"
    in_context = answers["Expected in the context"] == "yes"
    do_not_know = answers["Answer"].str.contains(DO_NOT_KNOW)
    cut_off = answers["Ended by itself"] == "no"
    longest = answers["Reply tokens"].max()
    rows = [
        ("Golden questions", f"{len(answers)}", ""),
        (f"Refused by the guardrail (threshold {rag.THRESHOLD:.2f})", f"{refused.sum()}", numbers(refused)),
        (f"Answered with the expected policy in the context (top {rag.CONTEXT_K})", f"{in_context.sum()}",
         "answered without it: " + numbers(~in_context & ~refused)),
        ('Answers that say they "do not know" or "don\'t know"', f"{do_not_know.sum()}", numbers(do_not_know)),
        (f"Answers cut off at the limit of {rag.MAX_NEW_TOKENS} new tokens", f"{cut_off.sum()}", numbers(cut_off)),
        ("Longest answer, in tokens", f"{longest}", numbers(answers["Reply tokens"] == longest)),
    ]
    return pd.DataFrame(rows, columns=["Measure", "Value", "Questions"])


def main() -> None:
    golden = load_golden()
    oos = load_oos(golden)
    sims = similarities(golden, oos)
    sweep, chosen = sweep_table(sims)
    if rag.THRESHOLD != chosen:
        print(sweep.to_string(index=False))
        raise SystemExit(f"app/rag.py has THRESHOLD = {rag.THRESHOLD}, but the sweep chooses {chosen:.2f}: "
                         "set it and run again (nothing was written)")
    sim_table = similarity_table(sims, chosen)

    template = rag.load_prompt()
    elements = element_table(template)
    sizes = context_table(golden, template)
    example = example_prompt(golden, template)
    golden_rows = answer_rows(golden)
    oos_rows = answer_rows(oos)
    answers = answer_table(golden, golden_rows)
    oos_answers = oos_answer_table(oos, oos_rows)
    summary = summary_table(answers)
    refusals = [row for row in golden_rows + oos_rows if row["refused"]]
    checks = pd.DataFrame([
        ("The refusal in app/rag.py is the brief's text exactly", "yes" if rag.REFUSAL == BRIEF_REFUSAL else "no"),
        ("Refused questions whose answer is exactly that text", f"{len(refusals)} of {len(refusals)}"),
        ("Refused questions that were sent to the language model",
         f"{sum(row['prompt'] is not None for row in refusals)}"),
    ], columns=["Check", "Result"])
    assert rag.REFUSAL == BRIEF_REFUSAL

    reporting.write_section(REPORT, "rag_prompt_elements", reporting.to_markdown(elements))
    reporting.write_section(REPORT, "rag_prompt_example", example)
    reporting.write_section(REPORT, "rag_context_size", reporting.to_markdown(sizes, decimals=1))
    reporting.write_section(REPORT, "rag_summary", reporting.to_markdown(summary))
    reporting.write_section(REPORT, "rag_answers",
                            reporting.to_markdown(answers.assign(Answer=answers["Answer"].map(cell))))
    reporting.write_section(REPORT, "rag_oos_questions", reporting.to_markdown(oos[["#", "type", "question"]]
                                                                              .rename(columns={"type": "Type", "question": "Question"})))
    reporting.write_section(REPORT, "rag_similarities", reporting.to_markdown(sim_table, decimals=SHOWN_DECIMALS))
    reporting.write_section(REPORT, "rag_sweep", reporting.to_markdown(sweep, decimals=4))
    reporting.write_section(REPORT, "rag_refusal_checks", reporting.to_markdown(checks))
    reporting.write_section(REPORT, "rag_oos_answers",
                            reporting.to_markdown(oos_answers.assign(Answer=oos_answers["Answer"].map(cell)),
                                                  decimals=SHOWN_DECIMALS))

    print(elements.to_string(index=False))
    print()
    print(sizes.to_string(index=False))
    print()
    print(f"question {EXAMPLE_QUESTION}: the filled prompt")
    print(example)
    print()
    print(sim_table.drop(columns="Question").to_string(index=False))
    print()
    print(sweep.to_string(index=False))
    print()
    print(checks.to_string(index=False))
    print()
    for table in (answers, oos_answers):
        for _, row in table.iterrows():
            print(f"[{row['#']}] {row['Question']}")
            print(f"    guardrail: {row['Guardrail']}; context: {row['Context, best first'] or '-'}")
            print(f"    answer: {row['Answer']}")
        print()
    print(summary.to_string(index=False))
    print()
    best = sweep.loc[sweep["Chosen"] == "yes"].iloc[0]
    values = summary.set_index("Measure")["Value"]
    print(f"FINAL: threshold {chosen:.2f} chosen (combined rate {best['Combined correct-behaviour rate']:.4f}: "
          f"golden answered {best['Golden answered']}, out-of-scope refused {best['Out-of-scope refused']}); "
          f"{len(answers)} golden answers (top {rag.CONTEXT_K} re-ranked policies as context): {values.iloc[1]} refused by the "
          f"guardrail, {values.iloc[2]} answered with the expected policy in the context, {values.iloc[3]} say they "
          f"do not know, {values.iloc[4]} cut off at {rag.MAX_NEW_TOKENS} new tokens")


if __name__ == "__main__":
    main()

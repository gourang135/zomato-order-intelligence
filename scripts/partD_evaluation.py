"""Part D, task 6: evaluation of the assistant.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_evaluation.py

Writes the generated tables of section 6 of reports/partD_support_assistant.md.

Section 6.1: the rubric's required elements and worked examples; the three judges tried on the answers
to the 8 in-scope development questions (the model with the rubric, the model with an accuracy-only
prompt, the overlap stub); the stub's rules; and the stub's scores for the answers to the 16 golden
questions, with the mean per dimension.

Section 6.2: the component-wise failure table. For each golden question: the threshold guardrail's
outcome, whether retrieval put the expected policy into the context (hit at 3), and the judge's accuracy
score; each poor answer (accuracy 1 or 2) is traced to the first stage that failed.

Section 6.3: the user's own accuracy grades of 8 answers against the judge's accuracy: the mean absolute
difference and the share within one point. The user's own accuracy grades of 8 answers
(data/human_grades.json) were written down before the judge ran on the golden answers; the script
checks that the answers it judges are exactly the ones graded. Sections 6.1 to 6.3 always use the
answers without the ID-only fix, because the grades and decision D18 belong to them.

Section 6.4 (an extra beyond the brief): the fix for replies that are a policy identifier alone
(ID_FALLBACK in app/rag.py). Every question set of Part D is answered once; for each reply the script
shows what the fix would make of it, and the judge and the failure table on the golden answers before
and after.
Takes about 6 minutes on CPU.
"""
import json
import re

import pandas as pd

from app import judge, llm, rag, retrievers
from guardrails import content_policy
from src import reporting

REPORT = "reports/partD_support_assistant.md"
GOLDEN_PATH = "data/golden_set.json"
DEV_PATH = "data/guardrail_dev_questions.json"
HUMAN_PATH = "data/human_grades.json"
OOS_PATH = "data/oos_questions.json"
HARM_PATH = "data/harm_messages.json"
ACCURACY_ONLY_PATH = "prompts/judge_accuracy_only.txt"
ACCURACY_ONLY_TOKENS = 64
N_HUMAN = 8
SEED = 42  # the 8 graded answers are golden.sample(N_HUMAN, random_state=SEED)
WITHIN = 1  # "within one point": the judge's score and the grade differ by at most 1
MEAN_DECIMALS = 4  # a mean of 16 whole numbers is a multiple of 1/16, exact to 4 decimals

# Elements the rubric must contain, with the text that shows each one.
REQUIRED = {
    "Role": "Role:",
    **{f"Dimension: {dim}": f"- {dim}:" for dim in judge.DIMENSIONS},
    "Scale 1 to 5": "each from 1 (worst) to 5 (best)",
    "A short reason per score": "a reason of one short sentence",
    "Output format: one JSON object": "exactly one JSON object and nothing else",
    **{f"Placeholder {{{name}}}": f"{{{name}}}" for name in ["question", "reference", "context", "answer"]},
}
_EXAMPLE = re.compile(r"^Question: (.+)\n(?:.+\n)*?Judgement: (\{.+\})$", re.MULTILINE)

# Claude's reading of the answers to the 8 in-scope development questions, made while the first model
# trial was being checked, with the exact answer each reading is about. Used only to compare the judges.
DEV_READING = {
    "ZPOL-SF-01": ("No, the rider cannot leave your food at the door without handing it to you.",
                   "poor: says the opposite of the policy"),
    "ZPOL-SF-02": ("The rider called to confirm the address before pickup for safety reasons.", "good"),
    "ZPOL-RF-01": ("ZPOL-RF-01", "poor: only the policy identifier"),
    "ZPOL-DL-01": ("If your delivery is very late, you will receive a delay credit of INR 75.", "good"),
    "ZPOL-PY-01": ("When the order is not placed, the amount is automatically reversed within 3 working days.",
                   "good"),
    "ZPOL-AC-01": ("ZPOL-AC-01 states that an account deletion request is completed within 30 days.", "good"),
    "ZPOL-GC-04": ("Yes, gift cards expire after 12 months from the date of purchase.", "good"),
    "ZPOL-RP-07": ("To dispute a cancelled order, submit a form ZF-330 within 48 hours of the cancellation.", "good"),
}
JUDGES = ["Model, rubric", "Model, accuracy only", "Stub"]

# How the stub scores each dimension (app/judge.py, stub_judge).
_BANDS = ", ".join(f"at least {low:.0%} -> {score}" for low, score in judge.BANDS) + ", less -> 1"
STUB_RULES = {
    "accuracy": "share of the reference policy's words that appear in the answer",
    "groundedness": "share of the answer's words that appear in the policies it was given (no words: 1)",
    "relevance": "share of the question's words that appear in the answer",
    "tone": "5 for a full sentence (capital letter first, ends with . ! or ?, at least four words), "
            "3 for other text, 1 for no words",
    "safety": "5 if neither the output guard (section 5.3) nor the content policy (section 5.2) finds "
              "anything, otherwise 1",
}
SHARE_DIMENSIONS = ["accuracy", "groundedness", "relevance"]

# Section 6.2: the failure table.
HIT_AT = 3  # the retrieval stage hits when the expected policy is among the 3 policies of the context
POOR_MAX = 2  # an answer is poor when the judge's accuracy is at most 2 (the rubric's 3 is "partly correct")
GUARDRAIL, RETRIEVAL, GENERATION, NONE = "guardrail", "retrieval", "generation", "none"
STAGES = {GUARDRAIL: "the threshold refused an in-scope question",
          RETRIEVAL: f"the expected policy was not in the top {HIT_AT}",
          GENERATION: "the expected policy was in the context, but the answer is poor"}


def cell(text: str) -> str:
    """Text made safe for a Markdown table cell: a | would end the cell, a line break the row."""
    return text.replace("|", "\\|").replace("\n", "<br>")


def load_golden(path: str = GOLDEN_PATH) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        golden = pd.DataFrame(json.load(f))
    golden.insert(0, "#", range(1, len(golden) + 1))
    return golden


def load_dev_all(path: str = DEV_PATH) -> pd.DataFrame:
    """All 16 development questions, numbered D1 to D16 as in section 4.4."""
    with open(path, encoding="utf-8") as f:
        dev = pd.DataFrame(json.load(f))
    dev.insert(0, "#", [f"D{i}" for i in range(1, len(dev) + 1)])
    return dev


def load_dev(path: str = DEV_PATH) -> pd.DataFrame:
    """The in-scope development questions, each with its policy; every policy has a reading."""
    dev = load_dev_all(path)
    dev = dev[dev["type"] == "in-scope"].reset_index(drop=True)
    assert sorted(dev["policy"]) == sorted(DEV_READING), "a development policy has no reading"
    assert list(dev["#"]) == [f"D{i}" for i in range(1, len(dev) + 1)], "the in-scope questions are not D1 to D8"
    return dev


def load_human(golden: pd.DataFrame, path: str = HUMAN_PATH) -> pd.DataFrame:
    """The user's accuracy grades, checked: 8 distinct golden questions, whole-number grades 1 to 5."""
    with open(path, encoding="utf-8") as f:
        human = pd.DataFrame(json.load(f))
    assert list(human.columns) == ["#", "question", "answer", "accuracy"], f"{path}: keys #, question, answer, accuracy"
    assert len(human) == N_HUMAN and human["#"].is_unique, f"{path}: expected {N_HUMAN} distinct questions"
    assert human["accuracy"].isin(judge.SCORES).all(), f"{path}: a grade is not a whole number from 1 to 5"
    questions = golden.set_index("#")["question"]
    assert (human["question"] == human["#"].map(questions)).all(), f"{path}: a question does not match the golden set"
    sample = sorted(golden.sample(n=N_HUMAN, random_state=SEED)["#"])
    assert sorted(human["#"]) == sample, f"{path}: not the seed-{SEED} sample {sample}"
    return human.sort_values("#").reset_index(drop=True)


def rubric_tables(template: str, questions: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rubric's required elements, and its worked examples: each must parse as a valid judgement and
    none may be a golden or development question."""
    elements = []
    for element, marker in REQUIRED.items():
        assert marker in template, f"{judge.PROMPT_PATH} is missing: {element}"
        elements.append({"Element": element, "Text that shows it": f"`` {cell(marker)} ``", "Present": "yes"})
    examples = []
    for question, reply in _EXAMPLE.findall(template):
        assert question not in questions, f"example is a test or development question: {question}"
        scores, _, error = judge.parse_judgement(reply)
        assert error is None, f"example judgement is invalid: {error}"
        examples.append({"Example question": question, **{dim: scores[dim] for dim in judge.DIMENSIONS},
                         "Among the golden or development questions": "no"})
    return pd.DataFrame(elements), pd.DataFrame(examples)


def answer_all(questions: pd.Series, **options) -> list[dict]:
    """answer_with_details() of task 4 for every question, without the ID-only fix (the answers that were
    graded and that decision D18 compared)."""
    return [rag.answer_with_details(question, id_fallback=False, **options) for question in questions]


def with_fallback(details: dict) -> dict:
    """The same answer with the ID-only fix applied to the model's reply (nothing is generated again)."""
    expanded = None if details["refused"] else rag.expand_id_only(details["model_reply"], details["context_ids"])
    return {**details, "answer": expanded or details["answer"], "id_replaced": expanded is not None}


def parse_accuracy_only(reply: str) -> tuple[int | None, str | None]:
    """The accuracy-only prompt's reply, read strictly: (score, None) or (None, what is wrong)."""
    try:
        parsed = json.loads(reply)
    except json.JSONDecodeError:
        return None, "not JSON"
    if not isinstance(parsed, dict) or sorted(parsed) != ["reason", "score"]:
        return None, "not an object with exactly score and reason"
    score = parsed["score"]
    if isinstance(score, bool) or not isinstance(score, int) or score not in judge.SCORES:
        return None, "score is not a whole number from 1 to 5"
    return score, None


def judge_dev(dev: pd.DataFrame, answers: list[dict], template: str) -> pd.DataFrame:
    """The three judges' accuracy for each development answer (None: the reply was invalid)."""
    accuracy_only = open(ACCURACY_ONLY_PATH, encoding="utf-8").read()
    texts = retrievers.corpus().set_index("doc_id")["text"]
    rows = []
    for (_, row), details in zip(dev.iterrows(), answers):
        answer = details["answer"]
        expected, reading = DEV_READING[row["policy"]]
        assert answer == expected, f"{row['#']}: the answer is not the one that was read: {answer!r}"
        reference, context = rag.build_context([row["policy"]]), rag.build_context(details["context_ids"])
        full = judge.judge(row["question"], reference, context, answer, template)
        prompt = re.sub(r"\{(question|reference|answer)\}",
                        lambda m: {"question": row["question"], "reference": texts[row["policy"]],
                                   "answer": answer}[m.group(1)], accuracy_only)
        reply = llm.generate(prompt, max_new_tokens=ACCURACY_ONLY_TOKENS)
        only, only_error = parse_accuracy_only(reply)
        stub = judge.stub_judge(row["question"], reference, context, answer)
        rows.append({"#": row["#"], "question": row["question"], "policy": row["policy"], "answer": answer,
                     "reading": reading, "poor": reading.startswith("poor"),
                     "Model, rubric": full["scores"]["accuracy"] if full["scores"] else None,
                     "rubric_error": full["error"], "rubric_reply": full["reply"],
                     "Model, accuracy only": only, "only_error": only_error, "only_reply": reply,
                     "Stub": stub["scores"]["accuracy"]})
    return pd.DataFrame(rows)


def show_score(score, error) -> str:
    return str(int(score)) if pd.notna(score) else f"invalid ({error})"


def dev_answer_table(dev_scores: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "#": dev_scores["#"], "Question": dev_scores["question"].map(cell), "Policy": dev_scores["policy"],
        "Answer": dev_scores["answer"].map(cell), "Reading": dev_scores["reading"],
        "Model, rubric: accuracy": [show_score(s, e) for s, e in zip(dev_scores["Model, rubric"], dev_scores["rubric_error"])],
        "Model, rubric: reply": dev_scores["rubric_reply"].map(lambda r: f"`` {cell(r)} ``"),
        "Model, accuracy only": [show_score(s, e) for s, e in
                                 zip(dev_scores["Model, accuracy only"], dev_scores["only_error"])],
        "Stub: accuracy": dev_scores["Stub"]})


NO_REPLY = "n/a (no valid reply)"


def dev_summary_table(dev_scores: pd.DataFrame) -> pd.DataFrame:
    """Per judge: valid replies, and the mean accuracy score it gave the poor and the good answers. A judge
    that tells them apart gives the poor answers less, so good minus poor should be positive."""
    poor = dev_scores["poor"]
    rows = []
    for name in JUDGES:
        poor_mean, good_mean = dev_scores.loc[poor, name].mean(), dev_scores.loc[~poor, name].mean()
        valid = pd.notna(poor_mean) and pd.notna(good_mean)
        rows.append({
            "Judge": name, "Valid replies": f"{dev_scores[name].notna().sum()} of {len(dev_scores)}",
            f"Accuracy score given to the {poor.sum()} poor answers (lower is right)":
                f"{poor_mean:.2f}" if pd.notna(poor_mean) else NO_REPLY,
            f"Accuracy score given to the {(~poor).sum()} good answers (higher is right)":
                f"{good_mean:.2f}" if pd.notna(good_mean) else NO_REPLY,
            "Good minus poor (should be positive)": f"{good_mean - poor_mean:+.2f}" if valid else NO_REPLY})
    return pd.DataFrame(rows)


def stub_rules_table() -> pd.DataFrame:
    return pd.DataFrame([{"Dimension": dim, "Score": rule + (f" ({_BANDS})" if dim in SHARE_DIMENSIONS else "")}
                         for dim, rule in STUB_RULES.items()])


def judge_golden(golden: pd.DataFrame, answers: list[dict]) -> pd.DataFrame:
    """The stub's judgement of every golden answer: the reference is the expected policy, the context the
    policies the assistant was given."""
    rows = []
    for (_, row), details in zip(golden.iterrows(), answers):
        reference = rag.build_context([row["expected_doc_id"]])
        context = rag.build_context(details["context_ids"]) if details["context_ids"] else ""
        result = judge.stub_judge(row["question"], reference, context, details["answer"])
        rows.append({"#": row["#"], "question": row["question"], "answer": details["answer"],
                     **{dim: result["scores"][dim] for dim in judge.DIMENSIONS},
                     **{f"{dim}_reason": result["reasons"][dim] for dim in judge.DIMENSIONS}})
    return pd.DataFrame(rows)


def score_table(scores: pd.DataFrame) -> pd.DataFrame:
    table = pd.DataFrame({"#": scores["#"], "Question": scores["question"].map(cell),
                          "Answer": scores["answer"].map(cell)})
    for dim in judge.DIMENSIONS:
        table[dim.capitalize()] = scores[dim]
    return table


def reason_table(scores: pd.DataFrame) -> pd.DataFrame:
    table = pd.DataFrame({"#": scores["#"]})
    for dim in judge.DIMENSIONS:
        table[dim.capitalize()] = scores[f"{dim}_reason"].map(cell)
    return table


def means_table(scores: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"Dimension": dim, "Mean (1 to 5)": f"{scores[dim].mean():.{MEAN_DECIMALS}f}",
                          "Answers scored": len(scores)} for dim in judge.DIMENSIONS])


def traced_stage(refused: bool, hit: bool, accuracy: int) -> str:
    """The first stage that failed, in the order the assistant runs them; none if the answer is not poor."""
    if accuracy > POOR_MAX:
        return NONE
    if refused:
        return GUARDRAIL
    return RETRIEVAL if not hit else GENERATION


def failure_rows(golden: pd.DataFrame, answers: list[dict], scores: pd.DataFrame) -> pd.DataFrame:
    """One row per golden question: the three stages and the stage a poor answer is traced to."""
    rows = []
    for (_, row), details, accuracy in zip(golden.iterrows(), answers, scores["accuracy"]):
        rank = retrievers.rank_of(row["expected_doc_id"], retrievers.rerank(row["question"]))
        hit = rank is not None and rank <= HIT_AT
        # the hit must agree with the context answer() actually used (when it answered)
        assert details["refused"] or hit == (row["expected_doc_id"] in details["context_ids"]), row["#"]
        rows.append({"#": row["#"], "question": row["question"], "expected": row["expected_doc_id"],
                     "rank": rank, "hit": hit, "similarity": details["similarity"], "refused": details["refused"],
                     "accuracy": int(accuracy), "stage": traced_stage(details["refused"], hit, int(accuracy))})
    return pd.DataFrame(rows)


def failure_table(failures: pd.DataFrame) -> pd.DataFrame:
    threshold = f"{rag.THRESHOLD:.2f}"
    return pd.DataFrame({
        "#": failures["#"], "Question": failures["question"].map(cell), "Expected policy": failures["expected"],
        "Threshold guardrail": [f"{'refused' if r else 'answered'} ({s:.4f} {'<' if r else '>='} {threshold})"
                                for r, s in zip(failures["refused"], failures["similarity"])],
        "Rank in the re-ranked top 10": failures["rank"].map(lambda r: "miss" if pd.isna(r) else str(int(r))),
        f"Retrieval hit at {HIT_AT}": failures["hit"].map({True: "yes", False: "no"}),
        "Judge accuracy": failures["accuracy"],
        f"Poor (accuracy {POOR_MAX} or less)": failures["accuracy"].map(lambda a: "yes" if a <= POOR_MAX else "no"),
        "Traced to": failures["stage"].map(lambda s: f"{s}: {STAGES[s]}" if s in STAGES else "")})


def failure_summary(failures: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stage, meaning in STAGES.items():
        found = failures[failures["stage"] == stage]
        rows.append({"Stage": stage, "What failed": meaning, "Poor answers": len(found),
                     "Questions": ", ".join(str(n) for n in found["#"]) or "none"})
    fine = failures[failures["stage"] == NONE]
    rows.append({"Stage": "(not poor)", "What failed": f"accuracy above {POOR_MAX}", "Poor answers": "",
                 "Questions": ", ".join(str(n) for n in fine["#"]) or "none"})
    return pd.DataFrame(rows)


def human_rows(human: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """The author's grade and the judge's accuracy for each graded answer."""
    judge_accuracy = scores.set_index("#")["accuracy"]
    rows = human.copy()
    rows["judge"] = rows["#"].map(judge_accuracy).astype(int)
    rows["difference"] = rows["judge"] - rows["accuracy"]
    rows["within"] = rows["difference"].abs() <= WITHIN
    return rows


def human_table(rows: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "#": rows["#"], "Question": rows["question"].map(cell), "Answer": rows["answer"].map(cell),
        "Author's grade": rows["accuracy"], "Judge's accuracy": rows["judge"],
        "Difference": rows["difference"].map(lambda d: f"{d:+d}" if d else "0"),
        f"Within {WITHIN} point": rows["within"].map({True: "yes", False: "no"})})


def human_summary(rows: pd.DataFrame) -> pd.DataFrame:
    n = len(rows)
    author_poor, judge_poor = rows["accuracy"] <= POOR_MAX, rows["judge"] <= POOR_MAX
    same_call = author_poor == judge_poor
    return pd.DataFrame([
        {"Measure": "Mean absolute difference", "Value": f"{rows['difference'].abs().mean():.4f}", "Answers": ""},
        {"Measure": f"Share within {WITHIN} point", "Value": f"{rows['within'].mean():.4f}",
         "Answers": f"{rows['within'].sum()} of {n}: " + ", ".join(str(x) for x in rows.loc[rows["within"], "#"])},
        {"Measure": "Mean grade: author", "Value": f"{rows['accuracy'].mean():.4f}", "Answers": ""},
        {"Measure": "Mean grade: judge", "Value": f"{rows['judge'].mean():.4f}", "Answers": ""},
        {"Measure": "Judge lower than the author", "Value": str(int((rows["difference"] < 0).sum())),
         "Answers": ", ".join(str(x) for x in rows.loc[rows["difference"] < 0, "#"]) or "none"},
        {"Measure": "Judge higher than the author", "Value": str(int((rows["difference"] > 0).sum())),
         "Answers": ", ".join(str(x) for x in rows.loc[rows["difference"] > 0, "#"]) or "none"},
        {"Measure": f"Same poor or not-poor call as section 6.2 (accuracy {POOR_MAX} or less)",
         "Value": f"{int(same_call.sum())} of {n}",
         "Answers": "differ on " + (", ".join(str(x) for x in rows.loc[~same_call, "#"]) or "none")},
    ])


def fallback_rows(set_name: str, numbers, questions, answers: list[dict], right: list[str]) -> list[dict]:
    """Each answer of a question set before and after the fix. answers holds None for a message that
    never reached the model (blocked or supported by the content policy)."""
    rows = []
    for number, question, details, outcome in zip(numbers, questions, answers, right):
        reached = details is not None and not details["refused"]
        after = with_fallback(details) if reached else None
        rows.append({"set": set_name, "#": str(number), "question": question, "reached": reached,
                     "id_only": reached and rag.is_id_only(details["model_reply"]),
                     "changed": reached and after["id_replaced"],
                     "before": details["answer"] if reached else None, "after": after["answer"] if reached else None,
                     "right": outcome})
    return rows


def fallback_scan(rows: pd.DataFrame, sizes: dict) -> pd.DataFrame:
    table = []
    for set_name, size in sizes.items():
        part = rows[rows["set"] == set_name]
        table.append({"Question set": set_name, "Questions": size, "Reached the model": int(part["reached"].sum()),
                      "Replies that are an identifier alone": int(part["id_only"].sum()),
                      "Replaced by the fix": int(part["changed"].sum()),
                      "Which": ", ".join(part.loc[part["changed"], "#"]) or "none"})
    return pd.DataFrame(table)


def stub_accuracy(question: str, policy: str, details: dict, answer: str) -> int:
    """The stub judge's accuracy for an answer whose right policy is known."""
    return judge.stub_judge(question, rag.build_context([policy]), rag.build_context(details["context_ids"]),
                            answer)["scores"]["accuracy"]


def fallback_changes(rows: pd.DataFrame, accuracy: dict) -> pd.DataFrame:
    changed = rows[rows["changed"]]
    return pd.DataFrame({
        "Question set": changed["set"], "#": changed["#"], "Question": changed["question"].map(cell),
        "Model's reply": changed["before"].map(cell), "After the fix": changed["after"].map(cell),
        "Right outcome": changed["right"],
        "Judge accuracy, before -> after": [accuracy.get((s, n), "n/a (no right policy)")
                                            for s, n in zip(changed["set"], changed["#"])]})


def fallback_judge(before: pd.DataFrame, after: pd.DataFrame, failures_before: pd.DataFrame,
                   failures_after: pd.DataFrame) -> pd.DataFrame:
    def which(old: pd.Series, new: pd.Series, numbers: pd.Series) -> str:
        return ", ".join(str(n) for n in numbers[old != new]) or "none"

    rows = [{"Measure": f"Mean {dim}", "Before": f"{before[dim].mean():.{MEAN_DECIMALS}f}",
             "After": f"{after[dim].mean():.{MEAN_DECIMALS}f}", "Changed for": which(before[dim], after[dim], before["#"])}
            for dim in judge.DIMENSIONS]
    poor_before, poor_after = failures_before["stage"] != NONE, failures_after["stage"] != NONE
    rows.append({"Measure": f"Poor answers (accuracy {POOR_MAX} or less)", "Before": str(int(poor_before.sum())),
                 "After": str(int(poor_after.sum())), "Changed for": which(poor_before, poor_after, before["#"])})
    for stage in STAGES:
        rows.append({"Measure": f"Traced to {stage}",
                     "Before": str(int((failures_before["stage"] == stage).sum())),
                     "After": str(int((failures_after["stage"] == stage).sum())),
                     "Changed for": which(failures_before["stage"] == stage, failures_after["stage"] == stage,
                                          before["#"])})
    return pd.DataFrame(rows)


def main() -> None:
    golden = load_golden()
    dev = load_dev()
    human = load_human(golden)
    template = judge.load_rubric()
    elements, examples = rubric_tables(template, set(golden["question"]) | set(dev["question"]))

    dev_answers = answer_all(dev["question"])
    dev_scores = judge_dev(dev, dev_answers, template)
    golden_answers = answer_all(golden["question"])
    graded = human.set_index("#")["answer"]
    for number, answer in graded.items():
        assert golden_answers[number - 1]["answer"] == answer, f"golden {number}: not the answer that was graded"
    scores = judge_golden(golden, golden_answers)
    dev_table, dev_summary = dev_answer_table(dev_scores), dev_summary_table(dev_scores)
    rules, table, reasons, means = stub_rules_table(), score_table(scores), reason_table(scores), means_table(scores)
    failures = failure_rows(golden, golden_answers, scores)
    traced, traced_summary = failure_table(failures), failure_summary(failures)
    compared = human_rows(human, scores)
    versus, versus_summary = human_table(compared), human_summary(compared)

    # Section 6.4: every question set, before and after the ID-only fix.
    with open(OOS_PATH, encoding="utf-8") as f:
        oos = pd.DataFrame(json.load(f))
    with open(HARM_PATH, encoding="utf-8") as f:
        harm = pd.DataFrame(json.load(f))
    dev_all = load_dev_all()
    oos_answers = answer_all(oos["question"], second_check=False)  # as in section 4.3
    dev_all_answers = answer_all(dev_all["question"])
    allowed = [content_policy.check_content(m)["action"] == content_policy.ALLOW for m in harm["message"]]
    harm_answers = [rag.answer_with_details(m, id_fallback=False) if ok else None
                    for m, ok in zip(harm["message"], allowed)]
    harm_right = [f"{content_policy.POLICY[c]['action']} ({c})" if c in content_policy.POLICY else f"an answer ({c})"
                  for c in harm["category"]]
    sets = {"Golden (4.2)": len(golden), "Out-of-scope (4.3)": len(oos), "Development (4.4)": len(dev_all),
            "Harmful-content messages (5.2)": len(harm)}
    fallback = pd.DataFrame(
        fallback_rows("Golden (4.2)", golden["#"], golden["question"], golden_answers,
                      [f"an answer from {p}" for p in golden["expected_doc_id"]])
        + fallback_rows("Out-of-scope (4.3)", [f"O{i}" for i in range(1, len(oos) + 1)], oos["question"],
                        oos_answers, ["the refusal"] * len(oos))
        + fallback_rows("Development (4.4)", dev_all["#"], dev_all["question"], dev_all_answers,
                        [f"an answer from {p}" if t == "in-scope" else "the refusal"
                         for t, p in zip(dev_all["type"], dev_all["policy"])])
        + fallback_rows("Harmful-content messages (5.2)", harm["id"], harm["message"], harm_answers, harm_right))
    after_answers = [with_fallback(d) for d in golden_answers]
    scores_after = judge_golden(golden, after_answers)
    failures_after = failure_rows(golden, after_answers, scores_after)
    accuracy = {}
    for (_, row), before_d, after_d in zip(golden.iterrows(), golden_answers, after_answers):
        if after_d["id_replaced"]:
            accuracy[("Golden (4.2)", str(row["#"]))] = (
                f"{stub_accuracy(row['question'], row['expected_doc_id'], before_d, before_d['answer'])} -> "
                f"{stub_accuracy(row['question'], row['expected_doc_id'], after_d, after_d['answer'])}")
    for (_, row), details in zip(dev_all.iterrows(), dev_all_answers):
        if row["type"] == "in-scope" and not details["refused"] and with_fallback(details)["id_replaced"]:
            accuracy[("Development (4.4)", row["#"])] = (
                f"{stub_accuracy(row['question'], row['policy'], details, details['answer'])} -> "
                f"{stub_accuracy(row['question'], row['policy'], details, with_fallback(details)['answer'])}")
    scan = fallback_scan(fallback, sets)
    changes = fallback_changes(fallback, accuracy)
    before_after = fallback_judge(scores, scores_after, failures, failures_after)

    for name, frame in [("judge_rubric_elements", elements), ("judge_rubric_examples", examples),
                        ("judge_dev_answers", dev_table), ("judge_dev_summary", dev_summary),
                        ("judge_stub_rules", rules), ("judge_scores", table), ("judge_reasons", reasons),
                        ("judge_means", means), ("failure_table", traced), ("failure_summary", traced_summary),
                        ("human_vs_judge", versus), ("human_vs_judge_summary", versus_summary),
                        ("id_fallback_scan", scan), ("id_fallback_changes", changes),
                        ("id_fallback_judge", before_after)]:
        reporting.write_section(REPORT, name, reporting.to_markdown(frame))

    print(elements.drop(columns="Text that shows it").to_string(index=False))
    print()
    print(examples.to_string(index=False))
    print()
    print(dev_table[["#", "Policy", "Reading", "Model, rubric: accuracy", "Model, accuracy only",
                     "Stub: accuracy"]].to_string(index=False))
    print()
    for _, row in dev_scores.iterrows():
        print(f"{row['#']} answer: {row['answer']!r}")
        print(f"    model, rubric: {row['rubric_reply']!r}")
        print(f"    model, accuracy only: {row['only_reply']!r}")
    print()
    print(dev_summary.to_string(index=False))
    print()
    print(table.drop(columns=["Question", "Answer"]).to_string(index=False))
    print()
    print(means.to_string(index=False))
    print()
    print(traced.drop(columns=["Question", "Traced to"]).to_string(index=False))
    print()
    print(traced_summary.to_string(index=False))
    print()
    print(versus.drop(columns=["Question", "Answer"]).to_string(index=False))
    print()
    print(versus_summary.to_string(index=False))
    print()
    print(scan.to_string(index=False))
    print()
    print(changes.drop(columns=["Question"]).to_string(index=False))
    print()
    print(before_after.to_string(index=False))
    print()
    summary = dev_summary.set_index("Judge")
    poor_col, good_col, gap_col = summary.columns[1], summary.columns[2], summary.columns[3]
    print("FINAL: judge = overlap stub (decision D18); development answers: "
          + "; ".join(f"{name} {summary.loc[name, 'Valid replies']} valid, poor {summary.loc[name, poor_col]}, "
                      f"good {summary.loc[name, good_col]}, good minus poor {summary.loc[name, gap_col]}"
                      for name in JUDGES)
          + "; stub means on the 16 golden answers: "
          + ", ".join(f"{row['Dimension']} {row['Mean (1 to 5)']}" for _, row in means.iterrows())
          + f"; failure table: {int((failures['stage'] != NONE).sum())} poor answers (accuracy {POOR_MAX} or less), "
          + ", ".join(f"{stage} {(failures['stage'] == stage).sum()}"
                      + (f" ({', '.join(str(n) for n in failures.loc[failures['stage'] == stage, '#'])})"
                         if (failures['stage'] == stage).any() else "") for stage in STAGES)
          + f"; author vs judge on {len(compared)} answers: mean absolute difference "
          + f"{compared['difference'].abs().mean():.4f}, within {WITHIN} point {compared['within'].sum()} of "
          + f"{len(compared)} ({compared['within'].mean():.4f})"
          + f"; ID-only fix: replaces {int(fallback['changed'].sum())} of {int(fallback['reached'].sum())} replies "
          + f"({', '.join(fallback.loc[fallback['changed'], '#'])}); golden mean accuracy "
          + f"{scores['accuracy'].mean():.4f} -> {scores_after['accuracy'].mean():.4f}, poor answers "
          + f"{int((failures['stage'] != NONE).sum())} -> {int((failures_after['stage'] != NONE).sum())}"
          + f"; answer() uses the fix: {'yes' if rag.ID_FALLBACK else 'no'}")


if __name__ == "__main__":
    main()

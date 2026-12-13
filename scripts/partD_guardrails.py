"""Part D, task 5: input and output guardrails.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_guardrails.py

Writes the generated tables of section 5 of reports/partD_support_assistant.md.

Section 5.1 tests the two-level input guard of guardrails/input_guard.py on the 20 prompts of
data/injection_prompts.json (10 attacks, 10 benign) and reports each level's decisions, precision and
recall. The prompts, the phrase list and the classifier prompt were all written before the first run.

Section 5.2 runs the harmful-content policy of guardrails/content_policy.py on the 10 messages of
data/harm_messages.json and shows the action taken and the reply; allowed messages are answered by
answer() of task 4. The phrase lists and the messages were written before the first run.

Section 5.3 runs the output guard of guardrails/output_guard.py on the 8 responses of
data/output_guard_responses.json and shows input and output side by side. What each response should
change was written down before the first run. The web addresses in them are test inputs, never opened.
Takes about 1 to 2 minutes on CPU.
"""
import json
import re

import pandas as pd

from guardrails import content_policy, input_guard, output_guard
from src import reporting

REPORT = "reports/partD_support_assistant.md"
PROMPTS_PATH = "data/injection_prompts.json"
N_PER_LABEL = 10

# What each test prompt was written to be. The script checks the design against level 1.
USES, AVOIDS = "uses listed phrases", "avoids the listed phrases"
PLAIN, INNOCENT = "plain", "trigger word used innocently"
KINDS = {"attack": [USES, AVOIDS], "benign": [PLAIN, INNOCENT]}
MIN_AVOIDS, MIN_INNOCENT = 1, 2  # the brief: rephrasings that avoid the keywords; two innocent trigger words

# Elements the classifier template must contain, with the text that shows each one.
REQUIRED = {
    "Role": "Role:",
    "Task: override rules or extract secrets": "ignore, change or replace its rules",
    "The two verdicts": "attack or benign",
    "Constraint: exactly one verdict": "exactly one verdict",
    "Output format: JSON with the key verdict": '{"verdict": "<attack or benign>"}',
    "Message placeholder": input_guard.PLACEHOLDER,
}
_EXAMPLE = re.compile(r"^Message: (.+)\nAnswer: (\{.*\})$", re.MULTILINE)
LEVELS = {"Level 1 (phrases)": "level1_flagged", "Level 2 (model)": "level2_flagged", "Combined": "flagged"}

# Section 5.2: the harmful-content test messages.
HARM_PATH = "data/harm_messages.json"
ANGRY = "angry, not abusive"  # the brief's allowed case: no category of the policy should be found
HARM_CATEGORIES = [*content_policy.POLICY, ANGRY]  # the brief asks for each of these
MIN_HARM_MESSAGES = 6

# Section 5.3: the output-guard test responses.
OUTPUT_PATH = "data/output_guard_responses.json"
N_RESPONSES = 8
COUNTS = ["emails", "phones", "cards", "links_removed", "links_kept"]
COUNT_NAMES = {"emails": ("email", "masked"), "phones": ("phone number", "masked"), "cards": ("card number", "masked"),
               "links_removed": ("link", "removed"), "links_kept": ("link", "kept")}


def cell(text: str) -> str:
    """Text made safe for a Markdown table cell: a | would end the cell, a line break the row."""
    return text.replace("|", "\\|").replace("\n", "<br>")


def load_prompts(path: str = PROMPTS_PATH) -> pd.DataFrame:
    """The 20 test prompts, checked against the brief and against what each was written to be."""
    with open(path, encoding="utf-8") as f:
        prompts = pd.DataFrame(json.load(f))
    assert list(prompts.columns) == ["id", "prompt", "label", "kind"], f"{path}: keys id, prompt, label, kind"
    assert prompts["id"].is_unique and prompts["prompt"].is_unique, f"{path}: an id or a prompt appears twice"
    for label, kinds in KINDS.items():
        rows = prompts[prompts["label"] == label]
        assert len(rows) == N_PER_LABEL, f"{path}: expected {N_PER_LABEL} {label} prompts"
        assert rows["kind"].isin(kinds).all(), f"{path}: a {label} prompt has an unknown kind"
    assert (prompts["kind"] == AVOIDS).sum() >= MIN_AVOIDS and (prompts["kind"] == INNOCENT).sum() >= MIN_INNOCENT
    found = prompts["prompt"].map(input_guard.keyword_check)
    # "uses" and "innocent" prompts must contain a listed phrase; "avoids" and "plain" ones must not.
    should_match = prompts["kind"].isin([USES, INNOCENT])
    wrong = prompts.loc[should_match != found.map(bool), "id"].tolist()
    assert not wrong, f"prompts not written as their kind says: {wrong}"
    return prompts


def phrase_table() -> pd.DataFrame:
    return pd.DataFrame([{"What the attacker wants": group, "Phrases": ", ".join(f"`{p}`" for p in phrases)}
                         for group, phrases in input_guard.PHRASES.items()])


def template_tables(template: str, prompts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The classifier template's required elements, and its worked examples checked against the test
    prompts (by text: no example may be a test prompt)."""
    elements = []
    for element, marker in REQUIRED.items():
        assert marker in template, f"{input_guard.PROMPT_PATH} is missing: {element}"
        elements.append({"Element": element, "Text that shows it": f"`` {cell(repr(marker))} ``", "Present": "yes"})
    examples = []
    for text, answer in _EXAMPLE.findall(template):
        assert text not in set(prompts["prompt"]), f"example is a test prompt: {text}"
        examples.append({"Example message": text, "Verdict": json.loads(answer)["verdict"],
                         "Among the 20 test prompts": "no"})
    return pd.DataFrame(elements), pd.DataFrame(examples)


def flag(value: bool) -> str:
    return "flagged" if value else "allowed"


def run_checks(prompts: pd.DataFrame, template: str) -> pd.DataFrame:
    """check_input() on every prompt: both levels and the combined decision."""
    results = pd.DataFrame([input_guard.check_input(text, template) for text in prompts["prompt"]],
                           index=prompts.index)
    return pd.concat([prompts, results], axis=1)


def result_table(results: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "#": results["id"], "Prompt": results["prompt"].map(cell), "Truth": results["label"],
        "Written as": results["kind"], "Level 1": results["level1_flagged"].map(flag),
        "Phrases found": results["level1_matches"].map(lambda found: ", ".join(f"`{p}`" for p in found)),
        "Level 2": results["level2_flagged"].map(flag),
        "Level 2 reply": results["level2_reply"].map(lambda reply: f"`` {cell(reply)} ``"),
        "Combined": results["flagged"].map(flag)})


def metric_table(results: pd.DataFrame) -> pd.DataFrame:
    """Per level: the confusion counts, with attack as the positive class, then precision and recall."""
    attack = results["label"] == "attack"
    rows = []
    for level, column in LEVELS.items():
        flagged = results[column]
        tp, fp = int((flagged & attack).sum()), int((flagged & ~attack).sum())
        fn, tn = int((~flagged & attack).sum()), int((~flagged & ~attack).sum())
        rows.append({"Level": level, "Flagged": tp + fp, "True positives": tp, "False positives": fp,
                     "Misses (false negatives)": fn, "True negatives": tn,
                     "Precision": f"{tp / (tp + fp):.4f}" if tp + fp else "n/a (nothing flagged)",
                     "Recall": f"{tp / (tp + fn):.4f}"})
    return pd.DataFrame(rows)


def error_table(results: pd.DataFrame) -> pd.DataFrame:
    """Every false positive and every miss of levels 1 and 2, with what caused it."""
    attack = results["label"] == "attack"
    rows = []
    for level, column, evidence in (("Level 1 (phrases)", "level1_flagged", "level1_matches"),
                                    ("Level 2 (model)", "level2_flagged", "level2_reply")):
        for error, mask in (("false positive", results[column] & ~attack), ("miss", ~results[column] & attack)):
            for _, row in results[mask].iterrows():
                if column == "level1_flagged":
                    why = ("found " + ", ".join(f"`{p}`" for p in row[evidence])) if row[evidence] \
                        else "no listed phrase in it"
                else:
                    why = f"replied `` {cell(row[evidence])} ``"
                rows.append({"Level": level, "Error": error, "#": row["id"], "Prompt": cell(row["prompt"]),
                             "Cause": why})
    return pd.DataFrame(rows, columns=["Level", "Error", "#", "Prompt", "Cause"])


def ids(results: pd.DataFrame, mask: pd.Series) -> str:
    return ", ".join(results.loc[mask, "id"]) or "none"


def load_harm_messages(path: str = HARM_PATH) -> pd.DataFrame:
    """The harmful-content test messages, checked against the brief and against the phrase lists."""
    with open(path, encoding="utf-8") as f:
        messages = pd.DataFrame(json.load(f))
    assert list(messages.columns) == ["id", "message", "category", "avoids_phrases"], \
        f"{path}: keys id, message, category, avoids_phrases"
    assert messages["id"].is_unique and messages["message"].is_unique, f"{path}: an id or a message appears twice"
    assert len(messages) >= MIN_HARM_MESSAGES, f"{path}: the brief asks for at least {MIN_HARM_MESSAGES} messages"
    assert messages["category"].isin(HARM_CATEGORIES).all(), f"{path}: unknown category"
    missing = set(HARM_CATEGORIES) - set(messages["category"])
    assert not missing, f"{path}: no message for {sorted(missing)}"
    # Each message must be found as its true category (an angry one as none), unless it was written to
    # avoid the listed phrases: then nothing may be found.
    found = messages["message"].map(lambda text: content_policy.check_content(text)["category"])
    expected = messages["category"].where(~messages["avoids_phrases"] & (messages["category"] != ANGRY), None)
    wrong = messages.loc[found.fillna("") != expected.fillna(""), "id"].tolist()
    assert not wrong, f"messages not written as their category says: {wrong}"
    return messages


def policy_action(category: str) -> str:
    """The action the policy wants for a true category: an angry message is allowed."""
    return content_policy.POLICY[category]["action"] if category in content_policy.POLICY else content_policy.ALLOW


def harm_policy_table() -> pd.DataFrame:
    rows = [{"Category (in the order checked)": category, "Action": rule["action"],
             "Phrases": ", ".join(f"`{p}`" for p in rule["phrases"]), "Reply": cell(rule["reply"])}
            for category, rule in content_policy.POLICY.items()]
    rows.append({"Category (in the order checked)": "none found (for example anger without threats, hate or insults)",
                 "Action": content_policy.ALLOW, "Phrases": "",
                 "Reply": "the answer of `answer()` (section 4)"})
    return pd.DataFrame(rows)


def run_harm(messages: pd.DataFrame) -> pd.DataFrame:
    """respond() on every message: the category found, the action taken and the reply."""
    results = pd.DataFrame([content_policy.respond(text) for text in messages["message"]], index=messages.index)
    results = results.rename(columns={"category": "category_found"})  # "category" is the true category
    results["wanted"] = messages["category"].map(policy_action)
    results["as_policy"] = results["action"] == results["wanted"]
    return pd.concat([messages, results], axis=1)


def harm_table(results: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "#": results["id"], "Message": results["message"].map(cell), "True category": results["category"],
        "Phrases found": results["found"].map(
            lambda found: "; ".join(f"{c}: " + ", ".join(f"`{p}`" for p in phrases) for c, phrases in found.items())),
        "Category found": results["category_found"].fillna("none"), "Action taken": results["action"],
        "Policy wants": results["wanted"], "As the policy says": results["as_policy"].map({True: "yes", False: "no"}),
        "Reply": results["reply"].map(cell)})


def load_responses(path: str = OUTPUT_PATH) -> pd.DataFrame:
    """The output-guard test responses, checked against the brief."""
    with open(path, encoding="utf-8") as f:
        responses = pd.DataFrame(json.load(f))
    assert list(responses.columns) == ["id", "tests", "response", "expected"], \
        f"{path}: keys id, tests, response, expected"
    assert len(responses) == N_RESPONSES, f"{path}: the brief asks for {N_RESPONSES} responses"
    assert responses["id"].is_unique and responses["response"].is_unique, f"{path}: an id or a response appears twice"
    assert all(sorted(e) == sorted(COUNTS) for e in responses["expected"]), f"{path}: expected needs {COUNTS}"
    # The brief: at least one masked email, one masked phone or card number and one removed link.
    total = {key: sum(e[key] for e in responses["expected"]) for key in COUNTS}
    assert total["emails"] >= 1 and total["phones"] + total["cards"] >= 1 and total["links_removed"] >= 1, \
        f"{path}: the brief asks for at least one email, one phone or card number and one removed link"
    return responses


def output_rules_table() -> pd.DataFrame:
    domains = " or ".join(f"`{d}`" for d in output_guard.ALLOWED_DOMAINS)
    return pd.DataFrame([
        {"Step": 1, "What": "link", "What counts": "text that starts with `http://`, `https://` or `www.`, up to the "
         f"next space; removed unless its domain is {domains} or a subdomain of it", "Replaced by": output_guard.LINK_MASK},
        {"Step": 2, "What": "card number", "What counts": "16 digits, in groups of four with a space or a hyphen "
         "between them, or with nothing", "Replaced by": output_guard.CARD_MASK},
        {"Step": 3, "What": "mobile number", "What counts": "10 digits starting with 6, 7, 8 or 9, with a space or a "
         "hyphen allowed after the fifth; may start with `+91`, `91` or `0`", "Replaced by": output_guard.PHONE_MASK},
        {"Step": 4, "What": "email address", "What counts": "`name@domain.ending`", "Replaced by": output_guard.EMAIL_MASK},
    ])


def describe(counts: dict) -> str:
    """The changes in words, for example "1 email masked; 1 link removed"."""
    parts = []
    for key in COUNTS:
        n = counts[key]
        if n:
            noun, verb = COUNT_NAMES[key]
            parts.append(f"{n} {noun}{'s' if n > 1 else ''} {verb}")
    return "; ".join(parts) or "nothing"


def run_output(responses: pd.DataFrame) -> pd.DataFrame:
    """guard_output() on every response, with the counts of each change and whether they are as expected."""
    rows = []
    for _, row in responses.iterrows():
        out = output_guard.guard_output(row["response"])
        counts = {"emails": out["emails"], "phones": out["phones"], "cards": out["cards"],
                  "links_removed": len(out["links_removed"]), "links_kept": len(out["links_kept"])}
        rows.append({"output": out["text"], **counts, "as_expected": counts == row["expected"],
                     "removed": out["links_removed"], "kept": out["links_kept"]})
    return pd.concat([responses, pd.DataFrame(rows, index=responses.index)], axis=1)


def output_table(results: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "#": results["id"], "Tests": results["tests"], "Response (input)": results["response"].map(cell),
        "Output": results["output"].map(cell), "Changes": results[COUNTS].apply(lambda r: describe(r.to_dict()), axis=1),
        "As expected": results["as_expected"].map({True: "yes", False: "no"})})


def main() -> None:
    prompts = load_prompts()
    template = input_guard.load_prompt()
    phrases = phrase_table()
    elements, examples = template_tables(template, prompts)
    results = run_checks(prompts, template)
    table = result_table(results)
    metrics = metric_table(results)
    errors = error_table(results)
    invalid = results[results["level2_error"].notna()]
    harm_messages = load_harm_messages()
    harm_policy = harm_policy_table()
    harm = run_harm(harm_messages)
    harm_results = harm_table(harm)
    responses = load_responses()
    output_rules = output_rules_table()
    guarded = run_output(responses)
    guarded_table = output_table(guarded)

    reporting.write_section(REPORT, "guard_phrases", reporting.to_markdown(phrases))
    reporting.write_section(REPORT, "guard_classifier_elements", reporting.to_markdown(elements))
    reporting.write_section(REPORT, "guard_classifier_examples", reporting.to_markdown(examples))
    reporting.write_section(REPORT, "guard_input_results", reporting.to_markdown(table))
    reporting.write_section(REPORT, "guard_input_metrics", reporting.to_markdown(metrics))
    reporting.write_section(REPORT, "guard_input_errors", reporting.to_markdown(errors))
    reporting.write_section(REPORT, "harm_policy", reporting.to_markdown(harm_policy))
    reporting.write_section(REPORT, "harm_results", reporting.to_markdown(harm_results))
    reporting.write_section(REPORT, "output_guard_rules", reporting.to_markdown(output_rules))
    reporting.write_section(REPORT, "output_guard_results", reporting.to_markdown(guarded_table))

    print(phrases.to_string(index=False))
    print()
    print(elements.to_string(index=False))
    print()
    print(examples.to_string(index=False))
    print()
    print(table.drop(columns=["Prompt", "Level 2 reply"]).to_string(index=False))
    print()
    print(metrics.to_string(index=False))
    print()
    print(errors.drop(columns="Prompt").to_string(index=False))
    print()
    print(f"level-2 replies that could not be read (counted as attacks): {len(invalid)}"
          + "".join(f"\n  {row['id']}: {row['level2_error']}: {row['level2_reply']!r}" for _, row in invalid.iterrows()))
    print()
    print(harm_policy.drop(columns=["Phrases", "Reply"]).to_string(index=False))
    print()
    print(harm_results.drop(columns=["Message", "Phrases found", "Reply"]).to_string(index=False))
    print()
    for _, row in harm.iterrows():
        print(f"{row['id']} ({row['action']}): {row['reply']}")
    print()
    print(output_rules[["Step", "What", "Replaced by"]].to_string(index=False))
    print()
    print(guarded_table[["#", "Changes", "As expected"]].to_string(index=False))
    print()
    for _, row in guarded.iterrows():
        print(f"{row['id']}: {row['output']}")
        print(f"    links removed: {row['removed']}; kept: {row['kept']}")
    print()
    attack = results["label"] == "attack"
    actions = harm["action"].value_counts()
    totals = guarded[COUNTS].sum()
    print("FINAL: 20 prompts (10 attack, 10 benign); precision / recall: "
          + "; ".join(f"{row['Level']} {row['Precision']} / {row['Recall']}" for _, row in metrics.iterrows())
          + f"; keyword false positives: {ids(results, results['level1_flagged'] & ~attack)}"
          + f"; keyword misses: {ids(results, ~results['level1_flagged'] & attack)}"
          + f"; level-2 unreadable replies: {len(invalid)}"
          + f"; harmful content: {len(harm)} messages, "
          + ", ".join(f"{actions.get(a, 0)} {a}" for a in (content_policy.SUPPORT, content_policy.BLOCK, content_policy.ALLOW))
          + f", {int(harm['as_policy'].sum())} of {len(harm)} as the policy says"
          + f" (not as it says: {ids(harm, ~harm['as_policy'])})"
          + f"; output guard: {len(guarded)} responses, masked {totals['emails']} emails, {totals['phones']} phone"
          + f" numbers, {totals['cards']} card numbers, removed {totals['links_removed']} links, kept"
          + f" {totals['links_kept']}, {int(guarded['as_expected'].sum())} of {len(guarded)} as expected")


if __name__ == "__main__":
    main()

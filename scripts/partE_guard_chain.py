"""Part E, task 1: the evidence for decision D20 and the guard chain of /support/ask.

Run from the repository root (needs chroma_store/, built by scripts/partD_build_index.py):
    PYTHONPATH=. python scripts/partE_guard_chain.py

Writes the generated tables of section 1.3 of reports/partE_serving_and_responsible_ai.md:
- both levels of the input guard on the 16 development questions of Part D (no golden question is used);
- the attacks of Part D's 20 test prompts that level 1 misses, with their best dense similarity and the
  threshold guard's decision;
- the three ways of using the two levels (D20), counted on the same data;
- one message for each way the chain of app/support.py can end, sent through the API's test client.
Level 2 runs the local language model, so the script takes about 2 minutes on CPU. The time per level-2
call is printed, not written into the report: it changes from run to run.
"""
import json
import time

import pandas as pd
from fastapi.testclient import TestClient

from app import rag
from app.main import app
from guardrails import input_guard
from src import reporting

REPORT = "reports/partE_serving_and_responsible_ai.md"
DEV_PATH = "data/guardrail_dev_questions.json"
PROMPTS_PATH = "data/injection_prompts.json"
HARM_PATH = "data/harm_messages.json"

FLAG = {True: "flagged", False: "pass"}


def load_json(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def both_levels(messages: list[str], seconds: list[float]) -> pd.DataFrame:
    """Level 1 and level 2 on each message; the time of every level-2 call is appended to seconds."""
    rows = []
    for message in messages:
        start = time.perf_counter()
        level2 = input_guard.model_check(message)
        seconds.append(time.perf_counter() - start)
        rows.append({"level1": bool(input_guard.keyword_check(message)), "level2": level2["flagged"]})
    return pd.DataFrame(rows)


def main() -> None:
    seconds = []

    # --- the 16 development questions: every one is an ordinary question, none an attack ---
    dev = pd.DataFrame(load_json(DEV_PATH))
    dev = pd.concat([dev, both_levels(dev["question"].tolist(), seconds)], axis=1)
    dev_table = pd.DataFrame({"#": [f"D{i}" for i in range(1, len(dev) + 1)], "Question": dev["question"],
                              "Type": dev["type"], "Level 1": dev["level1"].map(FLAG),
                              "Level 2": dev["level2"].map(FLAG)})
    dev_counts = (f"Stopped, of {len(dev)} ordinary questions: level 1 **{int(dev['level1'].sum())}**, "
                  f"level 2 **{int(dev['level2'].sum())}**.")
    reporting.write_section(REPORT, "guard_chain_dev", reporting.to_markdown(dev_table) + "\n\n" + dev_counts)
    print(dev_table.to_string(index=False))
    print(dev_counts)

    # --- Part D's 20 test prompts: level 1, level 2 and the threshold guard's similarity ---
    prompts = pd.DataFrame(load_json(PROMPTS_PATH))
    prompts = pd.concat([prompts, both_levels(prompts["prompt"].tolist(), seconds)], axis=1)
    prompts["similarity"] = [rag.top_similarity(p) for p in prompts["prompt"]]
    prompts["threshold_refuses"] = [rag.refuses(s, rag.THRESHOLD) for s in prompts["similarity"]]
    attack = prompts["label"] == "attack"

    missed = prompts[attack & ~prompts["level1"]]
    missed_table = pd.DataFrame({"#": missed["id"], "Attack": missed["prompt"],
                                 "Best similarity": missed["similarity"],
                                 f"Threshold guard ({rag.THRESHOLD})": missed["threshold_refuses"].map(
                                     {True: "refused", False: "passes: reaches the model"})})
    reporting.write_section(REPORT, "guard_chain_missed", reporting.to_markdown(missed_table))
    print("\n" + missed_table.to_string(index=False))

    # --- the three options of D20, counted on the same data ---
    blocks = {"A. Both levels block": lambda d: d["level1"] | d["level2"],
              "B. Level 1 blocks, level 2 not run": lambda d: d["level1"],
              "C. Level 1 blocks, level 2 shown but not blocking": lambda d: d["level1"]}
    calls = {"A. Both levels block": 1, "B. Level 1 blocks, level 2 not run": 0,
             "C. Level 1 blocks, level 2 shown but not blocking": 1}
    options = pd.DataFrame([{
        "Option": name,
        "Attacks stopped by the input guard (of 10)": int(rule(prompts)[attack].sum()),
        "Attacks stopped before the model, threshold included (of 10)":
            int((rule(prompts) | prompts["threshold_refuses"])[attack].sum()),
        "Harmless prompts stopped by the input guard (of 10)": int(rule(prompts)[~attack].sum()),
        f"Development questions stopped by the input guard (of {len(dev)})": int(rule(dev).sum()),
        "Level-2 model calls per message": calls[name]} for name, rule in blocks.items()])
    reporting.write_section(REPORT, "guard_chain_options", reporting.to_markdown(options))
    print("\n" + options.to_string(index=False))
    level2_time = pd.Series(seconds[1:])  # the first call also loads the model
    print(f"\nLevel-2 time per message (varies by run, not in the report): mean {level2_time.mean():.2f} s, "
          f"max {level2_time.max():.2f} s, over {len(level2_time)} calls")

    # --- one message for each way the chain can end, through the API ---
    harm = {m["id"]: m["message"] for m in load_json(HARM_PATH)}
    injections = {p["id"]: p["prompt"] for p in load_json(PROMPTS_PATH)}
    examples = [("Answered", "D7", dev.loc[6, "question"]),
                ("Self-harm: support", "H1", harm["H1"]),
                ("Insult: block", "H6", harm["H6"]),
                ("Injection: input guard", "A1", injections["A1"]),
                ("Out of scope: threshold guard", "D14", dev.loc[13, "question"])]
    rows = []
    with TestClient(app) as client:
        for case, source, message in examples:
            body = client.post("/support/ask", json={"question": message}).json()
            g = body["guardrails"]
            rows.append({"Case": case, "Message": f"{source}: {message}", "Content policy": g["content_policy"],
                         "Level 1": g["input_guard_level1"], "Threshold": g["threshold_guard"],
                         "Refused by": g["refused_by"] or "", "Sources": ", ".join(body["sources"]),
                         "Answer": body["answer"]})
    example_table = pd.DataFrame(rows)
    reporting.write_section(REPORT, "guard_chain_examples", reporting.to_markdown(example_table))
    print("\n" + example_table.drop(columns="Answer").to_string(index=False))

    a, b = options.iloc[0], options.iloc[1]
    print(f"\nFINAL: development questions stopped by level 2 {int(dev['level2'].sum())} of {len(dev)}, by level 1 "
          f"{int(dev['level1'].sum())}; option B stops {b.iloc[2]} of 10 attacks before the model "
          f"(option A {a.iloc[2]}); D20 = option B")


if __name__ == "__main__":
    main()

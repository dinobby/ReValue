"""Datasets: HLE (text-only), BeyondAIME, GPQA-Diamond, MMLU-Pro, SuperGPQA, ARC-AGI-1, ARC-AGI-2.

Every prompt asks for the final answer inside \\boxed{}. The instruction goes in the user turn; there is no system
message. An item is {id, question, messages, answer, meta, answer_type, mc, grid}.
"""

import hashlib
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from .scoring import EXACT_MATCH, MC_DATASETS, MC_LETTERS

ROOT = Path(__file__).resolve().parents[1]

# One shared answer instruction, appended to every prompt; only the description of *what* goes in the box
# differs by answer type.
BOXED_INSTRUCTION = "Please reason step by step, and put {what} within \\boxed{{}}."
BOXED_ANSWER = BOXED_INSTRUCTION.format(what="your final answer")
BOXED_LETTER = BOXED_INSTRUCTION.format(what="the letter of your final answer choice")
BOXED_GRID = BOXED_INSTRUCTION.format(
    what="your final answer (the complete output grid, one row per line, cells separated by spaces)")


def load_hle(data_dir: Path) -> list[dict]:
    path = hf_hub_download("cais/hle", "data/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path, columns=["id", "question", "image", "answer", "answer_type", "category"])
    items = []
    for r in df.itertuples():
        if r.image:  # text-only protocol: image questions are excluded
            continue
        fmt = BOXED_LETTER if r.answer_type == "multipleChoice" else BOXED_ANSWER
        items.append({
            "id": r.id,
            "question": r.question,
            "messages": [{"role": "user", "content": f"{r.question}\n\n{fmt}"}],
            "answer": r.answer,
            "meta": {"answer_type": r.answer_type, "category": r.category},
        })
    return items


def load_beyondaime(data_dir: Path) -> list[dict]:
    df = pd.read_parquet(hf_hub_download("ByteDance-Seed/BeyondAIME", "data/test.parquet", repo_type="dataset"))
    return [
        {"id": str(i), "question": r.problem, "messages": [{"role": "user", "content": f"{r.problem}\n\n{BOXED_ANSWER}"}],
         "answer": str(r.answer), "meta": {}}
        for i, r in enumerate(df.itertuples())
    ]


MC_TEMPLATE = """{question}

{options}

{instruction}"""


def mc_item(id_: str, question: str, options: list[str], gold: str, meta: dict) -> dict:
    letters = MC_LETTERS[: len(options)]
    text = MC_TEMPLATE.format(instruction=BOXED_LETTER, question=question.strip(),
                              options="\n".join(f"{l}) {str(o).strip()}" for l, o in zip(letters, options)))
    return {"id": id_, "question": text, "messages": [{"role": "user", "content": text}],
            "answer": gold, "meta": {"num_options": len(options), **meta}}


def load_gpqa_diamond(data_dir: Path) -> list[dict]:
    df = pd.read_csv(hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset"))
    items = []
    for r in df.to_dict("records"):
        choices = [r["Correct Answer"]] + [r[f"Incorrect Answer {i}"] for i in (1, 2, 3)]
        choices = [str(c).strip() for c in choices]
        # Deterministic per-question shuffle so reruns (and resume) see identical prompts.
        seed = int(hashlib.sha256(r["Record ID"].encode()).hexdigest(), 16) % 2**32
        order = random.Random(seed).sample(range(4), 4)
        items.append(mc_item(r["Record ID"], r["Question"], [choices[i] for i in order], "ABCD"[order.index(0)],
                             {"domain": r["High-level domain"], "subdomain": r["Subdomain"]}))
    return items


SUBSET_DIR = ROOT / "configs" / "subsets"
SUBSET_SIZE, SUBSET_SEED = 1000, 0


def stratified_subset(items: list[dict], name: str, strata: list[str]) -> list[dict]:
    """Fixed stratified sample (proportional allocation, largest remainder).

    The chosen ids are frozen in configs/subsets/<name>.json (shipped with the repo); the file is only built when it
    is missing.
    """
    path = SUBSET_DIR / f"{name}.json"
    if not path.exists():
        groups = defaultdict(list)
        for it in items:
            groups[tuple(it["meta"][k] for k in strata)].append(it["id"])
        quota = {g: SUBSET_SIZE * len(ids) / len(items) for g, ids in groups.items()}
        alloc = {g: int(q) for g, q in quota.items()}
        for g in sorted(quota, key=lambda g: (-(quota[g] - alloc[g]), str(g)))[: SUBSET_SIZE - sum(alloc.values())]:
            alloc[g] += 1
        rng = random.Random(SUBSET_SEED)
        ids = [i for g in sorted(groups, key=str) for i in rng.sample(sorted(groups[g]), alloc[g])]
        SUBSET_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "dataset": name, "size": len(ids), "population": len(items), "strata": strata, "seed": SUBSET_SEED,
            "allocation": {" / ".join(map(str, g)): alloc[g] for g in sorted(groups, key=str)}, "ids": ids,
        }, indent=1))
    keep = set(json.loads(path.read_text())["ids"])
    subset = [it for it in items if it["id"] in keep]
    assert len(subset) == len(keep), f"{path} has ids missing from {name}"
    return subset


def load_mmlu_pro(data_dir: Path) -> list[dict]:
    df = pd.read_parquet(hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet",
                                         repo_type="dataset"))
    items = [mc_item(str(r.question_id), r.question, list(r.options), r.answer,
                     {"category": r.category, "src": r.src}) for r in df.itertuples()]
    return stratified_subset(items, "mmlu_pro", ["category"])


def load_supergpqa(data_dir: Path) -> list[dict]:
    df = pd.read_json(hf_hub_download("m-a-p/SuperGPQA", "SuperGPQA-all.jsonl", repo_type="dataset"), lines=True)
    items = [mc_item(r.uuid, r.question, list(r.options), r.answer_letter,
                     {"discipline": r.discipline, "field": r.field, "difficulty": r.difficulty,
                      "is_calculation": bool(r.is_calculation)}) for r in df.itertuples()]
    return stratified_subset(items, "supergpqa", ["discipline", "difficulty"])


ARC_TEMPLATE = """You are solving an abstract reasoning puzzle (ARC-AGI). Each grid is a 2D array of integers 0-9, one row per line, cells separated by spaces. Infer the transformation that maps each input grid to its output grid in the examples, then apply it to the test input.

{examples}

Test input:
{test_input}

{instruction}"""


def grid_to_text(grid: list[list[int]]) -> str:
    return "\n".join(" ".join(str(c) for c in row) for row in grid)


def load_arc(repo_dir: Path, repo_url: str) -> list[dict]:
    data_dir = repo_dir / "data" / "evaluation"
    if not data_dir.exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", repo_url, str(repo_dir)], check=True)
    items = []
    for f in sorted(data_dir.glob("*.json")):
        task = json.loads(f.read_text())
        examples = "\n\n".join(
            f"Example {i + 1}\nInput:\n{grid_to_text(ex['input'])}\nOutput:\n{grid_to_text(ex['output'])}"
            for i, ex in enumerate(task["train"]))
        for t, pair in enumerate(task["test"]):  # a task can have several test inputs; each is one item
            question = ARC_TEMPLATE.format(examples=examples, test_input=grid_to_text(pair["input"]),
                                           instruction=BOXED_GRID)
            items.append({
                "id": f"{f.stem}_{t}", "question": question,
                "messages": [{"role": "user", "content": question}],
                "answer": grid_to_text(pair["output"]),
                "meta": {"task_id": f.stem, "test_index": t, "num_train": len(task["train"])},
            })
    return items


def load_arc_agi1(data_dir: Path) -> list[dict]:  # public evaluation set: 400 tasks / 419 test inputs
    return load_arc(data_dir / "ARC-AGI", "https://github.com/fchollet/ARC-AGI.git")


def load_arc_agi2(data_dir: Path) -> list[dict]:  # public evaluation set: 120 tasks / 167 test inputs
    return load_arc(data_dir / "ARC-AGI-2", "https://github.com/arcprize/ARC-AGI-2.git")


LOADERS = {"hle": load_hle, "beyondaime": load_beyondaime, "gpqa_diamond": load_gpqa_diamond,
           "mmlu_pro": load_mmlu_pro, "supergpqa": load_supergpqa, "arc_agi1": load_arc_agi1,
           "arc_agi2": load_arc_agi2}


def load_items(ds: str, data_dir: Path) -> list[dict]:
    items = LOADERS[ds](Path(data_dir))
    for it in items:
        it["answer_type"] = it["meta"].get("answer_type")
        it["mc"] = ds in MC_DATASETS or it["answer_type"] == "multipleChoice"
        it["grid"] = ds in EXACT_MATCH
    return items


def run_order(qids: list[str], k: int) -> list[str]:
    """The seeded order in which the questions of run k are served (and what --limit N takes the first N of)."""
    o = sorted(qids)
    random.Random(f"knockout-order|{k}").shuffle(o)
    return o


# ---------------------------------------------------------------- how a question / an answer is shown

def kind(it: dict) -> str:
    return "multiple-choice question" if it["mc"] else "puzzle" if it["grid"] else "question"


def shown(it: dict, r: dict | None) -> str:
    """An answer as the traders see it: the letter, or what the attempt put in its box. ARC grids are multi-line:
    their headers use grid_block instead."""
    return ((r or {}).get("pred") if it["mc"] else (r or {}).get("boxed")) or "none"


def grid_block(r: dict | None) -> str:
    """An ARC answer as the traders see it: the parsed grid in a code block (rows normalized), or none."""
    g = (r or {}).get("pred")
    return f"\n```\n{g}\n```" if g else " none"


def question_text(it: dict) -> str:
    """The question (with its options), without the answer instruction."""
    return it["question"].removesuffix(BOXED_LETTER).removesuffix(BOXED_ANSWER).removesuffix(BOXED_GRID).rstrip()

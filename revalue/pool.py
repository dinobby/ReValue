"""The attempts behind a market: the pool of scored attempts per question, and each attempt's condensed solution."""

import asyncio
import copy
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

from .config import Config
from .data import question_text
from .scoring import log, score_response

REASONING_HEAD, REASONING_TAIL = 10_000, 50_000  # characters of an attempt's reasoning shown to its condenser
SOLVER_TAIL = 6_000
RESPONSE_MAX = 8_000


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- the pool

def _score(job):
    """Pool worker: score light rows [(key, dataset, gold, response, answer_type)]."""
    out = []
    for key, ds, gold, resp, atype in job:
        sc = score_response(ds, gold, resp, atype)
        out.append((key, {"pred": sc["pred"] if sc["boxed"] is not None else None, "boxed": sc["boxed"],
                          "method": sc["method"], "correct": bool(sc["correct"])}))
    return out


class AttemptPool:
    """The attempts of one dataset. The pool of question q is cfg.entries(q): the seats' models in a seeded order per
    question, round-robin over their samples. Rows are scored once and cached in <market dir>/pool.json (rebuilt when
    an attempts file or the layout changes). Full rows (reasoning, response) are read from the attempts file by byte
    offset when they are needed."""

    def __init__(self, cfg: Config, ds: str, data: dict):
        self.cfg, self.ds, self.d = cfg, ds, data

    @classmethod
    def load(cls, cfg: Config, ds: str, items: list[dict]) -> "AttemptPool":
        from multiprocessing import Pool

        path = cfg.market_dir(ds) / "pool.json"
        models = list(cfg.models)
        files = {m: str(cfg.attempts_path(m, ds)) for m in models}
        for m, f in files.items():
            if not Path(f).exists():
                raise SystemExit(f"missing {f}: run `python -m revalue.generate` first")
        sig = {"models": models, "quota": cfg.quota, "replicate": cfg.k,
               "files": {m: [f, Path(f).stat().st_size] for m, f in files.items()}}
        if path.exists():
            data = json.loads(path.read_text())
            if data["sig"] == sig:
                return cls(cfg, ds, data)
            log("pool", f"{ds}: {path} is stale (attempts or layout changed); rebuilding")
        t0 = time.time()
        qids = {it["id"] for it in items}
        atype = {it["id"]: it["answer_type"] for it in items}
        rows, light = {m: {} for m in models}, []
        for m, f in files.items():  # the last error-free row of each (question, sample) wins
            need = {cfg.k * cfg.quota[m] + i for i in range(cfg.quota[m])}
            off = 0
            with open(f, "rb") as fh:
                for line in fh:
                    pos, off = off, off + len(line)
                    r = json.loads(line)
                    if r.get("error") or r["id"] not in qids or int(r["sample"]) not in need:
                        continue
                    rows[m].setdefault(r["id"], {})[str(r["sample"])] = {
                        "off": pos, "tok": r.get("completion_tokens") or 0, "finish": r.get("finish_reason"),
                        "_score": (r["answer"], r.get("response"), atype[r["id"]])}
        for m in models:
            for q, by in rows[m].items():
                for s, r in by.items():
                    light.append(((m, q, s), ds, *r.pop("_score")))
        log("pool", f"{ds}: scoring {len(light)} attempts of {', '.join(models)}")
        with Pool(min(32, os.cpu_count() or 8)) as pool:
            for part in pool.imap_unordered(_score, [light[i:i + 200] for i in range(0, len(light), 200)]):
                for (m, q, s), sc in part:
                    rows[m][q][s].update(sc)
        missing = Counter()
        for q in qids:
            missing.update(m for m, s in cfg.entries(q) if str(s) not in rows[m].get(q, {}))
        data = {"sig": sig, "files": files, "rows": rows, "missing": {m: missing[m] for m in models}}
        tmp = path.with_suffix(".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data))
        tmp.replace(path)
        log("pool", f"{ds}: pool built in {time.time() - t0:.0f}s; attempts missing per model {data['missing']}")
        return cls(cfg, ds, data)

    def entries(self, q: str) -> list[tuple[str, int, dict | None]]:
        """The pool of q: (model, sample, scored row or None if the attempt was never generated)."""
        return [(m, s, self.d["rows"][m].get(q, {}).get(str(s))) for m, s in self.cfg.entries(q)]

    def full_row(self, model: str, q: str, s: int) -> dict:
        r = self.d["rows"][model][q][str(s)]
        with open(self.d["files"][model], "rb") as fh:
            fh.seek(r["off"])
            full = json.loads(fh.readline())
        assert full["id"] == q and int(full["sample"]) == s, (model, q, s)
        return {**full, **{f: r[f] for f in ("pred", "boxed", "method", "correct")}}


# ---------------------------------------------------------------- condensing an attempt

def answer_line(it: dict) -> str:
    what = ("the letter of your final answer choice" if it["mc"] else
            "the complete output grid (one row per line, cells separated by spaces; the grid does not count toward "
            "any word limit)" if it["grid"] else "your final answer")
    return ("End with your confidence on its own line as 'CONFIDENCE: <0-100>%' (your honest estimate of the "
            f"probability that your answer is correct), then {what} within \\boxed{{}}.")


def clip_middle(text: str, head: int, tail: int) -> str:
    if len(text) <= head + tail:
        return text
    return text[:head] + "\n\n[... middle of the reasoning omitted ...]\n\n" + text[-tail:]


def solver_text(r: dict | None) -> str:
    """An attempt's own response, shown when its condensed solution has no answer."""
    if r is None:
        return "(this solver produced no output)"
    resp = (r.get("response") or "").strip()
    if resp:
        return resp if len(resp) <= RESPONSE_MAX else resp[:RESPONSE_MAX] + "\n[... truncated ...]"
    tail = (r.get("reasoning") or "")[-SOLVER_TAIL:]
    return "[This solver ran out of its token budget before answering. The last part of its reasoning:]\n..." + tail


def condense_prompt(it: dict, r: dict | None) -> str:
    """The attempt's own model condenses it (and may finish or correct it). The prompt is the one of the paper's
    runs, word for word."""
    reasoning = clip_middle((r or {}).get("reasoning") or "", REASONING_HEAD, REASONING_TAIL)
    resp = ((r or {}).get("response") or "").strip() or "(none: you ran out of budget before answering)"
    return (f"{question_text(it)}\n\nBelow is your own earlier attempt at this question: your reasoning, then your "
            f"final response.\n\n<attempt>\n{reasoning or '(no reasoning recorded)'}\n\n--- final response ---\n"
            f"{resp}\n</attempt>\n\nYou will soon discuss this question with two other expert agents. Prepare by "
            "condensing your attempt into a clear chain of thought of roughly 1,000 tokens (somewhat shorter or longer "
            "is fine): keep the key steps, facts and calculations, and note any step you are unsure about. If the "
            "attempt did not finish, or you now see a mistake in it, you may continue or correct it. "
            + answer_line(it))


class CondenseStore:
    """An attempt's condensed solution depends only on the attempt, so it is made once: results are appended to
    <market dir>/condensed.jsonl (kept; reused after a restart while the prompt is unchanged), and a call in flight is
    awaited by everyone who needs it."""

    def __init__(self, path: Path):
        self.path, self.saved, self.busy, self.reused = path, {}, {}, 0
        if path.exists():
            for line in path.open():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.saved[(r["id"], r["model"], r["sample"])] = r
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("a")

    async def get(self, call, ds: str, it: dict, pool: AttemptPool, model: str, smp: int) -> dict:
        key = (it["id"], model, smp)
        if key not in self.busy:
            self.busy[key] = asyncio.ensure_future(self._one(call, ds, it, pool, model, smp, key))
        try:
            m = await self.busy[key]
        except Exception:
            self.busy.pop(key, None)  # failed: the next one who needs it retries
            raise
        return copy.deepcopy(m)

    async def _one(self, call, ds, it, pool, model, smp, key) -> dict:
        prompt = condense_prompt(it, pool.full_row(model, it["id"], smp))
        h = sha(prompt)
        if (r := self.saved.get(key)) and r["prompt_sha"] == h:
            self.reused += 1
            return r["msg"]
        # the seed key of the paper's runs
        m = await call(model, prompt, f"wide/{it['id']}/{model}/{smp}/compress", it["answer"], it["answer_type"], ds)
        m["attempt"] = [model, smp]
        self.f.write(json.dumps({"id": it["id"], "model": model, "sample": smp, "prompt_sha": h, "msg": m},
                                ensure_ascii=False) + "\n")
        self.f.flush()
        return m

    def close(self):
        self.f.close()


# ---------------------------------------------------------------- resume

class MessageLog:
    """Every trader call's result is appended to <rows>.messages.jsonl as soon as it returns. After a restart, a
    market that was in flight replays its finished calls from here (same keys, same prompts, so the same market) and
    only the calls that never returned are sent again. A saved call is reused only if its prompt is unchanged. On
    open, the entries of questions already done are dropped (the file is rewritten)."""

    def __init__(self, path: Path, done: set):
        self.path, self.saved, self.reused = path, {}, 0
        keep = []
        if path.exists():
            for line in path.open():
                try:  # a crash can leave a half-written last line
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r["id"] not in done:
                    self.saved[r["key"]] = r
                    keep.append(line if line.endswith("\n") else line + "\n")
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(keep))
            tmp.replace(path)
        self.f = path.open("a")

    def get(self, key: str, prompt: str) -> dict | None:
        r = self.saved.pop(key, None)
        if r is None or r["prompt_sha"] != sha(prompt):
            return None
        self.reused += 1
        return r["msg"]

    def put(self, qid: str, key: str, prompt: str, msg: dict):
        self.f.write(json.dumps({"id": qid, "key": key, "prompt_sha": sha(prompt), "msg": msg},
                                ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self, finished: bool):
        self.f.close()
        if finished:  # every row is in the rows file
            self.path.unlink(missing_ok=True)

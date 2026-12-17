"""The prediction market: three traders price the answers that a pool of independent attempts reached.

Per question:
- Pool: the attempts of the models in the three seats (config.Config.entries), every attempt condensed by its own
  model first (pool.CondenseStore). The condensed solution's answer is the attempt's answer (the attempt's own
  response stands in when the condensed solution has none). Equal answers form a cluster (scoring.same_fn).
- Listed answers: the clusters held by at least `min_support` attempts (all of them if none is). One cluster, or one
  listed answer: settled, no trader call. If no listed answer is right the market would be void (every chip refunded),
  so the question is scored wrong without trader calls ("off_table") unless market.trade_off_table is set.
- LMSR market maker (Book): price_j = exp(q_j / b) / sum_k exp(q_k / b), opening price_j proportional to
  (attempts behind j) + 1. A share of answer j pays 1 chip if j is right. Orders are in chips, cut into slices that
  are filled round-robin over the traders in a seeded order. Chips and shares are Decimals rounded to 1e-6; the
  Ledger asserts that traders + house are conserved.
- Traders: each has `budget` chips per question (both rounds together). A trader sees the question and one condensed
  solution per listed answer: the first attempt of the cluster in pool order that its own model did not write (else
  the first), CONFIDENCE lines removed, no model names, the answers in a seeded order per trader. A reply ends with
  BELIEF lines (every listed answer and NONE) and BUY lines.
- Round 1 is sealed: every trader sees the opening prices and quotes only. Round 2 runs only if the traders' round-1
  top picks (highest BELIEF) differ: each sees the opening and current prices, its holdings, its own round-1 reply and
  the chips it has left, never the others' orders. Buy only.
- A reply without a valid BELIEF block (cut at the token budget, or finished without it) gets a forced pick: the
  prompt in the model's chat template + its own output + "Time is up..." + the end of thinking + "BEST ANSWER: ",
  constrained to the answer labels. The pick gets BELIEF 60 (the rest split evenly) and min(5, chips left) chips.
- Close: the listed answer with the highest price is the final answer (ties: more attempts, then a seeded coin).

    python -m revalue.market --config configs/market.yaml [--dataset hle] [--limit 20]

Rows: <output_dir>/market/<run_name>/<dataset>/market.jsonl (one per question; a rerun resumes). While a run is in
flight its trader calls are in market.messages.jsonl; the traders' thinking is kept in market.reasoning.jsonl.
"""

import argparse
import asyncio
import copy
import json
import random
import re
import time
from collections import Counter, defaultdict
from decimal import ROUND_DOWN, Decimal, getcontext
from pathlib import Path
from types import SimpleNamespace

from . import scoring
from .client import Client, PrioritySemaphore, read_jsonl
from .config import Config
from .data import grid_block, kind, load_items, question_text, run_order, shown
from .pool import AttemptPool, CondenseStore, MessageLog, sha, solver_text
from .scoring import log

B_DEFAULT = 10
BUDGET_DEFAULT = 10
MIN_SUPPORT = 2
SLICE = Decimal("0.5")
FORCE_CHIPS = Decimal(5)
FORCE_BELIEF = 60.0
getcontext().prec = 50
Q6 = Decimal("0.000001")
# an answer token: the label (a number), NONE, or what the answer is (a letter / number; mapped back by `alias`)
TOKEN = r"(NONE|\d+|[A-Z](?![A-Z]))"
BELIEF_RE = re.compile(r"BELIEF\s*(?:FOR\s*)?(?:ANSWER\s*)?#?\s*" + TOKEN + r"(?:\s*[:=]\s*|\s+)(\d{1,3}(?:\.\d+)?)", re.I)
BUY_RE = re.compile(r"BUY\s*(?:ANSWER\s*)?#?\s*" + TOKEN + r"(?:\s*[:,=]\s*|\s+)(\d+(?:\.\d+)?)", re.I)
PICK_RE = re.compile(r"BEST\s*ANSWER\s*:\s*" + TOKEN, re.I)
CONF_LINE = re.compile(r"(?im)^[^\S\n]*[*_]*CONFIDENCE[*_]*\s*:.*$")
FORCE_THINK = "Time is up. I must stop thinking and place my order now."
FORCE_AFTER = "Time is up, so here is my pick."
FORCE_HEAD = "BEST ANSWER: "


def qz(x: Decimal) -> Decimal:
    return x.quantize(Q6, rounding=ROUND_DOWN)


def fl(x) -> float:
    return round(float(x), 6)


# ---------------------------------------------------------------- the market

class Book:
    """LMSR market maker over the listed answers: q_j = shares of j sold; price_j = softmax(q / b)."""

    def __init__(self, p0: dict, b):
        self.b = Decimal(b)
        self.q = {j: self.b * Decimal(p).ln() for j, p in p0.items()}

    def prices(self) -> dict:
        m = max(self.q.values())
        z = {j: ((v - m) / self.b).exp() for j, v in self.q.items()}
        s = sum(z.values())
        return {j: v / s for j, v in z.items()}

    def shares_for(self, j, chips: Decimal) -> Decimal:
        """Shares of j that `chips` buy now: the cost b ln(1 - p + p e^{x/b}) = chips, solved for x."""
        p = self.prices()[j]
        return self.b * (((chips / self.b).exp() - 1 + p) / p).ln()

    def buy(self, j, chips: Decimal) -> Decimal:
        x = self.shares_for(j, chips)
        self.q[j] += x
        return x

    def clone(self) -> "Book":
        c = copy.copy(self)
        c.q = dict(self.q)
        return c


class Ledger:
    """Every chip movement of one market: traders' chips, the house, shares held; conservation asserted."""

    def __init__(self, traders: list[str], budget):
        self.chips = {t: Decimal(budget) for t in traders}
        self.spent = {t: Decimal(0) for t in traders}
        self.shares = {t: defaultdict(Decimal) for t in traders}
        self.house = Decimal(0)
        self.total = sum(self.chips.values())
        self.entries = []

    def check(self):
        assert sum(self.chips.values()) + self.house == self.total, "chips not conserved"
        assert all(v >= 0 for v in self.chips.values()), "negative chips"

    def fill(self, t: str, j, chips: Decimal, shares: Decimal, rnd: int):
        assert Decimal(0) < chips <= self.chips[t], (t, chips, self.chips[t])
        self.chips[t] -= chips
        self.spent[t] += chips
        self.house += chips
        self.shares[t][j] += shares
        self.entries.append({"kind": "fill", "round": rnd, "trader": t, "outcome": j, "chips": str(chips),
                             "shares": str(shares)})
        self.check()

    def settle(self, right: set):
        """Shares of a right answer pay 1 chip each; no right answer listed -> void, every spent chip refunded."""
        for t in self.chips:
            pay = self.spent[t] if not right else sum((v for j, v in self.shares[t].items() if j in right), Decimal(0))
            if pay:
                self.chips[t] += pay
                self.house -= pay
                self.entries.append({"kind": "refund" if not right else "payout", "trader": t, "chips": str(pay)})
        self.check()


def execute(book: Book, led: Ledger, orders: dict, seq: list[str], rnd: int, slice_: Decimal = SLICE) -> dict:
    """Fill each trader's orders {t: [(outcome, chips), ...]} in pieces of `slice_` chips, round-robin over `seq`;
    returns {t: {outcome: [chips, shares]}}."""
    left = {t: [[j, c] for j, c in orders.get(t, [])] for t in seq}
    got = {t: defaultdict(lambda: [Decimal(0), Decimal(0)]) for t in seq}
    while any(c > 0 for t in seq for _, c in left[t]):
        for t in seq:
            for o in left[t]:
                if o[1] > 0:
                    s = min(slice_, o[1])
                    x = qz(book.buy(o[0], s))
                    led.fill(t, o[0], s, x, rnd)
                    o[1] -= s
                    got[t][o[0]][0] += s
                    got[t][o[0]][1] += x
    return got


def opening(support: dict) -> dict:
    tot = sum(v + 1 for v in support.values())
    return {j: Decimal(v + 1) / Decimal(tot) for j, v in support.items()}


# ---------------------------------------------------------------- prompts (those of the paper's runs, word for word)

def rules(budget) -> str:
    return (
        "How the market works:\n"
        "- One share of an answer pays 1 chip if that answer is correct and nothing otherwise.\n"
        "- The price of an answer is the market's current estimate of the probability that it is correct. The opening "
        "prices come from how many of the independent attempts reached each answer. The prices of the listed answers "
        "add up to 1.\n"
        "- Buying an answer raises its price, so a larger order pays a higher average price per share. The quotes say "
        "how many shares a number of chips buys now.\n"
        "- A cheap answer pays more if it is right: at a price of 0.20, every chip spent returns about 5 chips if that "
        "answer is correct. If none of the listed answers is correct, the market is void and every chip is refunded.\n"
        "- When the market closes, the answer with the highest price becomes the group's final answer.\n"
        "- There are at most two rounds. In the first round all three traders order at the same time without seeing "
        "one another's orders. If there is a second round, you will see the prices after the first round, but not "
        "who bought what, and you may buy more with the chips you have left.\n"
        f"- You have {budget} chips for this question in total. Chips you do not spend are kept.")


def ans_head(it: dict, label: str, ans: dict) -> str:
    if it["grid"]:
        return f"### Answer {label}, final answer grid:{grid_block(ans)}"
    return f"### Answer {label} (final answer: {shown(it, ans)})"


def quote_line(book: Book, j, opened: Decimal | None = None) -> str:
    p = book.prices()[j]
    x1, x5 = book.shares_for(j, Decimal(1)), book.shares_for(j, Decimal(5))
    moved = f"Opening price {float(opened):.2f}, price now {float(p):.2f}" if opened is not None else \
        f"Price {float(p):.2f}"
    return (f"{moved}. 1 chip buys {float(x1):.2f} shares; 5 chips buy {float(x5):.2f} shares (each share pays 1 chip "
            "if this answer is correct).")


def end_lines(budget_left) -> str:
    return ("End with these lines and nothing after them:\n"
            "BELIEF <answer number>: <0-100>   (one line per listed answer: your probability that it is the correct "
            "one; <answer number> is the number in its 'Answer <number>' heading, not the answer itself)\nBELIEF NONE: <0-100>   (your probability that none of the listed answers is correct; all your BELIEF "
            "numbers add up to 100)\n"
            f"BUY <answer number> <chips>   (zero or more lines; at most {float(budget_left):g} chips in total)")


def listing(min_support: int) -> str:
    return ("every final answer that at least two of the attempts reached" if min_support == 2 else
            f"every final answer that at least {min_support} of the attempts reached" if min_support > 2 else
            "every final answer the attempts reached")


def r1_prompt(it: dict, n: int, view: list, book: Book, budget, min_support: int = MIN_SUPPORT) -> str:
    """view: [(label, outcome, candidate)] in the order this trader sees them."""
    blocks = "\n\n".join(f"{ans_head(it, lab, c['ans'])}\n{quote_line(book, j)}\n\n{c['text']}" for lab, j, c in view)
    return (f"You are one of three traders in a prediction market on the {kind(it)} below. {n} independent attempts "
            f"were made to solve it. The market lists {listing(min_support)}, each "
            "with one attempt's condensed solution.\n\n"
            f"{rules(budget)}\n\n### Question\n{question_text(it)}\n\n{blocks}\n\n### Your task (round 1)\n"
            "Check each solution yourself: verify the disputed steps. Then decide what each answer is worth to you and "
            f"place your orders. Briefly justify your view. {end_lines(budget)}")


def r2_prompt(it: dict, n: int, view: list, book: Book, p0: dict, holds: dict, own_reply: str, left, budget,
              min_support: int = MIN_SUPPORT) -> str:
    blocks = "\n\n".join(f"{ans_head(it, lab, c['ans'])}\n{quote_line(book, j, p0[j])}\n\n{c['text']}"
                         for lab, j, c in view)
    have = [f"{float(holds[j]):.2f} shares of Answer {lab}" for lab, j, _ in view if holds.get(j)]
    return (f"You are one of three traders in a prediction market on the {kind(it)} below. {n} independent attempts "
            f"were made to solve it. The market lists {listing(min_support)}, each "
            "with one attempt's condensed solution.\n\n"
            f"{rules(budget)}\n\n### Question\n{question_text(it)}\n\n{blocks}\n\n"
            f"### Your round-1 reply\n{own_reply.strip() or '(none)'}\n\n### Your position\n"
            f"You hold {', '.join(have) if have else 'no shares'}. You have {fl(left):g} chips left.\n\n"
            "### Your task (round 2, the last round)\nThe prices moved because of the round-1 orders (yours and the "
            "other two traders'). Check again where you need to, then give your updated beliefs and any further orders. "
            f"Briefly justify your view. {end_lines(fl(left))}")


# ---------------------------------------------------------------- replies

BLOCK_LINE = re.compile(r"^\s*[-•>`]*\s*(?:BELIEF|BUY)\b", re.I)
FENCE_LINE = re.compile(r"^\s*(?:```|~~~)\s*\w*\s*$")


def label_of(tok: str, labels: list[str], alias: dict | None) -> str | None:
    tok = tok.upper()
    return tok if tok in labels or tok == "NONE" else (alias or {}).get(tok)


def parse_reply(content: str, labels: list[str], alias: dict | None = None) -> dict:
    """The last block of BELIEF / BUY lines (a run of such lines, blank lines and code fences that holds a BELIEF
    line; text after it is ignored); without one, the last BELIEF per label anywhere and no orders. An answer may be
    named by its label or, via `alias`, by what it is (on multiple-choice questions traders sometimes write
    'BELIEF I: 90' for the answer I). ok = some listed answer has a positive belief."""
    text = (content or "").replace("*", "")
    block, run = "", []
    for line in text.splitlines() + [""]:
        if BLOCK_LINE.match(line) or FENCE_LINE.match(line) or (run and not line.strip()):
            run.append(line)
            continue
        if any(re.match(r"^\s*[-•>`]*\s*BELIEF\b", x, re.I) for x in run):
            block = "\n".join(run)
        run = []
    if any(re.match(r"^\s*[-•>`]*\s*BELIEF\b", x, re.I) for x in run):
        block = "\n".join(run)
    block, text = block.replace("`", ""), text.replace("`", "")
    bel = {}
    for m in BELIEF_RE.finditer(block or text):
        if (lab := label_of(m.group(1), labels, alias)) is not None:
            bel[lab] = min(float(m.group(2)), 100.0)
    buys = defaultdict(Decimal)
    for m in BUY_RE.finditer(block):
        lab = label_of(m.group(1), labels, alias)
        if lab not in (None, "NONE") and Decimal(m.group(2)) > 0:
            buys[lab] += Decimal(m.group(2))
    return {"belief": bel, "buys": {k: v for k, v in buys.items()}, "ok": any(bel.get(l, 0) > 0 for l in labels)}


def aliases(it: dict, seen_by: list[tuple[str, dict]]) -> dict:
    """What each listed answer is, as the trader sees it (a letter, or the boxed text), -> its label, when unique and
    not itself a label."""
    labels = {lab for lab, _ in seen_by}
    seen = Counter(shown(it, c["ans"]).strip().upper() for _, c in seen_by)
    out = {}
    for lab, c in seen_by:
        a = shown(it, c["ans"]).strip().upper()
        if seen[a] == 1 and a not in labels and a != "NONE":
            out[a] = lab
    return out


def scale_orders(buys: dict, left: Decimal) -> tuple[dict, bool]:
    tot = sum(buys.values(), Decimal(0))
    if tot <= left:
        return {k: qz(v) for k, v in buys.items() if qz(v) > 0}, False
    return {k: qz(v * left / tot) for k, v in buys.items() if qz(v * left / tot) > 0}, True


def top_pick(belief: dict, buys: dict, order: list) -> object:
    """The answer with the highest BELIEF (ties: more chips bought, then the earlier in `order`); None if none."""
    cand = [j for j in order if belief.get(j, 0) > 0]
    if not cand:
        return None
    return max(cand, key=lambda j: (belief[j], buys.get(j, 0), -order.index(j)))


# ---------------------------------------------------------------- candidates, clusters, the gate

def seeded(*parts) -> random.Random:
    return random.Random("market|" + "|".join(map(str, parts)))


async def gather_all(*aws):
    """asyncio.gather that lets every sibling finish (and log its call) before raising the first error, so a failed
    question leaves no calls running in the background."""
    res = await asyncio.gather(*aws, return_exceptions=True)
    for r in res:
        if isinstance(r, BaseException):
            raise r
    return res


def strip_conf(text: str) -> str:
    return CONF_LINE.sub("", text or "").strip()


def make_cands(q: str, pool, ent: list, msgs: list) -> list[dict]:
    """The candidates of one question from its pool entries and their condensed solutions (None: the attempt was
    never generated). An attempt with no answer in either form is not a candidate."""
    cands = []
    for i, ((m, s, r), cm) in enumerate(zip(ent, msgs)):
        if cm is not None and cm.get("pred") is not None:
            src, ans, text = "condensed", cm, strip_conf(cm["content"])
        elif r is not None and r.get("pred") is not None:
            src, ans, text = "original", r, strip_conf(solver_text(pool.full_row(m, q, s)))
        else:
            continue
        cands.append({"i": i, "model": m, "sample": s, "source": src, "text": text,
                      "ans": {f: ans.get(f) for f in ("pred", "boxed", "method", "correct")}})
    return cands


def clusters_of(cands: list[dict], same) -> list[list[int]]:
    """Answer clusters over the candidates (indices into cands), greedy in pool order with each answer compared to a
    cluster's first member; sorted by size, ties to the earlier cluster."""
    cl: list[list[int]] = []
    for i, c in enumerate(cands):
        for g in cl:
            if same(cands[g[0]]["ans"], c["ans"]):
                g.append(i)
                break
        else:
            cl.append([i])
    return sorted(cl, key=lambda g: (-len(g), g[0]))


class ClusterCache:
    """Answer clusters per question, keyed by the candidates' (pool index, source, box), in <market dir>/clusters.jsonl
    (kept): Math-Verify's pairwise checks are slow on free-form answers, and a stall in it counts as "different", so a
    cached result also keeps the clusters the same across reruns."""

    def __init__(self, path: Path | None):
        self.path, self.saved = path, {}
        if path and path.exists():
            for r in read_jsonl(path):
                self.saved[r["id"]] = r

    @staticmethod
    def sig(cands: list[dict]) -> str:
        return sha(json.dumps([[c["i"], c["source"], c["ans"]["boxed"]] for c in cands]))

    def clusters(self, q: str, cands: list[dict], same) -> list[list[int]]:
        s = self.sig(cands)
        if (r := self.saved.get(q)) and r["sig"] == s:
            return r["clusters"]
        cl = clusters_of(cands, same)
        self.saved[q] = {"id": q, "sig": s, "clusters": cl}
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(self.saved[q]) + "\n")
        return cl


def gate(cands: list[dict], cl: list[list[int]], min_support: int = MIN_SUPPORT) -> tuple[str, list[int]]:
    """(state, listed clusters): settled / settled_pruned / no_answer / off_table / market."""
    if not cl:
        return "no_answer", []
    if len(cl) == 1:
        return "settled", [0]
    listed = [j for j, g in enumerate(cl) if len(g) >= min_support] or list(range(len(cl)))
    if len(listed) == 1:
        return "settled_pruned", listed
    if not any(cands[cl[j][0]]["ans"]["correct"] for j in listed):
        return "off_table", listed
    return "market", listed


def views_of(q: str, k: int, seats: dict, cands: list[dict], cl: list[list[int]], listed: list[int]) -> dict:
    """Per trader: [(label, cluster, representative candidate index)] in its seeded order. seats: {seat: its model}."""
    out = {}
    for t, model in seats.items():
        order = list(listed)
        seeded(q, k, t, "labels").shuffle(order)
        rep = {j: next((c for c in cl[j] if cands[c]["model"] != model), cl[j][0]) for j in listed}
        out[t] = [(str(x + 1), j, rep[j]) for x, j in enumerate(order)]
    return out


# ---------------------------------------------------------------- one question

class QCall:
    """The client for one question: each call first waits for a slot of its model's PrioritySemaphore at the
    question's position in the run order, so the earliest questions are served first (and finish first)."""

    def __init__(self, client, prio: dict, pos: int):
        self.client, self.prio, self.pos = client, prio, pos

    async def __call__(self, agent, prompt, key, gold, atype, ds):
        async with self.prio[agent].slot(self.pos):
            return await self.client(agent, prompt, key, gold, atype, ds)

    def render(self, agent, prompt, m):
        return self.client.render(agent, prompt, m, FORCE_THINK, FORCE_AFTER, FORCE_HEAD)

    async def force(self, agent, text, key, choices):
        async with self.prio[agent].slot(self.pos):
            return await self.client.force(agent, text, key, choices, FORCE_HEAD)


async def one(qcall, S, it: dict, pool, store, log_, rlog, base: dict) -> dict:
    """The market of one question. S: the run's settings (see `settings`)."""
    q, k, n, traders = it["id"], S.k, S.n, list(S.seats)
    ent = pool.entries(q)

    async def condense(m, s, r):
        return None if r is None else await store.get(qcall, S.dataset, it, pool, m, s)

    msgs = await gather_all(*(condense(m, s, r) for m, s, r in ent))
    cands = make_cands(q, pool, ent, msgs)
    cl = S.ccache.clusters(q, cands, S.same) if S.ccache else clusters_of(cands, S.same)
    cid = {c: j for j, g in enumerate(cl) for c in g}
    state, listed = gate(cands, cl, S.min_support)
    row = {**base, "candidates": [{f: c[f] for f in ("i", "model", "sample", "source")} | {
        "boxed": c["ans"]["boxed"], "correct": bool(c["ans"]["correct"]), "cluster": cid[x]}
        for x, c in enumerate(cands)],
        "clusters": [{"members": g, "boxed": cands[g[0]]["ans"]["boxed"], "correct": bool(cands[g[0]]["ans"]["correct"])}
                     for g in cl],
        "listed": listed, "plurality_correct": bool(cl) and bool(cands[cl[0][0]]["ans"]["correct"]),
        "any_correct": any(c["ans"]["correct"] for c in cands),
        "attempt_tokens": sum(int(r.get("tok") or 0) for _, _, r in ent if r),
        "condense_tokens": sum(int(m.get("completion_tokens") or 0) for m in msgs if m), "trade_tokens": 0}
    if state == "off_table" and S.trade_off_table:
        state = "market"
    if state != "market":
        w = cl[listed[0]][0] if state in ("settled", "settled_pruned") else None
        return {**row, "state": state, "winner": cid[w] if w is not None else None,
                "pred": cands[w]["ans"]["pred"] if w is not None else None,
                "boxed": cands[w]["ans"]["boxed"] if w is not None else None,
                "correct": w is not None and bool(cands[w]["ans"]["correct"])}

    support = {j: len(cl[j]) for j in listed}
    right = {j for j in listed if cands[cl[j][0]]["ans"]["correct"]}
    p0 = opening(support)
    book, led = Book(p0, S.b), Ledger(traders, S.budget)
    views = views_of(q, k, S.seats, cands, cl, listed)
    tok = Counter()

    async def ask(t: str, key: str, prompt: str, labels: list[str], alias: dict) -> dict:
        m = log_.get(key, prompt) if log_ is not None else None
        if m is None:
            try:
                m = await qcall(t, prompt, key, it["answer"], it["answer_type"], S.dataset)
            except Exception as e:  # the prompt does not fit the trader's context: the trader abstains
                if "maximum context length" not in str(e):
                    raise
                log("warn", f"{key}: prompt over the context; the trader abstains")
                m = {"content": "", "reasoning": None, "finish_reason": "refused", "completion_tokens": 0,
                     "prompt_tokens": None}
            if rlog is not None:
                rlog.write(json.dumps({"id": q, "key": key, "reasoning": m.get("reasoning")}, ensure_ascii=False) + "\n")
                rlog.flush()
            keep = {f: m.get(f) for f in ("content", "finish_reason", "completion_tokens", "prompt_tokens")}
            keep["reasoning_chars"] = len(m.get("reasoning") or "")
            if not parse_reply(m.get("content"), labels, alias)["ok"]:  # the forced pick continues this output
                keep["reasoning"] = m.get("reasoning")
            if log_ is not None:
                log_.put(q, key, prompt, keep)
            m = keep
        tok[t] += int(m.get("completion_tokens") or 0)
        return m

    async def trade(t: str, rnd: int, prompt: str) -> dict:
        labels = [lab for lab, _, _ in views[t]]
        to = {lab: j for lab, j, _ in views[t]}
        alias = {} if it["grid"] else aliases(it, [(lab, cands[c]) for lab, _, c in views[t]])
        key = f"market/{n}/{q}/{k}/r{rnd}/{t}"
        m = await ask(t, key, prompt, labels, alias)
        pr = parse_reply(m.get("content"), labels, alias)
        rec = {"round": rnd, "content": m.get("content"), "finish_reason": m.get("finish_reason"),
               "completion_tokens": m.get("completion_tokens"), "prompt_tokens": m.get("prompt_tokens"),
               "reasoning_chars": m.get("reasoning_chars", 0), "ok": pr["ok"]}
        bel, buys = pr["belief"], pr["buys"]
        if not pr["ok"]:
            fkey = key + "/force"
            text = qcall.render(t, prompt, m)
            f = log_.get(fkey, text) if log_ is not None else None
            if f is None:
                f = await qcall.force(t, text, fkey, labels)
                if log_ is not None:
                    log_.put(q, fkey, text, f)
            tok[t] += int(f.get("completion_tokens") or 0)
            # the first answer token after the head (a server that does not enforce the choice lets free text follow)
            pm = PICK_RE.search((f.get("content") or "").replace("*", ""))
            pick = label_of(pm.group(1), labels, alias) if pm else None
            rec["forced"] = {"content": f.get("content"), "finish_reason": f.get("finish_reason"),
                             "prompt_tokens": f.get("prompt_tokens"), "completion_tokens": f.get("completion_tokens"),
                             "pick": pick, **({"error": f["error"]} if f.get("error") else {})}
            if pick in labels:
                rest = (100.0 - S.force_belief) / max(1, len(labels) - 1)
                bel = {lab: (S.force_belief if lab == pick else rest) for lab in labels}
                buys = {pick: S.force_chips}
            elif m.get("finish_reason") != "length":  # finished without the block and no usable pick: ask once more
                m2 = await ask(t, key + "/retry", prompt, labels, alias)
                pr2 = parse_reply(m2.get("content"), labels, alias)
                rec["retry"] = {"content": m2.get("content"), "finish_reason": m2.get("finish_reason"),
                                "completion_tokens": m2.get("completion_tokens"), "ok": pr2["ok"]}
                bel, buys = (pr2["belief"], pr2["buys"]) if pr2["ok"] else ({}, {})
            else:
                bel, buys = {}, {}
        left = led.chips[t]
        orders, scaled = scale_orders(buys, left)
        rec["belief"] = {str(to[lab]) if lab != "NONE" else "NONE": v for lab, v in bel.items()}
        rec["orders"] = {str(to[lab]): fl(v) for lab, v in orders.items()}
        if scaled:
            rec["scaled"] = {str(to[lab]): fl(v) for lab, v in buys.items()}
        listed_bel = {to[lab]: v for lab, v in bel.items() if lab != "NONE"}
        rec["top"] = top_pick(listed_bel, {to[lab]: v for lab, v in orders.items()}, listed)
        rec["_orders"] = [(to[lab], v) for lab, v in orders.items()]
        return rec

    def prompt1(t):
        return r1_prompt(it, n, [(lab, j, cands[c]) for lab, j, c in views[t]], book, S.budget, S.min_support)

    seq1 = list(traders)
    seeded(q, k, "exec", 1).shuffle(seq1)
    r1 = dict(zip(traders, await gather_all(*(trade(t, 1, prompt1(t)) for t in traders))))
    fills1 = execute(book, led, {t: r1[t]["_orders"] for t in traders}, seq1, 1, S.slice)
    p1 = book.prices()
    tops1 = [r1[t]["top"] for t in traders if r1[t]["top"] is not None]
    rounds = {t: [r1[t]] for t in traders}
    fills = {1: fills1}
    p2 = None
    if len(set(tops1)) > 1:
        holds = {t: dict(led.shares[t]) for t in traders}
        snap = book.clone()

        def prompt2(t):
            return r2_prompt(it, n, [(lab, j, cands[c]) for lab, j, c in views[t]], snap, p0, holds[t],
                             r1[t]["content"] or "", led.chips[t], S.budget, S.min_support)

        prompts = {t: prompt2(t) for t in traders}
        r2 = dict(zip(traders, await gather_all(*(trade(t, 2, prompts[t]) for t in traders))))
        seq2 = list(traders)
        seeded(q, k, "exec", 2).shuffle(seq2)
        fills[2] = execute(book, led, {t: r2[t]["_orders"] for t in traders}, seq2, 2, S.slice)
        p2 = book.prices()
        for t in traders:
            rounds[t].append(r2[t])

    def winner(prices: dict) -> int:
        best = max(prices.values())
        top = [j for j in listed if prices[j] == best]
        top = [j for j in top if support[j] == max(support[x] for x in top)]
        return top[0] if len(top) == 1 else top[int(seeded(q, k, "coin").random() * len(top))]

    w = winner(p2 or p1)
    led.settle(right)
    for t in traders:
        for rec in rounds[t]:
            rec.pop("_orders", None)
    pnl = {t: fl(led.chips[t] - Decimal(S.budget)) for t in traders}
    own = {t: [j for j in listed if any(cands[c]["model"] == S.seats[t] for c in cl[j])] for t in traders}
    shown_order = {t: [j for _, j, _ in views[t]] for t in traders}
    reps = {t: {str(j): c for _, j, c in views[t]} for t in traders}

    def fills_out(f):
        return {t: {str(j): [fl(c), fl(x)] for j, (c, x) in f[t].items()} for t in f}

    wc = cl[w][0]
    return {**row, "state": "market", "support": {str(j): v for j, v in support.items()},
            "right": sorted(right), "favorite": listed[0],
            "category": ("off_table" if not right else "favorite" if listed[0] in right and support[listed[0]] > max(
                support[j] for j in listed if j != listed[0]) else "tied" if any(
                support[j] == support[listed[0]] for j in right) else "underdog"),
            "prices": {"open": {str(j): fl(v) for j, v in p0.items()}, "r1": {str(j): fl(v) for j, v in p1.items()},
                       **({"r2": {str(j): fl(v) for j, v in p2.items()}} if p2 else {})},
            "round2": p2 is not None, "traders": {t: {"model": S.seats[t], "shown": shown_order[t], "reps": reps[t],
                                                       "own": own[t], "rounds": rounds[t], "spent": fl(led.spent[t]),
                                                       "shares": {str(j): fl(v) for j, v in led.shares[t].items()},
                                                       "pnl": pnl[t], "tokens": tok[t]} for t in traders},
            "fills": {str(r): fills_out(f) for r, f in fills.items()},
            "seq": {"1": seq1, **({"2": seq2} if p2 else {})},
            "house": fl(led.house), "ledger": led.entries,
            "winner": w, "pred": cands[wc]["ans"]["pred"], "boxed": cands[wc]["ans"]["boxed"], "correct": w in right,
            "trade_tokens": sum(tok.values())}


# ---------------------------------------------------------------- run

def reasoning_lookup(rpath: Path, keys: set) -> dict:
    """{key: reasoning} from the traders' reasoning file (the last entry of a key wins)."""
    out = {}
    if keys and rpath.exists():
        for line in rpath.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["key"] in keys:
                out[r["key"]] = r.get("reasoning")
    return out


async def run_all(client, S, items: list[dict], pool, store, path: Path, base_of) -> Counter:
    """Every question of `items` (run order) not yet in `path`; one retry in the run (60 s later), then the next run."""
    done = {r["id"] for r in read_jsonl(path) if not r.get("error")} if path.exists() else set()
    todo = [it for it in items if it["id"] not in done]
    log_ = MessageLog(path.with_name(path.stem + ".messages.jsonl"), done)
    rpath = path.with_name(path.stem + ".reasoning.jsonl")
    need = {key for key, r in log_.saved.items() if not key.endswith("/force") and r["msg"].get("reasoning") is None
            and "BELIEF" not in (r["msg"].get("content") or "").upper()}
    for key, text in reasoning_lookup(rpath, need).items():
        log_.saved[key]["msg"]["reasoning"] = text
    rlog = rpath.open("a")
    # one cap per model, shared by its seats and its condense calls
    sems = {m.name: PrioritySemaphore(m.concurrency) for m in client.agents.values()}
    prio = {a: sems[m.name] for a, m in client.agents.items()}
    pos = {it["id"]: j for j, it in enumerate(items)}
    f = path.open("a")
    cnt = Counter()
    sem = asyncio.Semaphore(S.questions_in_flight)

    async def task(it):
        async with sem:
            for attempt in range(2):
                try:
                    rec = await one(QCall(client, prio, pos[it["id"]]), S, it, pool, store, log_, rlog, base_of(it))
                    break
                except Exception as e:
                    rec = {"id": it["id"], "error": f"{type(e).__name__}: {e}"[:2000]}
                    if attempt == 0:
                        log("warn", f"market {it['id']}: {rec['error'][:200]}; retrying in {S.retry_s} s")
                        await asyncio.sleep(S.retry_s)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        cnt["err" if rec.get("error") else rec["state"]] += 1

    async def progress():
        t0 = time.time()
        while True:
            await asyncio.sleep(S.progress_s)
            log("progress", f"{S.dataset}: {sum(cnt.values())}/{len(todo)} ({dict(cnt)}), "
                f"{(time.time() - t0) / 60:.0f} min, calls {dict(client.calls)}, replayed {log_.reused}, "
                f"condensed solutions reused {store.reused}")

    rep = asyncio.create_task(progress())
    completed = False
    try:
        await asyncio.gather(*(task(it) for it in todo))
        completed = True
    finally:  # an interrupted run keeps its message log for the resume
        rep.cancel()
        f.close()
        rlog.close()
        log_.close(finished=completed and cnt["err"] == 0)
    return cnt


def settings(cfg: Config, ds: str, ccache: ClusterCache | None) -> SimpleNamespace:
    """What `one` needs of the configuration. seats: {seat name: its model's name}, in seat order."""
    return SimpleNamespace(dataset=ds, k=cfg.k, n=cfg.n, seats={t: m.name for t, m in cfg.seat_model.items()},
                           b=cfg.b, budget=cfg.budget, min_support=cfg.min_support, slice=cfg.slice,
                           force_chips=cfg.force_chips, force_belief=cfg.force_belief,
                           trade_off_table=cfg.trade_off_table, same=scoring.same_fn(ds), ccache=ccache,
                           questions_in_flight=cfg.questions_in_flight, retry_s=60, progress_s=120)


def rows_path(cfg: Config, ds: str, limit: int | None = None) -> Path:
    return cfg.market_dir(ds) / "market.jsonl"


def question_order(cfg: Config, items: list[dict], limit: int | None = None) -> list[str]:
    return run_order([it["id"] for it in items], cfg.k)[:limit]


async def run_dataset(cfg: Config, client, ds: str, limit: int | None) -> Counter:
    items = load_items(ds, cfg.data_dir)
    by_id = {it["id"]: it for it in items}
    order = question_order(cfg, items, limit)
    out = cfg.market_dir(ds)
    out.mkdir(parents=True, exist_ok=True)
    pool = AttemptPool.load(cfg, ds, items)
    store = CondenseStore(out / "condensed.jsonl")
    S = settings(cfg, ds, ClusterCache(out / "clusters.jsonl"))
    base_of = lambda it: {"id": it["id"], "dataset": ds, "replicate": cfg.k, "N": cfg.n, "answer": it["answer"],
                          "b": cfg.b, "budget": cfg.budget, "min_support": cfg.min_support}
    path = rows_path(cfg, ds)
    log("market", f"{ds}: {len(order)} questions, {cfg.n} attempts each, traders {', '.join(cfg.seats)} -> {path}")
    try:
        return await run_all(client, S, [by_id[q] for q in order], pool, store, path, base_of)
    finally:
        store.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="default: configs/market.yaml")
    ap.add_argument("--dataset", nargs="*", default=None, help="default: every dataset in the config")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions of the (seeded) run order")
    args = ap.parse_args()
    cfg = Config(args.config)
    datasets = args.dataset or cfg.datasets
    scoring.SAFE_MV = scoring.HardMV()

    async def run():
        client = Client(cfg)
        try:
            for ds in datasets:
                cnt = await run_dataset(cfg, client, ds, args.limit)
                log("market", f"{ds}: done ({dict(cnt)})")
        finally:
            await client.close()

    asyncio.run(run())
    from .report import report_all
    print(report_all(cfg, datasets, args.limit))


if __name__ == "__main__":
    main()

"""Offline test of revalue/market.py (no GPU): a synthetic 15-attempt pool and scripted condense / trader calls.

Checks: the LMSR Book on a worked example; reply parsing; the pool built from attempts files; the gate (settled,
settled_pruned, off_table with no trader call); a void market refunds every chip; chips + house conserved in every
market; the upset example (round 2, the underdog wins, plurality loses); representatives avoid the trader's own model
and the prompts show them; no model names or CONFIDENCE lines in the prompts; beliefs and orders mapped back from each
trader's labels; no round 2 when the round-1 picks agree; a forced pick for a cut reply (5 chips on the pick); a retry
after an unusable forced pick; orders over the budget scaled down; a restart after an interrupt resends no finished
call and gives the clean run's rows, its message log deleted after a clean run; the cluster cache; one model in all
three seats; the report.

    python tests/test_market.py
"""

import asyncio
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from revalue import market as MK  # noqa: E402
from revalue import report as RP  # noqa: E402
from revalue.client import read_jsonl  # noqa: E402
from revalue.config import DEFAULT_CONFIG, Config  # noqa: E402
from revalue.data import BOXED_LETTER  # noqa: E402
from revalue.pool import AttemptPool, CondenseStore  # noqa: E402

DS = "gpqa_diamond"  # letters: answer equivalence = equal letters
N = 15
ALT = "ABABABABABABABA"  # A 8, B 7
# `orig`: the answer of each attempt, by its position in the question's pool. Trade policy per (seat index, round):
# (belief by letter, buys by letter); "cut" = no reply (out of tokens), "empty" = finished without a reply; `force`:
# the forced pick by letter (None: garbage)
SCEN = {
    "q_settled": dict(gold="A", orig="A" * 15),
    "q_pruned": dict(gold="A", orig="A" * 13 + "BC"),
    "q_off": dict(gold="Z", orig=ALT),
    "q_upset": dict(gold="C", orig="AAAAABBABCACEBD", trade={
        (1, 1): ({"A": 60, "B": 15, "C": 25}, {"A": 4}), (0, 1): ({"A": 15, "B": 5, "C": 80}, {"C": 6}),
        (2, 1): ({"A": 30, "B": 5, "C": 65}, {"C": 3}), (1, 2): ({"A": 30, "B": 5, "C": 65}, {"C": 3}),
        (0, 2): ({"A": 10, "B": 5, "C": 85}, {"C": 2}), (2, 2): ({"A": 25, "B": 5, "C": 70}, {})}),
    "q_agree": dict(gold="A", orig=ALT, trade={
        (1, 1): ({"A": 70, "B": 30}, {"A": 2}), (0, 1): ({"A": 80, "B": 20}, {"A": 3}),
        (2, 1): ({"A": 60, "B": 40}, {"A": 1})}),
    "q_cut": dict(gold="B", orig=ALT, force={2: "B"}, trade={
        (1, 1): ({"A": 70, "B": 30}, {"A": 2}), (0, 1): ({"A": 30, "B": 70}, {"B": 4}), (2, 1): "cut",
        (1, 2): ({"A": 70, "B": 30}, {}), (0, 2): ({"A": 30, "B": 70}, {}), (2, 2): ({"A": 40, "B": 60}, {})}),
    # seat 1 names answers by their letters; seat 0 finishes with no block, its forced pick is garbage, the retry
    # answers
    "q_letters": dict(gold="B", orig=ALT, force={0: None}, retry={0: ({"A": 20, "B": 80}, {"B": 4})}, trade={
        (1, 1): ({"A": 30, "B": 70}, {"B": 3}, "letters"), (0, 1): "empty", (2, 1): ({"A": 40, "B": 60}, {"B": 2})}),
    "q_over": dict(gold="A", orig=ALT, trade={
        (1, 1): ({"A": 90, "B": 10}, {"A": 20, "B": 10}), (0, 1): ({"A": 90, "B": 10}, {"A": 1}),
        (2, 1): ({"A": 90, "B": 10}, {})}),
}


GEMMA = "RedHatAI/gemma-4-31B-it-FP8-block"


def config(tmp: Path, traders: dict | None = None) -> Config:
    d = yaml.safe_load(DEFAULT_CONFIG.read_text())
    d["runtime"]["output_dir"] = str(tmp / "outputs")
    if traders:
        d["traders"] = traders
    path = tmp / f"market_{len(list(tmp.glob('market_*.yaml')))}.yaml"
    path.write_text(yaml.safe_dump(d))
    return Config(path)


def build(cfg: Config):
    """The attempts files of the scenarios, and the pool `generate` + `market` would build from them."""
    fh = {}
    for m in cfg.models:
        cfg.attempts_path(m, DS).parent.mkdir(parents=True, exist_ok=True)
        fh[m] = cfg.attempts_path(m, DS).open("w")
    for q, sc in SCEN.items():
        for (m, s), a in zip(cfg.entries(q), sc["orig"]):
            fh[m].write(json.dumps({"id": q, "sample": s, "answer": sc["gold"], "reasoning": "thinking " * 20,
                                    "response": f"Original response: \\boxed{{{a}}}", "finish_reason": "stop",
                                    "completion_tokens": 100}) + "\n")
    for f in fh.values():
        f.close()
    items = [{"id": q, "question": f"Question {q}?\n\n{BOXED_LETTER}", "answer": sc["gold"], "answer_type": None,
              "mc": True, "grid": False, "meta": {}} for q, sc in SCEN.items()]
    return AttemptPool.load(cfg, DS, items), items


HEAD = re.compile(r"### Answer (\d+) \(final answer: (\w+)\)")


class Fake:
    """Stands in for client.Client."""

    def __init__(self, cfg: Config, interrupt_after: int = 0):
        self.cfg = cfg
        self.agents = {m.name: m for m in cfg.models.values()} | cfg.seat_model
        self.calls, self.tokens = Counter(), Counter()
        self.log, self.forced, self.traded, self.interrupt_after = [], [], 0, interrupt_after

    async def __call__(self, agent, prompt, key, gold, atype, ds):
        await asyncio.sleep(0)
        if key.endswith("/compress"):
            _, q, m, s, _ = key.split("/")
            pos = self.cfg.entries(q).index((m, int(s)))
            a = SCEN[q]["orig"][pos]
            self.calls[agent] += 1
            self.log.append((key, agent, prompt))
            return {"agent": agent, "content": f"Condensed solution of attempt #{pos}.\nCONFIDENCE: 80%\n\\boxed{{{a}}}",
                    "reasoning": "r", "pred": a, "boxed": a, "method": "letter", "correct": a == gold, "conf": 0.8,
                    "finish_reason": "stop", "prompt_tokens": 50, "completion_tokens": 30}
        self.traded += 1
        if self.interrupt_after and self.traded > self.interrupt_after:
            raise KeyboardInterrupt
        self.calls[agent] += 1
        self.log.append((key, agent, prompt))
        q, rnd, seat = key.split("/")[2], int(key.split("/")[4][1:]), self.cfg.seats.index(agent)
        pol = SCEN[q]["retry"][seat] if key.endswith("/retry") else SCEN[q]["trade"][(seat, rnd)]
        if pol in ("cut", "empty"):
            return {"agent": agent, "content": "", "reasoning": "long thinking " + key,
                    "finish_reason": "length" if pol == "cut" else "stop", "prompt_tokens": 900,
                    "completion_tokens": 32768 if pol == "cut" else 2000}
        lab = {a: l for l, a in HEAD.findall(prompt)}
        if len(pol) == 3:  # names the answers by their letters
            lab = {a: a for a in lab}
        bel, buys = pol[:2]
        lines = [f"BELIEF {lab[a]}: {v}" for a, v in bel.items()] + ["BELIEF NONE: 0"]
        lines += [f"BUY {lab[a]} {c}" for a, c in buys.items()]
        return {"agent": agent, "content": "I checked each solution.\n\n" + "\n".join(lines), "reasoning": "t",
                "finish_reason": "stop", "prompt_tokens": 900, "completion_tokens": 500}

    def render(self, agent, prompt, m, think, after, head):
        return f"{prompt}\n<<output>>{m.get('reasoning') or ''}|{m.get('content') or ''}\n{think}\n{head}"

    async def force(self, agent, text, key, choices, head):
        await asyncio.sleep(0)
        self.forced.append((key, agent, choices))
        q = key.split("/")[2]
        lab = {a: l for l, a in HEAD.findall(text)}
        pick = SCEN[q]["force"][self.cfg.seats.index(agent)]
        return {"content": head + (lab[pick] if pick else "’una’una"), "finish_reason": "stop",
                "prompt_tokens": 1000, "completion_tokens": 1, "forced": True}


def run(cfg: Config, fake, pool, items, path: Path, off_table: bool = False):
    S = MK.settings(cfg, DS, None)
    S.questions_in_flight, S.retry_s, S.progress_s, S.trade_off_table = 3, 0, 3600, off_table
    store = CondenseStore(cfg.market_dir(DS) / "condensed.jsonl")
    base_of = lambda it: {"id": it["id"], "dataset": DS, "replicate": 0, "N": cfg.n, "answer": it["answer"]}
    try:
        cnt = asyncio.run(MK.run_all(fake, S, items, pool, store, path, base_of))
    finally:
        store.close()
    return cnt, {r["id"]: r for r in read_jsonl(path)}


def main():
    ok = 0

    def check(cond, what):
        nonlocal ok
        if not cond:
            raise AssertionError(what)
        ok += 1

    # 1. the Book: three answers behind 7 / 4 / 2 attempts, b = 10, fixed execution order
    b, led = MK.Book(MK.opening({0: 7, 1: 4, 2: 2}), 10), MK.Ledger(["g", "m", "q"], 10)
    pr = lambda: [round(float(v), 3) for v in b.prices().values()]
    check(pr() == [0.5, 0.312, 0.188], "opening prices")
    check(round(float(b.shares_for(2, Decimal(1))), 2) == 4.45 and round(float(b.shares_for(0, Decimal(1))), 2) == 1.91,
          "quotes")
    MK.execute(b, led, {"g": [(0, Decimal(4))], "m": [(2, Decimal(6))], "q": [(2, Decimal(3))]}, ["g", "m", "q"], 1)
    check(pr() == [0.335, 0.085, 0.58], f"round-1 prices {pr()}")
    MK.execute(b, led, {"g": [(2, Decimal(3))], "m": [(2, Decimal(2))]}, ["g", "m", "q"], 2)
    check(pr() == [0.203, 0.052, 0.745], f"close {pr()}")
    led.settle({2})
    pnl = {t: round(float(led.chips[t] - 10), 2) for t in led.chips}
    check(pnl == {"g": -2.52, "m": 10.63, "q": 5.69} and round(float(led.house), 2) == -13.80, f"P&L {pnl}")

    # 2. parsing
    p = MK.parse_reply("x\n**BELIEF 1:** 20%\nBELIEF 2: 70\nBELIEF NONE: 10\n- BUY 2: 4\nBUY 1 1\n\nGood luck.", ["1", "2"])
    check(p["belief"] == {"1": 20.0, "2": 70.0, "NONE": 10.0} and p["buys"] == {"2": Decimal(4), "1": Decimal(1)},
          f"parse {p}")
    p = MK.parse_reply("Draft BELIEF 1: 90\n\n```\nBELIEF 1: 30\nBELIEF 2: 60\nBUY 23\nBUY 2 3.5\n```", ["1", "2"])
    check(p["belief"] == {"1": 30.0, "2": 60.0} and p["buys"] == {"2": Decimal("3.5")}, f"parse fenced {p}")
    check(not MK.parse_reply("no lines", ["1", "2"])["ok"], "no block")
    p = MK.parse_reply("BELIEF A: 10\nBELIEF I: 85\nBELIEF NONE: 5\nBUY I 10", ["1", "2"], {"A": "2", "I": "1"})
    check(p["belief"] == {"2": 10.0, "1": 85.0, "NONE": 5.0} and p["buys"] == {"1": Decimal(10)}, f"letters {p}")
    it = {"mc": True, "grid": False}
    al = MK.aliases(it, [("1", {"ans": {"pred": "C"}}), ("2", {"ans": {"pred": "E"}})])
    check(al == {"C": "1", "E": "2"}, f"aliases {al}")
    al = MK.aliases({"mc": False, "grid": False}, [("1", {"ans": {"boxed": "2"}}), ("2", {"ans": {"boxed": "5003"}})])
    check(al == {"5003": "2"}, f"aliases skip labels {al}")

    tmp = Path(tempfile.mkdtemp(prefix="test_market_"))
    try:
        cfg = config(tmp)
        T = cfg.seats
        models = {t: cfg.seat_model[t].name for t in T}
        check(cfg.n == N and len(set(T)) == 3 and all(len(cfg.entries(q)) == N for q in SCEN), "pool layout")
        pool, items = build(cfg)
        check(not any(pool.d["missing"].values()), f"pool complete {pool.d['missing']}")
        e = pool.entries("q_upset")
        check([r["pred"] for _, _, r in e] == list(SCEN["q_upset"]["orig"]) and all(
            r["correct"] == (r["pred"] == "C") for _, _, r in e), "pool scored from the attempts files")
        path = cfg.market_dir(DS) / "market.jsonl"
        fake = Fake(cfg)
        cnt, rows = run(cfg, fake, pool, items, path)
        check(cnt["err"] == 0, f"errors {cnt}")
        st = {q: r["state"] for q, r in rows.items()}
        check(st["q_settled"] == "settled" and st["q_pruned"] == "settled_pruned" and st["q_off"] == "off_table",
              f"gate {st}")
        traded = {k.split("/")[2] for k, _, _ in fake.log if k.startswith("market/")}
        check(not traded & {"q_settled", "q_pruned", "q_off"}, f"trader calls on gated questions: {traded}")
        check(rows["q_off"]["correct"] is False and rows["q_pruned"]["correct"] is True, "gated answers")
        check(sum(k.endswith("/compress") for k, _, _ in fake.log) == N * len(SCEN), "every attempt condensed once")
        for q, r in rows.items():
            if r["state"] == "market":
                check(abs(sum(t["pnl"] for t in r["traders"].values()) + r["house"]) < 1e-5, f"conservation {q}")
        # the upset
        u = rows["q_upset"]
        cl = {c["boxed"]: j for j, c in enumerate(u["clusters"])}
        check(u["round2"] and u["correct"] and not u["plurality_correct"] and u["any_correct"]
              and u["category"] == "underdog", "upset outcome")
        check(u["winner"] == cl["C"] and u["listed"] == [cl["A"], cl["B"], cl["C"]], "upset winner / listed")
        check(u["traders"][T[0]]["rounds"][0]["orders"] == {str(cl["C"]): 6.0}, "orders mapped back from labels")
        check(u["traders"][T[1]]["rounds"][0]["top"] == cl["A"] and u["traders"][T[0]]["rounds"][1]["top"] == cl["C"],
              "tops")
        check(u["traders"][T[0]]["pnl"] > 0 > u["traders"][T[1]]["pnl"], "upset P&L")
        check(u["attempt_tokens"] == 100 * N and u["condense_tokens"] == 30 * N and u["trade_tokens"] == 6 * 500,
              "token counts")
        # representatives and prompts
        cands = u["candidates"]
        for t in T:
            reps = u["traders"][t]["reps"]
            for j, c in reps.items():
                others = [x for x in u["clusters"][int(j)]["members"] if cands[x]["model"] != models[t]]
                check(cands[c]["model"] != models[t] if others else True, f"rep of {t} for cluster {j}")
            prompt = next(pp for k, a, pp in fake.log if k == f"market/{N}/q_upset/0/r1/{t}")
            shown = [int(re.search(r"attempt #(\d+)", blk).group(1)) for blk in prompt.split("### Answer ")[1:]]
            check(shown == [cands[reps[str(j)]]["i"] for j in u["traders"][t]["shown"]], f"prompt shows reps ({t})")
            check(not any(m.split("-")[0] in prompt for m in models.values()) and "CONFIDENCE" not in prompt,
                  f"anonymous prompt ({t})")
            check("lists every final answer that at least two of the attempts reached" in prompt
                  and f"{N} independent attempts" in prompt, "round-1 prompt")
        r2p = next(pp for k, a, pp in fake.log if k == f"market/{N}/q_upset/0/r2/{T[0]}")
        check("Opening price 0.19, price now" in r2p and "Your round-1 reply" in r2p and "chips left" in r2p,
              "round-2 prompt")
        check("BUY" in r2p and "who bought what" in r2p, "round-2 rules")
        # agree: no round 2
        a = rows["q_agree"]
        check(not a["round2"] and a["correct"], "agree")
        check(not any(k.startswith(f"market/{N}/q_agree/0/r2") for k, _, _ in fake.log), "no round-2 calls")
        # forced pick
        c = rows["q_cut"]
        clc = {x["boxed"]: j for j, x in enumerate(c["clusters"])}
        rq = c["traders"][T[2]]["rounds"][0]
        check("forced" in rq and rq["orders"] == {str(clc["B"]): 5.0} and rq["top"] == clc["B"], f"forced pick {rq}")
        check(rq["belief"][str(clc["B"])] == 60.0 and sum("q_cut" in k for k, _, _ in fake.forced) == 1,
              "forced belief, one forced call")
        # letters and the retry
        lt = rows["q_letters"]
        cll = {x["boxed"]: j for j, x in enumerate(lt["clusters"])}
        g1, m1 = lt["traders"][T[1]]["rounds"][0], lt["traders"][T[0]]["rounds"][0]
        check(g1["ok"] and g1["orders"] == {str(cll["B"]): 3.0} and g1["top"] == cll["B"], f"letters mapped {g1}")
        check(m1["forced"]["pick"] is None and m1["retry"]["ok"] and m1["orders"] == {str(cll["B"]): 4.0},
              f"retry after a garbage pick {m1}")
        # over budget
        o = rows["q_over"]["traders"][T[1]]["rounds"][0]
        check("scaled" in o and abs(sum(o["orders"].values()) - 10) < 1e-5, f"scaled {o}")
        check(not path.with_name(path.stem + ".messages.jsonl").exists(), "message log deleted after a clean run")
        check(path.with_name(path.stem + ".reasoning.jsonl").exists(), "traders' reasoning kept")

        # 3. void market when trading off-table questions
        p2 = tmp / "market_void.jsonl"
        SCEN["q_off"]["trade"] = {(t, 1): ({"A": 50, "B": 50}, {"A": 2, "B": 1}) for t in range(3)}
        _, rv = run(cfg, Fake(cfg), pool, [it for it in items if it["id"] == "q_off"], p2, off_table=True)
        v = rv["q_off"]
        check(v["state"] == "market" and v["category"] == "off_table" and not v["correct"], "void market")
        check(all(t["pnl"] == 0 for t in v["traders"].values()) and v["house"] == 0, "refunds")
        check(any(e["kind"] == "refund" for e in v["ledger"]), "refund entries")

        # 4. restart after an interrupt: no finished call resent, same rows
        p3 = tmp / "market_restart.jsonl"
        f1 = Fake(cfg, interrupt_after=5)
        try:
            run(cfg, f1, pool, items, p3)
        except KeyboardInterrupt:
            pass
        check(p3.with_name(p3.stem + ".messages.jsonl").exists(), "message log kept on interrupt")
        first = {k for k, _, _ in f1.log if k.startswith("market/")}
        f2 = Fake(cfg)
        _, rows3 = run(cfg, f2, pool, items, p3)
        again = {k for k, _, _ in f2.log if k.startswith("market/")}
        check(first and not first & again, f"resent after restart: {first & again}")
        check(not any(k.endswith("/compress") for k, _, _ in f2.log), "condensed solutions reused")
        strip = lambda r: json.dumps(r, sort_keys=True)
        check(all(strip(rows3[q]) == strip(rows[q]) for q in rows), "restart rows = clean rows")

        # 5. the cluster cache: computed once, reused while the candidates are unchanged
        cc = MK.ClusterCache(tmp / "clusters.jsonl")
        cands = [{"i": i, "source": "condensed", "ans": {"boxed": x, "pred": x, "method": "letter"}}
                 for i, x in enumerate("ABA")]
        calls = []
        same = lambda x, y: calls.append(1) or x["boxed"] == y["boxed"]
        c1 = cc.clusters("q", cands, same)
        n1 = len(calls)
        c2 = MK.ClusterCache(tmp / "clusters.jsonl").clusters("q", cands, same)
        check(c1 == c2 == [[0, 2], [1]] and len(calls) == n1, "cluster cache reused from file")
        cands[1]["ans"]["boxed"] = "A"
        check(MK.ClusterCache(tmp / "clusters.jsonl").clusters("q", cands, same) == [[0, 1, 2]], "cache invalidated")

        # 6. the report
        md = RP.report(cfg, DS, [rows[it["id"]] for it in items])
        check("## Accuracy" in md and "| underdog | 3 | 3 | 0 |" in md and "## Tokens" in md and "Brier" in md, "report")
        summary = RP.report_all(cfg, [DS])
        check(f"| {DS} | {len(SCEN)} |" in summary and (cfg.market_dir(DS) / "report.md").exists(), "summary")

        # 7. one model in all three seats: 15 attempts of it, three seats with their own names (and seeds)
        one = config(tmp, {s: GEMMA for s in ("trader_1", "trader_2", "trader_3")})
        name = one.all_models[GEMMA].name
        check(one.seats == [f"{name}#{i}" for i in (1, 2, 3)] and list(one.models) == [name]
              and one.quota == {name: N} and one.run_name == f"{name}x3" and one.samples_needed(name) == N,
              f"single-model layout {one.seats} {one.quota} {one.run_name}")
        check(one.entries("q_upset") == [(name, i) for i in range(N)], "single-model pool")
        pool1, items1 = build(one)
        f4 = Fake(one)
        cnt1, rows1 = run(one, f4, pool1, items1, one.market_dir(DS) / "market.jsonl")
        u1 = rows1["q_upset"]
        check(cnt1["err"] == 0 and u1["state"] == "market" and u1["correct"] and u1["round2"], "single-model market")
        check(list(u1["traders"]) == one.seats and all(t["model"] == name for t in u1["traders"].values()),
              "single-model seats")
        check({a for k, a, _ in f4.log if k.endswith("/compress")} == {name}
              and {a for k, a, _ in f4.log if k.startswith("market/")} == set(one.seats), "single-model agents")
        check(abs(sum(t["pnl"] for t in u1["traders"].values()) + u1["house"]) < 1e-5, "single-model conservation")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"test_market: {ok} checks passed")


if __name__ == "__main__":
    main()

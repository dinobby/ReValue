"""Tables of a market run: per dataset (<market dir>/report.md) and a summary over the datasets.

    python -m revalue.report --config configs/market.yaml [--dataset hle]

Reference rows on the same pool: plurality (the largest answer cluster of the attempts after condensing; ties to the
earlier cluster) and any-correct (some attempt is right: the ceiling of any method that selects among the attempts).
"""

import argparse
import math
from collections import Counter

from .client import read_jsonl
from .config import Config
from .data import ROOT, load_items, run_order

CATS = ["favorite", "tied", "underdog"]


def pct(a, n) -> str:
    return f"{100 * a / n:.1f}" if n else "-"


def sign_p(x: int, y: int) -> float:
    """Two-sided sign test."""
    return min(1.0, 2 * sum(math.comb(x + y, i) for i in range(min(x, y) + 1)) / 2 ** (x + y)) if x + y else 1.0


def rows_of(cfg: Config, ds: str, limit: int | None = None) -> list[dict]:
    """The finished rows of a dataset in run order (the first `limit` questions of it)."""
    path = cfg.market_dir(ds) / "market.jsonl"
    rows = {r["id"]: r for r in read_jsonl(path) if not r.get("error")}
    if limit is None:
        return list(rows.values())
    order = run_order([it["id"] for it in load_items(ds, cfg.data_dir)], cfg.k)[:limit]
    return [rows[q] for q in order if q in rows]


def report(cfg: Config, ds: str, R: list[dict]) -> str:
    path = cfg.market_dir(ds) / "market.jsonl"
    L = [f"# Prediction market: {ds}", "",
         f"Rows: `{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}`, {len(R)} questions, "
         f"{cfg.n} attempts each. Traders: {', '.join(cfg.seats)}.", ""]
    if not R:
        return "\n".join(L + ["No finished questions.", ""])
    mk = [r for r in R if r["state"] == "market"]
    states = Counter(r["state"] for r in R)
    L += ["## Questions", "",
          "settled = the attempts agree; settled_pruned = one answer has enough support to be listed; off_table = no "
          "listed answer is right (scored wrong" + ("" if cfg.trade_off_table else ", no trader call")
          + "); no_answer = no attempt has an answer; market = traded.", "",
          "| state | questions | right |", "|---|---:|---:|"]
    for s, c in states.most_common():
        L.append(f"| {s} | {c} | {sum(bool(r['correct']) for r in R if r['state'] == s)} |")
    L.append("")

    def acc_line(name, f):
        a = [bool(f(r)) for r in R]
        mine = [bool(r["correct"]) for r in R]
        x = sum(m and not o for m, o in zip(mine, a))
        y = sum(o and not m for m, o in zip(mine, a))
        return f"| {name} | {len(R)} | {pct(sum(a), len(R))} | {x} / {y} (p {sign_p(x, y):.3f}) |"

    L += ["## Accuracy", "", "| method | questions | accuracy | market more / fewer right (sign p) |",
          "|---|---:|---:|---:|",
          acc_line("market", lambda r: r["correct"]),
          acc_line("plurality of the attempts", lambda r: r["plurality_correct"]),
          acc_line("any attempt right (ceiling)", lambda r: r["any_correct"]), ""]

    L += ["## Markets by where the right answer sits", "",
          "favorite = the right answer is the strictly largest listed cluster; tied = it ties for the largest; underdog "
          "= a smaller listed cluster.", "",
          "| category | markets | market right | plurality right |", "|---|---:|---:|---:|"]
    for c in CATS + ["off_table", "all"]:
        rs = [r for r in mk if c == "all" or r["category"] == c]
        if rs or c != "off_table":
            L.append(f"| {c} | {len(rs)} | {sum(r['correct'] for r in rs)} | "
                     f"{sum(bool(r['plurality_correct']) for r in rs)} |")
    L.append("")

    trade = [r["trade_tokens"] for r in mk]
    L += ["## Tokens (completion, thinking included)", "",
          f"- Attempts per question: {sum(r.get('attempt_tokens', 0) for r in R) / len(R) / 1e3:.1f}k.",
          f"- Condensing per question: {sum(r['condense_tokens'] for r in R) / len(R) / 1e3:.1f}k.",
          f"- Trader calls per market (incl. forced picks): {sum(trade) / max(1, len(trade)) / 1e3:.1f}k; per "
          f"question over all {len(R)}: {sum(trade) / len(R) / 1e3:.1f}k.",
          f"- Second round in {sum(r['round2'] for r in mk)} of {len(mk)} markets.", ""]

    if mk:
        L += ["## Calls and orders", "",
              "| trader | calls | forced picks | not parsed after forcing | orders scaled down | "
              "mean chips round 1 | mean chips round 2 | mean P&L |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for t in mk[0]["traders"]:
            recs = [rec for r in mk for rec in r["traders"][t]["rounds"]]
            c1 = [sum(rec["orders"].values()) for rec in recs if rec["round"] == 1]
            c2 = [sum(rec["orders"].values()) for rec in recs if rec["round"] == 2]
            L.append(f"| {t} | {len(recs)} | {sum('forced' in rec for rec in recs)} | "
                     f"{sum(rec['top'] is None for rec in recs)} | {sum('scaled' in rec for rec in recs)} | "
                     f"{sum(c1) / max(1, len(c1)):.2f} | {sum(c2) / max(1, len(c2)):.2f} | "
                     f"{sum(r['traders'][t]['pnl'] for r in mk) / len(mk):+.2f} |")
        win_p = [(r["prices"]["r2" if r["round2"] else "r1"][str(r["winner"])], r["correct"]) for r in mk]
        brier = sum((p - c) ** 2 for p, c in win_p) / len(win_p)
        L += ["", f"House mean P&L per market: {sum(r['house'] for r in mk) / len(mk):+.2f} chips.", "",
              f"Closing price of the chosen answer: mean {sum(p for p, _ in win_p) / len(win_p):.3f}, accuracy "
              f"{pct(sum(c for _, c in win_p), len(win_p))}%, Brier {brier:.3f} (markets only).", ""]
    return "\n".join(L)


def report_all(cfg: Config, datasets: list[str], limit: int | None = None) -> str:
    """Writes every dataset's report.md; returns the summary table."""
    L = [f"# Prediction market: {cfg.run_name}", "",
         "| dataset | questions | market | plurality | any attempt right | markets | second round | "
         "trade tokens / question |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in datasets:
        R = rows_of(cfg, ds, limit)
        out = cfg.market_dir(ds) / "report.md"
        if R or out.parent.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(report(cfg, ds, R) + "\n")
        if not R:
            L.append(f"| {ds} | 0 | - | - | - | - | - | - |")
            continue
        mk = [r for r in R if r["state"] == "market"]
        L.append(f"| {ds} | {len(R)} | {pct(sum(bool(r['correct']) for r in R), len(R))} | "
                 f"{pct(sum(bool(r['plurality_correct']) for r in R), len(R))} | "
                 f"{pct(sum(bool(r['any_correct']) for r in R), len(R))} | {len(mk)} | "
                 f"{sum(r['round2'] for r in mk)} | {sum(r['trade_tokens'] for r in R) / len(R) / 1e3:.1f}k |")
    L += ["", f"Per-dataset reports: `{cfg.output_dir / 'market' / cfg.run_name}/<dataset>/report.md`", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="default: configs/market.yaml")
    ap.add_argument("--dataset", nargs="*", default=None, help="default: every dataset in the config")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions of the (seeded) run order")
    args = ap.parse_args()
    cfg = Config(args.config)
    print(report_all(cfg, args.dataset or cfg.datasets, args.limit))


if __name__ == "__main__":
    main()

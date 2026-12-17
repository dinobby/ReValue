"""Scoring: the last \\boxed{...} of a response against the ground truth.

  math / short answers   Math-Verify parse + verify (plain-text golds: normalized exact string match)
  multiple choice        Math-Verify letter extraction (A-J) on the boxed content
  ARC-AGI-1 / ARC-AGI-2  exact match of the boxed grid
A response without \\boxed{} is wrong. `same_answer` is the same notion of equality between two answers; the market
uses it to group the attempts' answers into clusters.
"""

import json
import re
import time

from math_verify import ExprExtractionConfig, LatexExtractionConfig, StringExtractionConfig, parse, verify

MC_LETTERS = "ABCDEFGHIJ"
MC_DATASETS = {"gpqa_diamond", "mmlu_pro", "supergpqa"}
EXACT_MATCH = {"arc_agi1", "arc_agi2"}  # ARC grids: exact match; everything else: Math-Verify

MATH_CFG = [LatexExtractionConfig(), ExprExtractionConfig()]
LETTER_CFG = [StringExtractionConfig(strings=tuple(MC_LETTERS), lowercase=False)]


def log(tag: str, msg: str):
    print(f"{time.strftime('%H:%M:%S')} [{tag}] {msg}", flush=True)


def boxed_span(text: str) -> tuple[int, int] | None:
    """(start, end) character span of the content of the last \\boxed{...} / \\fbox{...} in text."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == "{"
        depth -= text[j] == "}"
        if depth == 0:
            return i + 1, j
    return None


def last_boxed(text: str) -> str | None:
    span = boxed_span(text)
    return text[span[0] : span[1]].strip() if span else None


def _strip_latex_text(s: str) -> str:
    s = re.sub(r"\\(?:text|textbf|textit|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}", r"\1", s)
    return s.replace("$", "").strip()


def _norm_text(s: str) -> str:
    s = _strip_latex_text(s).lower()
    s = re.sub(r"\\[,;:! ]|~", " ", s)
    return re.sub(r"\s+", " ", s).strip().rstrip(".").strip()


def _is_mathy(gold: str) -> bool:
    """Math-like gold (numbers, LaTeX, operators, a single symbol) -> Math-Verify; plain words -> string match.

    Math-Verify parses words as products of symbols ('yeyo' == 'yeoy'), so it must not judge text answers.
    """
    return bool(re.search(r"[0-9\\^_=+*/<>{}]", gold)) or bool(re.fullmatch(r"\s*-?[A-Za-z]\s*", gold))


def _grid_rows(block: str) -> list[str] | None:
    rows = [re.sub(r"[,\[\]]", " ", l).split() for l in block.strip().splitlines() if l.strip()]
    if not rows or not all(r and all(c.isdigit() and len(c) == 1 for c in r) for r in rows):
        return None
    return [" ".join(r) for r in rows]


def boxed_run(text: str) -> list[str]:
    """Contents of the trailing run of \\boxed{}s that only whitespace / math delimiters separate (last box last)."""
    out = []
    while (span := boxed_span(text)) is not None:
        if out and not re.fullmatch(r"[\s$\\\[\]().,;]*", text[span[1] + 1:]):
            break
        out.insert(0, text[span[0]:span[1]].strip())
        text = text[:max(text.rfind("\\boxed", 0, span[0]), text.rfind("\\fbox", 0, span[0]))]
    return out


def boxed_grid(box: str) -> str | None:
    box = re.sub(r"(?<!\\)%[^\n]*", "", box)  # LaTeX comments, e.g. \boxed{% <newline> 8 8 \\ 6 6% <newline>}
    s = re.sub(r"\\begin\{array\}\{[^{}]*\}|\\end\{array\}|"
               r"\\(?:begin|end)\{(?:[a-z]*matrix|aligned|gathered|split|align)\*?\}", "", box)
    s = s.replace("\\\\", "\n").replace("&", " ").replace("$", "")
    s = re.sub(r"\\newline(?![a-zA-Z])|\\n(?![a-zA-Z])", "\n", s)  # rows broken by \newline or a literal \n
    s = re.sub(r"\\(?:[ ,;:!]|q?quad(?![a-zA-Z])|left|right)|~", " ", s)  # 3\ 2, 3\,2, 3\quad 2, \left[ ... \right]
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    lines = [line for line in s.splitlines() if line.strip()]
    while lines and re.search(r"[A-Za-z]", lines[0]):  # label lines around the grid: "CONFIDENCE: 70", "Output:"
        lines.pop(0)
    while lines and re.search(r"[A-Za-z]", lines[-1]):
        lines.pop()
    s = "\n".join(lines)
    if s.strip().startswith("[["):  # [[1,2],[3,4]] on one line
        try:
            s = "\n".join(" ".join(str(c) for c in row) for row in json.loads(s.strip()))
        except (ValueError, TypeError):
            pass
    rows = _grid_rows(s)
    return "\n".join(rows) if rows else None


_BIG_SUM = re.compile(r"\\(?:sum|prod)_\{?\s*([a-zA-Z])\s*=\s*(-?\d+)\s*\}?\^\{?\s*(-?\d+)\s*\}?")


def _unevaluable(box: str | None) -> bool:
    """A sum or product over >= 1000 explicit terms that raise the index to a power containing the index (e.g.
    \\sum_{m=2025}^{4050} m^{m-2025}). Math-Verify / sympy would expand thousands of huge powers in C, past its
    signal-based timeout. Such a box is compared as text only."""
    for v, lo, hi in _BIG_SUM.findall(box or ""):
        if int(hi) - int(lo) >= 1000 and re.search(rf"(?<![a-zA-Z]){v}\s*\^\s*\{{?[^}}]*(?<![a-zA-Z]){v}", box):
            return True
    return False


def score_response(name: str, answer: str, response: str | None, answer_type: str | None = None) -> dict:
    """{'boxed', 'pred', 'correct', 'method'} for one response. Must run in the main thread (Math-Verify
    uses signal-based timeouts)."""
    box = last_boxed(response or "")
    if box is None:
        return {"boxed": None, "pred": None, "correct": False, "method": "no_boxed"}
    if name in EXACT_MATCH:
        run = boxed_run(response)  # one box per row: \boxed{3 2}\n\boxed{7 8}
        if len(run) > 1 and all((g := boxed_grid(b)) and "\n" not in g for b in run):
            box = "\n".join(run)
        pred = boxed_grid(box)
        return {"boxed": box, "pred": pred, "correct": pred == answer, "method": "exact_grid"}
    if name in MC_DATASETS or answer_type == "multipleChoice":
        cand = _strip_latex_text(box).strip(" ().:")
        p, g = parse(cand, LETTER_CFG), parse(answer.strip(), LETTER_CFG)
        pred = p[0] if p else cand
        return {"boxed": box, "pred": pred, "correct": bool(p and g and verify(g, p)), "method": "math_verify_letter"}
    if _norm_text(box) == _norm_text(answer):
        return {"boxed": box, "pred": box, "correct": True, "method": "exact_text"}
    if _is_mathy(answer) and not _unevaluable(box):
        g = parse(f"${answer.strip().strip('$')}$", MATH_CFG)
        p = parse(f"\\boxed{{{box}}}", MATH_CFG)
        return {"boxed": box, "pred": str(p[0]) if p else box, "correct": bool(g and p and verify(g, p)),
                "method": "math_verify"}
    return {"boxed": box, "pred": box, "correct": False, "method": "exact_text"}


def same_answer(name: str, a: dict, b: dict) -> bool:
    """Whether two scored rows give the same answer, with the scorer's own notion of equality."""
    if name in EXACT_MATCH or name in MC_DATASETS or a.get("method") == "math_verify_letter":
        return a["pred"] is not None and a["pred"] == b["pred"]
    if _norm_text(a["boxed"]) == _norm_text(b["boxed"]):
        return True
    if _unevaluable(a["boxed"]) or _unevaluable(b["boxed"]):
        return False
    pa, pb = parse(f"\\boxed{{{a['boxed']}}}", MATH_CFG), parse(f"\\boxed{{{b['boxed']}}}", MATH_CFG)
    return bool(pa and pb and verify(pa, pb))


# ---------------------------------------------------------------- Math-Verify with a hard timeout

MV_HARD_TIMEOUT = 60  # s; Math-Verify's own signal timeouts are 5-10 s, so only a stall in C code reaches this


def _mv_worker(conn):
    """HardMV's helper process: runs <fn>(*args) for each request on its main thread (Math-Verify's signals)."""
    while True:
        try:
            fn, args = conn.recv()
        except EOFError:
            return
        conn.send(globals()[fn](*args))


class HardMV:
    """score_response / same_answer in a helper process with a hard timeout. Math-Verify's signal timeouts cannot stop
    sympy inside C code, and the market runs in one event loop that such a stall would block. A call past the timeout
    kills the helper (the next call starts a new one) and raises TimeoutError; the callers then compare the box as
    text. Results are otherwise those of the same functions."""

    def __init__(self, timeout: float = MV_HARD_TIMEOUT):
        import multiprocessing as mp
        self.ctx, self.timeout, self.proc, self.conn, self.timeouts = mp.get_context("spawn"), timeout, None, None, 0

    def call(self, fn: str, *args):
        if self.proc is None or not self.proc.is_alive():
            self.conn, child = self.ctx.Pipe()
            self.proc = self.ctx.Process(target=_mv_worker, args=(child,), daemon=True)
            self.proc.start()
            child.close()
        self.conn.send((fn, args))
        if self.conn.poll(self.timeout):
            return self.conn.recv()
        self.proc.kill()
        self.proc.join()
        self.proc = None
        self.timeouts += 1
        raise TimeoutError(f"{fn} took over {self.timeout:.0f}s")


SAFE_MV: HardMV | None = None  # set by the market's main(); None scores in this process


def score_checked(dataset: str, gold: str, content: str, answer_type: str | None) -> dict:
    """score_response, through SAFE_MV when it is set (free-form datasets; letters and grids need no guard)."""
    if SAFE_MV is None or dataset in EXACT_MATCH or dataset in MC_DATASETS:
        return score_response(dataset, gold, content, answer_type)
    try:
        return SAFE_MV.call("score_response", dataset, gold, content, answer_type)
    except TimeoutError:
        box = last_boxed(content or "")
        log("warn", f"Math-Verify stalled over {SAFE_MV.timeout:.0f}s scoring the box {(box or '')[:300]!r} "
            f"(gold {gold[:100]!r}); compared as text")
        return {"boxed": box, "pred": box, "correct": box is not None and _norm_text(box) == _norm_text(gold),
                "method": "exact_text_mv_timeout"}


def same_fn(dataset: str):
    """Whether two answered rows give the same answer: the scorer's own equivalence (letters for multiple choice,
    exact grids for ARC, Math-Verify / normalized text otherwise). With SAFE_MV set, the Math-Verify step runs in its
    helper; a stall there counts as different answers."""
    if SAFE_MV is None or dataset in EXACT_MATCH or dataset in MC_DATASETS:
        return lambda a, b: same_answer(dataset, a, b)

    def same(a, b):
        if (a.get("method") == "math_verify_letter" or _norm_text(a["boxed"]) == _norm_text(b["boxed"])
                or _unevaluable(a["boxed"]) or _unevaluable(b["boxed"])):
            return same_answer(dataset, a, b)  # no Math-Verify parse on these paths
        light = [{f: x.get(f) for f in ("pred", "boxed", "method")} for x in (a, b)]
        try:
            return SAFE_MV.call("same_answer", dataset, *light)
        except TimeoutError:
            log("warn", f"Math-Verify stalled over {SAFE_MV.timeout:.0f}s comparing {a['boxed'][:200]!r} with "
                f"{b['boxed'][:200]!r}; taken as different")
            return False
    return same

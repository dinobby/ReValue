"""configs/market.yaml -> Config: the seats, their models, the pool layout and every protocol setting."""

import random
from collections import Counter
from decimal import Decimal
from pathlib import Path

import yaml

from .data import LOADERS, ROOT

DEFAULT_CONFIG = ROOT / "configs" / "market.yaml"
SEATS = ("trader_1", "trader_2", "trader_3")


class Model:
    """One entry of `models:` (keyed by the Hugging Face id), on top of the fields of its family."""

    def __init__(self, key: str, d: dict):
        self.key = self.repo = key
        self.name = d.get("name") or self.repo.split("/")[-1]
        self.path = d.get("path") or self.repo
        self.urls = list(d.get("urls") or [])
        self.served = d.get("served_name") or self.name
        self.concurrency = int(d.get("concurrency", 128))
        self.reasoning_parser = d.get("reasoning_parser")
        self.think_open, self.think_close = d.get("think_open"), d.get("think_close")
        self.tp = int(d.get("tensor_parallel", 1))
        self.multimodal = bool(d.get("multimodal", False))
        self.trust_remote_code = bool(d.get("trust_remote_code", False))
        self.min_vllm = d.get("min_vllm")
        # Thinking is always on, at the highest setting. Chat templates read different flags (enable_thinking,
        # thinking, reasoning_effort, reasoning_strength) and ignore the ones they do not use.
        effort = d.get("reasoning_effort")
        self.tmpl = {"chat_template_kwargs": {"enable_thinking": True, "thinking": True,
                                              **({"reasoning_effort": effort, "reasoning_strength": effort}
                                                 if effort else {})}}
        self.top = {"reasoning_effort": effort} if effort == "high" else {}  # the API field only takes low|medium|high


class Config:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or DEFAULT_CONFIG)
        d = self.raw = yaml.safe_load(self.path.read_text())
        tr = d["traders"]
        if sorted(tr) != sorted(SEATS):
            raise SystemExit(f"{self.path}: `traders` must name exactly {', '.join(SEATS)}")
        for s in SEATS:
            if tr[s] not in d["models"]:
                raise SystemExit(f"{self.path}: {s} is '{tr[s]}', which has no entry under `models` "
                                 f"(have {', '.join(d['models'])})")
        families = d.get("families") or {}
        self.all_models = {}
        for k, v in d["models"].items():
            v = v or {}
            if (fam := v.get("family")) is not None and fam not in families:
                raise SystemExit(f"{self.path}: model '{k}' has family '{fam}', which is not under `families` "
                                 f"(have {', '.join(families)})")
            self.all_models[k] = Model(k, {**families.get(fam, {}), **v})
        seat_models = [self.all_models[tr[s]] for s in SEATS]
        count = Counter(m.name for m in seat_models)
        if len({m.key for m in seat_models}) != len(count):
            raise SystemExit(f"{self.path}: two models in the seats share one name")
        # A seat's name enters its request seeds and seeded shuffles. A model in one seat trades under its own name;
        # a model in several seats trades as <name>#1, <name>#2, ...
        seen = Counter()
        self.seats, self.seat_model = [], {}
        for m in seat_models:
            seen[m.name] += 1
            seat = m.name if count[m.name] == 1 else f"{m.name}#{seen[m.name]}"
            self.seats.append(seat)
            self.seat_model[seat] = m
        self.models = {m.name: m for m in seat_models}  # the models in use, in seat order
        self.per_trader = int(d["pool"]["attempts_per_trader"])
        self.k = int(d["pool"].get("replicate", 0))
        self.quota = {name: count[name] * self.per_trader for name in self.models}  # attempts per question
        self.n = len(SEATS) * self.per_trader

        mk = d["market"]
        self.b, self.budget = mk["liquidity_b"], mk["budget"]
        self.min_support = int(mk["min_support"])
        self.slice = Decimal(str(mk["slice"]))
        self.force_chips = Decimal(str(mk["forced_pick"]["chips"]))
        self.force_belief = float(mk["forced_pick"]["belief"])
        self.trade_off_table = bool(mk.get("trade_off_table", False))

        self.sampling = d["sampling"]
        self.max_output_tokens = int(d["budget"]["max_output_tokens"])
        self.max_context = int(d["budget"]["max_context"])
        self.seed = int(d.get("seed", 0))
        self.datasets = list(d["datasets"])
        for ds in self.datasets:
            if ds not in LOADERS:
                raise SystemExit(f"{self.path}: unknown dataset '{ds}' (have {', '.join(LOADERS)})")

        rt = d.get("runtime") or {}
        base = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p
        self.output_dir = base(rt.get("output_dir", "outputs"))
        self.data_dir = base(rt.get("data_dir", "data"))
        self.run_name = rt.get("run_name") or "__".join(
            name + (f"x{c}" if c > 1 else "") for name, c in count.items())
        self.questions_in_flight = int(rt.get("questions_in_flight", 200))
        self.request_timeout = float(rt.get("request_timeout", 4 * 3600))
        self.gpu_memory_utilization = rt.get("gpu_memory_utilization", 0.94)
        self.max_num_seqs = int(rt.get("max_num_seqs", 128))

    def attempts_path(self, model: str, ds: str) -> Path:
        return self.output_dir / "attempts" / model / ds / "generations.jsonl"

    def market_dir(self, ds: str) -> Path:
        return self.output_dir / "market" / self.run_name / ds

    def entries(self, q: str) -> list[tuple[str, int]]:
        """The pool of question q: (model, sample) in round-robin order over the models (a seeded order per
        question), each model contributing the samples k*quota .. k*quota+quota-1 of its attempts."""
        order = list(self.models)
        random.Random(f"{q}|{self.k}").shuffle(order)
        return [(m, self.k * self.quota[m] + i) for i in range(max(self.quota.values())) for m in order
                if i < self.quota[m]]

    def samples_needed(self, model: str) -> int:
        """Samples per question that `generate` writes for a model: 0 .. (k+1)*quota-1."""
        return (self.k + 1) * self.quota[model]

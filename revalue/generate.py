"""The attempts: every model in a seat answers every question independently, several times.

A model in s seats writes s x pool.attempts_per_trader attempts per question (samples 0, 1, ...), each with its own
request seed. The prompt is the question and the instruction to box the final answer, as the only user turn.

    python -m revalue.generate --config configs/market.yaml [--model Qwen/Qwen3.8-27B-FP8] [--dataset hle] [--limit 20]

Rows: <output_dir>/attempts/<model>/<dataset>/generations.jsonl, one per (question, sample). A rerun only sends what
is missing; a request that failed is recorded with its error and sent again by the next run.
"""

import argparse
import asyncio
import json
import time
from collections import Counter

from .client import Client, PrioritySemaphore, read_jsonl, request_seed
from .config import Config, Model
from .data import load_items, run_order
from .scoring import log


async def generate(cfg: Config, client: Client, model: Model, ds: str, limit: int | None) -> Counter:
    items = load_items(ds, cfg.data_dir)
    by_id = {it["id"]: it for it in items}
    order = run_order(list(by_id), cfg.k)[:limit]
    path = cfg.attempts_path(model.name, ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], int(r["sample"])) for r in read_jsonl(path) if not r.get("error")}
    todo = [(pos, q, s) for s in range(cfg.samples_needed(model.name)) for pos, q in enumerate(order)
            if (q, s) not in done]
    log("generate", f"{model.name} / {ds}: {len(todo)} attempts to write ({len(done)} done) -> {path}")
    if not todo:
        return Counter()
    sem = PrioritySemaphore(model.concurrency)
    cnt, t0 = Counter(), time.time()
    f = path.open("a")

    async def task(pos, q, s):
        it = by_id[q]
        seed = request_seed(cfg.seed, ds, q, s)
        row = {"id": q, "sample": s, "question": it["question"], "answer": it["answer"], **it["meta"],
               "run_seed": cfg.seed, "seed": seed}
        async with sem.slot((s, pos)):
            try:
                m = await client.chat(model.name, it["messages"], seed)
                row.update(max_tokens=m["max_tokens"], reasoning=m["reasoning"], response=m["content"],
                           finish_reason=m["finish_reason"], prompt_tokens=m["prompt_tokens"],
                           completion_tokens=m["completion_tokens"], latency_s=m["latency_s"])
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"[:2000]
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        cnt["error" if row.get("error") else "ok"] += 1

    async def progress():
        while True:
            await asyncio.sleep(120)
            log("progress", f"{model.name} / {ds}: {sum(cnt.values())}/{len(todo)} ({dict(cnt)}), "
                f"{(time.time() - t0) / 60:.0f} min")

    rep = asyncio.create_task(progress())
    try:
        await asyncio.gather(*(task(*x) for x in todo))
    finally:
        rep.cancel()
        f.close()
    log("generate", f"{model.name} / {ds}: done ({dict(cnt)})")
    return cnt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="default: configs/market.yaml")
    ap.add_argument("--model", nargs="*", default=None, help="Hugging Face ids; default: every model in a seat")
    ap.add_argument("--dataset", nargs="*", default=None, help="default: every dataset in the config")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions of the (seeded) run order")
    args = ap.parse_args()
    cfg = Config(args.config)
    models = list(cfg.models.values())
    if args.model:
        if bad := [k for k in args.model if k not in {m.key for m in models}]:
            raise SystemExit(f"not in a seat: {', '.join(bad)} (seats hold {', '.join(m.key for m in models)})")
        models = [m for m in models if m.key in args.model]

    async def run():
        client = Client(cfg, models)
        errors = 0

        async def per_model(m):  # the models have their own servers: they run side by side
            nonlocal errors
            for ds in args.dataset or cfg.datasets:
                errors += (await generate(cfg, client, m, ds, args.limit))["error"]

        try:
            await asyncio.gather(*(per_model(m) for m in models))
        finally:
            await client.close()
        if errors:
            raise SystemExit(f"{errors} requests failed; run the command again to resend them")

    asyncio.run(run())


if __name__ == "__main__":
    main()

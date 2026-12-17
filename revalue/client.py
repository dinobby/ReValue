"""Requests to the models' vLLM servers: chat completions for attempts, condensed solutions and trades, and the raw
continuation that forces a pick out of a trader whose reply has no order block."""

import asyncio
import contextlib
import hashlib
import heapq
import json
import re
import time
from collections import Counter
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from .config import Config, Model
from .scoring import log, score_checked

UNREACHABLE_RETRIES = 3
FORCE_TOKENS = 8


def request_seed(run_seed: int, name: str, id_: str, sample: int) -> int:
    """Every request has its own seed, a hash of the run seed and what the request is for."""
    blob = f"{run_seed}|{name}|{id_}|{sample}".encode()
    return int(hashlib.sha256(blob).hexdigest(), 16) % 2**31


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()] if path.exists() else []


def last_tag(text: str, pattern: str) -> str | None:
    m = re.findall(pattern, (text or "").replace("*", ""), flags=re.I)
    return m[-1].upper().replace(" ", "") if m else None


def unreachable(e: BaseException) -> bool:
    """The server could not be reached or dropped the connection (not a timeout): safe to resend."""
    import openai

    if isinstance(e, (openai.APITimeoutError, httpx.TimeoutException)):
        return False
    return isinstance(e, (openai.APIConnectionError, httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError,
                          httpx.WriteError))


class ReplicaPool:
    """One OpenAI client per server of a model; each request goes to the server with the fewest in flight."""

    def __init__(self, urls: list[str]):
        self.clients = [AsyncOpenAI(base_url=u, api_key="EMPTY", max_retries=2) for u in urls]
        self.inflight = [0] * len(urls)

    @contextlib.asynccontextmanager
    async def pick(self):
        i = min(range(len(self.clients)), key=self.inflight.__getitem__)
        self.inflight[i] += 1
        try:
            yield self.clients[i], str(self.clients[i].base_url).rstrip("/")
        finally:
            self.inflight[i] -= 1


class PrioritySemaphore:
    """A concurrency cap whose waiters are served lowest priority first (FIFO within one priority). Every request
    queues first and slots are handed out on the next loop tick, so the opening burst (all tasks are created before
    any runs) is in priority order too, not in creation order."""

    def __init__(self, value: int):
        self._free = value
        self._waiters: list = []  # heap of (priority, arrival, future)
        self._arrival = 0
        self._dispatch_scheduled = False

    @contextlib.asynccontextmanager
    async def slot(self, priority):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._arrival += 1
        heapq.heappush(self._waiters, (priority, self._arrival, fut))
        if not self._dispatch_scheduled:
            self._dispatch_scheduled = True
            loop.call_soon(self._dispatch)
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():  # handed a slot, then cancelled: pass it on
                self._release()
            raise
        try:
            yield
        finally:
            self._release()

    def _dispatch(self):
        self._dispatch_scheduled = False
        while self._free > 0 and self._waiters:
            fut = heapq.heappop(self._waiters)[2]
            if not fut.done():  # skip waiters cancelled while queued
                self._free -= 1
                fut.set_result(None)

    def _release(self):
        self._free += 1
        self._dispatch()


class Client:
    """Every model call of a run. An `agent` is a model's name or a seat's name (a seat of a model that holds several
    seats is <model>#<i>): the agent picks the model's servers and enters the request's seed."""

    def __init__(self, cfg: Config, models: list[Model] | None = None):
        self.cfg = cfg
        self.agents: dict[str, Model] = {m.name: m for m in (models or cfg.models.values())}
        if models is None:
            self.agents.update(cfg.seat_model)
        for m in set(self.agents.values()):
            if not m.urls:
                raise SystemExit(f"{cfg.path}: model '{m.key}' has no `urls`")
        self.pools = {m.name: ReplicaPool(m.urls) for m in set(self.agents.values())}
        self.http = httpx.AsyncClient(timeout=600)
        # forced picks get a connection pool without a limit: one holds its connection for minutes (a ~33k-token
        # prefill), and on a shared pool of 100 connections other requests time out waiting for one
        self.raw = httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=None,
                                                                      max_keepalive_connections=256))
        self.context: dict[str, int] = {}
        self.tok: dict[str, object] = {}
        self.calls, self.tokens = Counter(), Counter()

    async def context_len(self, model: Model, url: str) -> int:
        if model.name not in self.context:
            r = await self.http.get(url + "/models")
            r.raise_for_status()
            self.context[model.name] = r.json()["data"][0].get("max_model_len") or self.cfg.max_context
        return self.context[model.name]

    async def prompt_budget(self, model: Model, url: str, messages: list) -> int:
        """Output budget = min(max_output_tokens, context - prompt)."""
        cap = self.cfg.max_output_tokens
        try:
            r = await self.http.post(url.removesuffix("/v1") + "/tokenize",
                                     json={"model": model.served, "messages": messages, "add_generation_prompt": True,
                                           **model.tmpl})
            r.raise_for_status()
            return max(1, min(cap, await self.context_len(model, url) - r.json()["count"]))
        except Exception:
            return cap

    async def chat(self, agent: str, messages: list, seed: int) -> dict:
        """One chat completion under the protocol's sampling settings, thinking on."""
        model, sp = self.agents[agent], self.cfg.sampling
        t0 = time.time()
        for attempt in range(UNREACHABLE_RETRIES + 1):
            async with self.pools[model.name].pick() as (client, url):
                try:
                    max_tokens = await self.prompt_budget(model, url, messages)
                    resp = await client.chat.completions.create(
                        model=model.served, messages=messages, temperature=sp["temperature"], top_p=sp["top_p"],
                        presence_penalty=sp["presence_penalty"], frequency_penalty=sp["frequency_penalty"],
                        seed=seed, max_tokens=max_tokens, timeout=self.cfg.request_timeout, **model.top,
                        extra_body={"top_k": sp["top_k"], "min_p": sp["min_p"],
                                    "repetition_penalty": sp["repetition_penalty"], **model.tmpl})
                    break
                except Exception as e:
                    if attempt < UNREACHABLE_RETRIES and unreachable(e):
                        continue
                    raise
        msg, ch = resp.choices[0].message, resp.choices[0]
        self.calls[agent] += 1
        self.tokens[agent] += resp.usage.completion_tokens
        return {"content": msg.content or "",
                "reasoning": getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None),
                "finish_reason": ch.finish_reason, "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens, "max_tokens": max_tokens, "seed": seed,
                "latency_s": round(time.time() - t0, 1)}

    async def __call__(self, agent: str, prompt: str, seed_key: str, gold: str, answer_type: str | None,
                       dataset: str) -> dict:
        """A market call (condense or trade): the prompt as the only user turn; the reply's box is scored."""
        # the "ensemble/" prefix is part of the seeds of the paper's runs
        seed = request_seed(self.cfg.seed, f"ensemble/{seed_key}", agent, 0)
        m = await self.chat(agent, [{"role": "user", "content": prompt}], seed)
        sc = score_checked(dataset, gold, m["content"], answer_type)
        has = sc["boxed"] is not None
        vconf = last_tag(m["content"], r"CONFIDENCE\s*:\s*(\d{1,3}(?:\.\d+)?)\s*%?")
        return {"agent": agent, "content": m["content"], "reasoning": m["reasoning"],
                "pred": sc["pred"] if has else None, "boxed": sc["boxed"], "method": sc["method"],
                "correct": sc["correct"], "conf": min(float(vconf), 100.0) / 100 if has and vconf else None,
                "finish_reason": m["finish_reason"], "prompt_tokens": m["prompt_tokens"],
                "completion_tokens": m["completion_tokens"], "latency_s": m["latency_s"]}

    # ------------------------------------------------------------ forced pick

    def tokenizer(self, model: Model):
        if model.name not in self.tok:
            from transformers import AutoTokenizer
            self.tok[model.name] = AutoTokenizer.from_pretrained(model.path, trust_remote_code=model.trust_remote_code)
        return self.tok[model.name]

    def render(self, agent: str, prompt: str, m: dict, think: str, after: str, head: str) -> str:
        """The raw text to continue: the chat template's rendering of the prompt (as the chat endpoint renders it),
        the call's own output, a time-is-up sentence, the end of thinking and `head`."""
        model = self.agents[agent]
        if model.think_open is None or model.think_close is None:
            raise SystemExit(f"{self.cfg.path}: model '{model.key}' needs think_open and think_close for a forced pick")
        start = self.tokenizer(model).apply_chat_template([{"role": "user", "content": prompt}],
                                                          add_generation_prompt=True, tokenize=False,
                                                          **model.tmpl["chat_template_kwargs"])
        reasoning, content = (m.get("reasoning") or "").rstrip(), (m.get("content") or "").strip()
        if content:  # thinking had ended and the reply itself lacks the lines (or was cut)
            tail = model.think_close + content + f"\n\n{after}\n{head}"
        else:
            tail = f"\n\n{think}" + model.think_close + head
        return start + model.think_open + reasoning + tail

    async def force(self, agent: str, text: str, key: str, choices: list[str], head: str) -> dict:
        """Continue `text` with one of `choices`. A request the server refuses (over the context, or a server error
        that persists) gives finish_reason 'refused' and no text."""
        model, sp = self.agents[agent], self.cfg.sampling
        body = {"model": model.served, "prompt": text, "max_tokens": FORCE_TOKENS, "temperature": sp["temperature"],
                "top_p": sp["top_p"], "top_k": sp["top_k"], "min_p": sp["min_p"],
                "seed": request_seed(self.cfg.seed, f"ensemble/{key}", agent, 0), "add_special_tokens": False,
                "skip_special_tokens": False, "structured_outputs": {"choice": choices}}
        t0 = time.time()
        for attempt in range(UNREACHABLE_RETRIES + 1):
            async with self.pools[model.name].pick() as (_client, url):
                try:
                    r = await self.raw.post(url + "/completions", json=body, timeout=self.cfg.request_timeout)
                    if r.status_code >= 500 and attempt < UNREACHABLE_RETRIES:  # a server error: send again
                        await asyncio.sleep(5)
                        continue
                    break
                except Exception as e:
                    if attempt < UNREACHABLE_RETRIES and unreachable(e):
                        continue
                    raise
        if r.status_code == 400 or r.status_code >= 500:
            log("warn", f"forced pick {key} refused: {r.text[:200]}")
            return {"content": "", "finish_reason": "refused", "error": r.text[:500], "prompt_tokens": None,
                    "completion_tokens": 0, "forced": True}
        r.raise_for_status()
        j = r.json()
        c = j["choices"][0]
        self.calls[agent] += 1
        self.tokens[agent] += j["usage"]["completion_tokens"]
        return {"content": head + c["text"].strip(), "finish_reason": c["finish_reason"],
                "prompt_tokens": j["usage"]["prompt_tokens"], "completion_tokens": j["usage"]["completion_tokens"],
                "forced": True, "latency_s": round(time.time() - t0, 1)}

    async def close(self):
        await self.http.aclose()
        await self.raw.aclose()
        for p in self.pools.values():
            for c in p.clients:
                await c.close()

"""Start one vLLM server for a model of the config, with the settings of our runs.

    python -m revalue.serve --config configs/market.yaml --model Qwen/Qwen3.8-27B-FP8 --gpus 0 --port 8001
    python -m revalue.serve --config configs/market.yaml --model RedHatAI/gemma-4-31B-it-FP8-block --gpus 1,2 --port 8002

The number of GPUs must be a multiple of the model's `tensor_parallel`; the rest become data-parallel replicas
behind the one port. Put the server's address under the model's `urls` (several servers of a model are fine).
--dry-run prints the command.
"""

import argparse
import os
import shlex
import sys
from urllib.parse import urlparse

from .config import Config


def version_tuple(v: str) -> tuple:
    return tuple(int(x) for x in v.split(".")[:3] if x.isdigit())


def command(cfg: Config, key: str, gpus: list[str], port: int) -> list[str]:
    m = cfg.all_models[key]
    if len(gpus) % m.tp:
        raise SystemExit(f"{key} needs a multiple of {m.tp} GPUs (tensor_parallel), got {len(gpus)}")
    dp = len(gpus) // m.tp
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", m.path,
           "--served-model-name", m.served, "--host", "127.0.0.1", "--port", str(port),
           "--tensor-parallel-size", str(m.tp), "--data-parallel-size", str(dp),
           "--max-model-len", str(cfg.max_context),
           "--gpu-memory-utilization", str(cfg.gpu_memory_utilization),
           "--max-num-seqs", str(cfg.max_num_seqs),
           "--enable-prefix-caching", "--dtype", "bfloat16",
           "--generation-config", "vllm"]  # sampling defaults from the request, not from the checkpoint
    if dp > 1:
        cmd += ["--data-parallel-rpc-port", str(port + 20000)]
    if m.reasoning_parser:
        cmd += ["--reasoning-parser", m.reasoning_parser]
    if m.multimodal:  # the prompts are text-only: no memory for video, one image slot
        cmd += ["--limit-mm-per-prompt", '{"image": 1, "video": 0}']
    if m.trust_remote_code:
        cmd += ["--trust-remote-code"]
    return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="default: configs/market.yaml")
    ap.add_argument("--model", required=True, help="the Hugging Face id of an entry of `models:`")
    ap.add_argument("--gpus", required=True, help="comma-separated GPU ids, e.g. 0 or 0,1")
    ap.add_argument("--port", type=int, default=None, help="default: the port of the model's first url")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = Config(args.config)
    if args.model not in cfg.all_models:
        raise SystemExit(f"unknown model '{args.model}' (have {', '.join(cfg.all_models)})")
    m = cfg.all_models[args.model]
    port = args.port or (urlparse(m.urls[0]).port if m.urls else None)
    if not port:
        raise SystemExit("give --port (the model has no url in the config)")
    gpus = [g for g in args.gpus.split(",") if g.strip()]
    cmd = command(cfg, args.model, gpus, port)
    env = {"CUDA_VISIBLE_DEVICES": ",".join(gpus)}
    defaults = {"VLLM_ENGINE_READY_TIMEOUT_S": "3600", "VLLM_HOST_IP": "127.0.0.1", "GLOO_SOCKET_IFNAME": "lo",
                "NCCL_SOCKET_IFNAME": "lo"}
    env.update({k: v for k, v in defaults.items() if k not in os.environ})
    if args.dry_run:
        print(" ".join(f"{k}={v}" for k, v in env.items()), shlex.join(cmd))
        return
    if m.min_vllm:
        import vllm
        if version_tuple(vllm.__version__) < version_tuple(m.min_vllm):
            raise SystemExit(f"{args.model} needs vLLM >= {m.min_vllm} (installed: {vllm.__version__})")
    os.execvpe(cmd[0], cmd, {**os.environ, **env})


if __name__ == "__main__":
    main()

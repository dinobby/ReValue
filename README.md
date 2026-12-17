# [ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reasoning](https://arxiv.org/abs/2612.26870)

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2612.26870)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Justin Chih-Yao Chen](https://dinobby.github.io/) | [Zaid Khan](https://zaidkhan.me/) | [Joykirat Singh](https://joykirat18.github.io/) | [Runchu Tian](https://runchu-tian.github.io/) | [Hyunji Lee](https://amy-hyunji.github.io/) | [Elias Stengel-Eskin](https://esteng.github.io/) | [Mohit Bansal](https://www.cs.unc.edu/~mbansal/)

<div align="center">
  <img width="1000" alt="Majority vote, multi-agent discussion and the prediction market on one question" src="docs/fig1.png">
</div>

## Overview

This repository contains the code for ReValue, a training-free framework in which `N` LLM agents each sample `k` solutions to a question. Then, distinct answers are listed on a prediction market, where the agents bet chips on them over at most two rounds, and the answer with the highest closing price will be selected as the final answer.

<div align="center">
  <img width="1000" alt="The six steps of the market on one question" src="docs/method.png">
</div>

## Installation

Python 3.12 and GPUs that can serve the models with [vLLM](https://github.com/vllm-project/vllm).

```bash
git clone https://github.com/dinobby/ReValue.git
cd ReValue
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login   # HLE is a gated dataset
```

## Running the Experiment

Everything is set in [`configs/market.yaml`](configs/market.yaml).

```bash
# 1. Serve the models, one vLLM server per model
python -m revalue.serve --config configs/market.yaml --model Qwen/Qwen3.8-27B-FP8 --gpus 0 --port 8001
python -m revalue.serve --config configs/market.yaml --model RedHatAI/gemma-4-31B-it-FP8-block --gpus 1,2 --port 8002
python -m revalue.serve --config configs/market.yaml --model RedHatAI/Muse-Glimmer-30B-FP8-block --gpus 3 --port 8003

# 2. Sample the solutions (5 per model per question)
python -m revalue.generate --config configs/market.yaml

# 3. Run the market and print the results
python -m revalue.market --config configs/market.yaml
```

Add `--dataset gpqa_diamond --limit 20` to steps 2 and 3 for a quick check. Both steps resume when rerun.

Results are written to `outputs/market/<run_name>/<dataset>/`: `report.md` has the accuracy tables and
`market.jsonl` the full record of every question (prices, bets, payoffs, final answer).

## Configuration

The agents are chosen under `traders` in the config, each by its Hugging Face id:

```yaml
traders:
  trader_1: RedHatAI/Muse-Glimmer-30B-FP8-block
  trader_2: RedHatAI/gemma-4-31B-it-FP8-block
  trader_3: Qwen/Qwen3.8-27B-FP8
```

Any assignment works, including the same model in all three seats. To use another model, add it under `models`.
The datasets (`hle`, `beyondaime`, `gpqa_diamond`, `mmlu_pro`, `supergpqa`, `arc_agi1`, `arc_agi2`), the market
parameters and the sampling settings are in the same file, each with comments.

## Citation

```bibtex
@article{chen2026revalue,
  title   = {ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reasoning},
  author  = {Chen, Justin Chih-Yao and Khan, Zaid and Singh, Joykirat and Tian, Runchu and Lee, Hyunji and Stengel-Eskin, Elias and Bansal, Mohit},
  journal = {arXiv preprint arXiv:2612.26870},
  year    = {2026}
}
```

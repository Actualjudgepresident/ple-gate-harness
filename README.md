# ple-engineering-harness

A gate-first agent for PLE tasks: the harness, not the model, decides when the work is finished.

- `harness.py`: register, gate, audit and improve stages. `HARNESS_ARM` picks the ablation arm: `base`, `register`, `gate`, `audit` or `full`.
- `loop.py`: the agent loop, from google-research/ple `sample_submissions/custom-openai/serve.py` (Apache-2.0; changes listed at the top).
- `serve.py`, `taskbridge.py`: entry point and serve protocol.
- `tests/test_stages.py`: control-flow tests with a scripted model. No Docker or key needed.
- `.github/workflows/dev-runs.yml`, `devrun/`: run the official evaluator on GitHub-hosted runners, one dev task each. The tasks are gated, so logs show scores only and results are encrypted.
- `analysis/`: the leaderboard analysis cited in the writeup.

The harness stops itself before the competition's 100M-token cap (`TOKEN_CAP`). Dev runs set `TASK_MINUTES` to fit the runners' job limit; the submitted configuration uses the full task time.

Not yet done: `kit check`, dev runs and `artifacts/`.

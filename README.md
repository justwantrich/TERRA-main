# TERRA: Event-Driven Time-Series Forecasting with Text and Residual Memory

Palm-oil forecasting with **text summaries**, **numeric baselines**, and **TRM (temporal residual memory)** retrieval.

## Repository layout

```
TERRA/
├── data/                    # Public CSV (prices + news, MYR)
├── summary/                 # Step 1: window summaries (local Ollama)
├── preprocessing/           # Optional USD→MYR (skip if data already MYR)
├── reasoner/                # Method core — see reasoner/README.md
│   ├── core/                # Multi-provider LLM API
│   ├── inputs/              # Summary → reasoner_input.jsonl
│   ├── baselines/           # NeuralForecast baselines
│   ├── merge/               # Merge text + baseline
│   ├── memory/              # Build TRM memory
│   └── inference/           # run_residual (no TRM) + run_with_trm (TERRA)
├── config/env.example
└── _local_runs/             # All outputs (gitignored)
```

## Data (Git LFS)

The reproducibility CSV under `data/` is stored with **Git LFS**. After cloning:

```bash
git lfs install
git clone <repo-url>
cd TERRA
git lfs pull
```

See [data/README.md](data/README.md) for the filename and column overview.

## Quick start

```bash
pip install -r requirements.txt
cp config/env.example config/local.env   # add API keys; do not commit

# Step 1 — requires Ollama
python summary/build_windows_and_summaries.py
```

Full pipeline (steps 2–7): **[reasoner/README.md](reasoner/README.md)**

## LLM providers (steps 5–7)

| `--provider` | Default model | Env var |
|--------------|---------------|---------|
| `deepseek` | `deepseek-v4-flash` | `DEEPSEEK_API_KEY` |
| `qwen` | `qwen3.6-plus` | `QWEN_API_KEY` |
| `gemini` | `gemini-3.1-pro-preview` | `GEMINI_API_KEY` |
| `openai` | `gpt-5.5` | `OPENAI_API_KEY` |

## What to upload vs keep local

| Upload to GitHub | Keep local only |
|------------------|-----------------|
| `data/*.csv` | `_local_runs/` |
| `summary/`, `reasoner/`, `config/env.example` | `result-baseline/`, `reasoner_outputs/`, `TRM_output/` |
| `README.md`, `requirements.txt`, `LICENSE` | API keys, predictions, memory files |

## License

MIT — see [LICENSE](LICENSE). Copyright holder in LICENSE can be updated to your name before publication.

# TERRA

**Text-Enhanced Residual Reasoning for time-series forecasting** — a dual-branch framework that combines numeric baselines with news-driven residual correction and retrieval memory (TRM).

![TERRA framework](docs/framework.png)

## Idea

Commodity prices move with both market dynamics and news. TERRA treats forecasting in two steps:

1. **Numeric branch** — a time-series model produces baseline price forecasts.
2. **Text branch** — news is compressed and summarized; an LLM predicts a *residual* that adjusts the baseline.

On the training split, prediction errors are profiled into **TRM memory**. At validation and test time, similar past cases are retrieved to calibrate the residual correction. The final forecast is:

$$\hat{y} = \hat{y}_{\text{base}} + \hat{r}$$

## Data

Public palm-oil futures prices (Investing.com) aligned with MPOB news articles, under `data/`. After cloning, run `git lfs pull` if the CSV is not present.

## Reproduce

```bash
pip install -r requirements.txt
cp config/env.example config/local.env   # API keys — do not commit
python summary/build_windows_and_summaries.py
```

Further scripts live under `reasoner/` and `summary/`.

## License

MIT — see [LICENSE](LICENSE).

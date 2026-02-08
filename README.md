# Online Time Series Forecasting with River

> Predict future values from streaming time series data using models that learn incrementally — no batch retraining required.

## Overview

### What is this?

This project implements online time series forecasting using [River](https://riverml.xyz), a Python library for online machine learning. It provides a ready-to-run pipeline that ingests time series observations one at a time, updates a forecasting model on each new data point, and produces multi-step-ahead predictions — all without storing the full dataset in memory or retraining from scratch.

### Why use this?

Traditional time series models (ARIMA, Prophet, etc.) require batch retraining whenever new data arrives. For applications where data streams continuously — sensor readings, demand signals, financial ticks — this becomes impractical. Online forecasters update their parameters with each new observation, adapting to changing patterns in real time while keeping memory and compute costs constant.

### When to use this?

Use this workflow when you have sequential numeric data and need to:

- Forecast future values as new observations arrive
- Adapt to non-stationary patterns (trend shifts, seasonal changes) automatically
- Operate under memory constraints where storing the full history is infeasible
- Prototype or benchmark online forecasting models quickly

**Example use cases:**
- Demand forecasting for inventory planning
- Sensor reading prediction for IoT monitoring
- Energy consumption or water flow forecasting
- Financial time series with evolving patterns

---

## Quick Start

### Prerequisites

- Python 3.10+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-online-ml-river-time-series-forecasting.git
cd workflow-online-ml-river-time-series-forecasting
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train and evaluate SNARIMAX on AirlinePassengers (default)
python scripts/train_and_evaluate.py

# Use a specific config file
python scripts/train_and_evaluate.py --config config/airline_holt_winters.yaml

# Generate a 12-step-ahead forecast after training on all data
python scripts/forecast.py --horizon 12

# Compare SNARIMAX vs Holt-Winters side by side
python scripts/compare_models.py
```

---

## Project Structure

```
workflow-online-ml-river-time-series-forecasting/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                # Default SNARIMAX configuration
│   └── airline_holt_winters.yaml   # Holt-Winters tuned for AirlinePassengers
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py              # Dataset loading (built-in + CSV)
│   ├── models/
│   │   ├── __init__.py
│   │   └── factory.py             # Model construction from config
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py           # Rolling-origin evaluation with logging
│   └── utils/
│       ├── __init__.py
│       └── config.py              # YAML config loading and merging
├── scripts/
│   ├── train_and_evaluate.py      # Main entry: train + rolling evaluation
│   ├── forecast.py                # Train on full data + produce forecast
│   └── compare_models.py          # Side-by-side model comparison
└── tests/
    ├── __init__.py
    └── test_pipeline.py           # Smoke tests for the pipeline
```

**Why this structure?** The project follows standard ML project conventions: `config/` separates hyperparameters from code, `src/` groups modules by responsibility (data loading, model building, evaluation), and `scripts/` provides clear entry points. This makes it straightforward to swap datasets, try new model configurations, or extend with additional forecasters.

---

## Configuration

All settings live in YAML files under `config/`. CLI arguments override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset` | Built-in name (`airline_passengers`, `water_flow`) or CSV path | `airline_passengers` |
| `model_type` | `snarimax` or `holt_winters` | `snarimax` |
| `horizon` | Number of steps ahead to forecast | `12` |
| `grace_period` | Warmup observations before evaluation starts | horizon |
| `print_every` | Print progress every N steps (0 = silent) | `20` |
| `output_file` | Path to save per-step forecasts as CSV | `null` |

### SNARIMAX Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `p` | Autoregressive order (number of past-value lags) | `12` |
| `d` | Differencing order (for non-stationarity) | `1` |
| `q` | Moving average order (number of past-error lags) | `0` |
| `m` | Seasonal period (1 = non-seasonal) | `12` |
| `sp` | Seasonal autoregressive order | `0` |
| `sd` | Seasonal differencing order | `1` |
| `sq` | Seasonal moving average order | `0` |

### Holt-Winters Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `alpha` | Level smoothing (0-1) | `0.3` |
| `beta` | Trend smoothing (null = no trend) | `0.1` |
| `gamma` | Seasonal smoothing (null = no seasonality) | `0.6` |
| `seasonality` | Seasonal period length | `12` |
| `multiplicative` | Multiplicative vs additive decomposition | `true` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six stages that map to River's online learning protocol:

1. **Load a time series stream** — Data arrives as `(features, value)` pairs. Use a built-in dataset or point to a CSV file.

2. **Select and configure a model** — Choose SNARIMAX for flexible ARIMA-like modeling or Holt-Winters for exponential smoothing. Set the lag structure to match your data's periodicity.

3. **Train incrementally** — Each observation updates the model via `learn_one(y)`. No batch reprocessing needed.

4. **Produce multi-step forecasts** — Call `forecast(horizon=h)` to get predictions for the next *h* time steps. The model uses its own predictions as future lags (recursive forecasting).

5. **Evaluate forecast accuracy** — Rolling-origin evaluation: at each time step, forecast *h* steps ahead, compare to actuals, then update the model. MAE is reported per horizon step.

6. **Adapt to evolving patterns** — The model continuously adapts as new data arrives. SNARIMAX updates its regressor weights via online SGD; Holt-Winters inherently down-weights older observations through exponential smoothing.

### Using a Custom CSV Dataset

```bash
python scripts/train_and_evaluate.py \
    --dataset /path/to/your/data.csv \
    --model snarimax \
    --horizon 6
```

The CSV must have a numeric target column. Set `csv_target_column` in the config or pass it via YAML.

### Exporting Forecasts

```bash
# Save per-step evaluation results to CSV
python scripts/train_and_evaluate.py --output results.csv

# Get forecast as JSON (useful for downstream pipelines)
python scripts/forecast.py --format json --horizon 24
```

### Advanced Options

All scripts support `--help`:

```bash
python scripts/train_and_evaluate.py --help
python scripts/forecast.py --help
python scripts/compare_models.py --help
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Format with your preferred tool (e.g., `black`, `ruff`).

---

## References

- [River documentation](https://riverml.xyz) — Official docs for the River online ML library
- [River GitHub repository](https://github.com/online-ml/river) — Source code and examples
- [River JMLR paper](https://www.jmlr.org/papers/volume22/20-1380/20-1380.pdf) — Academic reference for the library
- [SNARIMAX in River](https://riverml.xyz/latest/api/time-series/SNARIMAX/) — API reference for the SNARIMAX model
- [Holt-Winters in River](https://riverml.xyz/latest/api/time-series/HoltWinters/) — API reference for exponential smoothing

---

## License

MIT

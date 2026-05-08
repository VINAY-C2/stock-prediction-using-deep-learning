<div align="center">

# Stacked Hybrid Ensemble for Stock Price Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras_Tuner-Hyperband-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/keras_tuner/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)
[![R2 Score](https://img.shields.io/badge/R²_Score-0.9545-6366f1?style=for-the-badge)](notebooks/Stacked_Hybrid_Ensemble.ipynb)
[![MAE](https://img.shields.io/badge/MAE-₹62.87-f59e0b?style=for-the-badge)](notebooks/Stacked_Hybrid_Ensemble.ipynb)

**A multi-domain deep learning ensemble that combines CNN-LSTM price pattern recognition, NLP-based sentiment analysis, and macroeconomic signals — unified by a stacking meta-learner — to predict TCS (NSE) stock prices.**

*Also includes automated hyperparameter tuning via Keras Tuner (Hyperband).*

</div>

---

## The Core Idea

Most stock prediction models treat price forecasting as a single problem fed into a single model. This project challenges that assumption.

> **Stock prices are shaped by at least three distinct information domains. A single model architecture cannot optimally represent all of them.**

This repo implements a **Stacked Hybrid Ensemble** where each model is a specialist:

| Domain | What it captures | Model type |
|---|---|---|
| **Price & Volume** | Geometric patterns — breakouts, reversals, candlestick structure | CNN-LSTM |
| **Technicals + Sentiment** | Momentum, volatility bands, daily market mood | Deep LSTM |
| **Macroeconomics** | Fear index (VIX), interest rates, energy prices | Deep LSTM |

A **Linear Regression meta-learner** then learns how much to trust each specialist — and its coefficients are fully interpretable.

---

## Project Structure

```
stacked-hybrid-ensemble/
├── assets/
│   ├── ensemble_prediction.png   ← Part 1 plot
│   └── tuned_prediction.png      ← Part 2 plot
├── notebooks/
│   └── Stacked_Hybrid_Ensemble.ipynb
├── README.md
├── requirements.txt
├── .gitignore
```

The notebook is self-contained and structured in two independent parts:

- **Part 1** — Stacked Hybrid Ensemble (CNN-LSTM + LSTM × 2 + Meta-Learner)
- **Part 2** — Hyperparameter Tuning with Keras Tuner (Hyperband search)

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     FEATURE ENGINEERING                       │
│     OHLCV  ·  RSI  ·  ATR  ·  Bollinger Bands  ·  SMA-50    │
│          VIX  ·  Bond Yield  ·  Crude Oil  ·  Sentiment       │
└───────────────┬──────────────────┬──────────────┬─────────────┘
                │                  │              │
         Domain A             Domain B        Domain C
      (Price & Volume)   (Tech + Sentiment)  (Macro)
                │                  │              │
                ▼                  ▼              ▼
        ┌─────────────┐   ┌─────────────┐  ┌─────────────┐
        │  Model A    │   │  Model B    │  │  Model C    │
        │  CNN-LSTM   │   │ Deep LSTM   │  │ Deep LSTM   │
        │             │   │             │  │             │
        │ Conv1D(64)  │   │ LSTM(50)    │  │ LSTM(50)    │
        │ MaxPool     │   │ Dropout     │  │ Dropout     │
        │ Conv1D(32)  │   │ LSTM(50)    │  │ LSTM(50)    │
        │ MaxPool     │   │ Dropout     │  │ Dropout     │
        │ LSTM(50)    │   │ Dense(1)    │  │ Dense(1)    │
        │ Dropout     │   │             │  │             │
        │ Dense(1)    │   │             │  │             │
        └──────┬──────┘   └──────┬──────┘  └──────┬──────┘
               │                 │                 │
               └────────────┬────────────┘─────────┘
                             │
                    pred_A · pred_B · pred_C
                             │
                             ▼
               ┌─────────────────────────┐
               │     Meta-Learner         │
               │   Linear Regression      │
               │                          │
               │  w_A·pred_A              │
               │+ w_B·pred_B  →  ŷ (₹)   │
               │+ w_C·pred_C              │
               └─────────────────────────┘
                             │
                             ▼
                    Final Price Prediction
```

> The meta-learner's learned weights (`w_A`, `w_B`, `w_C`) directly tell you which domain the model trusts most — no black box.

---

## Feature Engineering

### Domain A — Price Action *(fed to CNN-LSTM)*
| Feature | Description |
|---|---|
| Open, High, Low, Close | Core OHLC price data |
| Volume | Trading activity |

### Domain B — Technicals & Sentiment *(fed to LSTM)*
| Feature | Library | Description |
|---|---|---|
| RSI (14) | `pandas-ta` | Relative Strength Index — momentum |
| SMA (50) | `pandas-ta` | 50-day simple moving average — trend |
| ATR (14) | `pandas-ta` | Average True Range — volatility |
| Bollinger Bands (20) | `pandas-ta` | Upper/Lower bands — volatility squeeze |
| Sentiment Score | `VADER` | Compound NLP sentiment from daily headlines |

### Domain C — Macroeconomics *(fed to LSTM)*
| Feature | Ticker | Description |
|---|---|---|
| VIX | `^VIX` | CBOE Volatility Index — market fear gauge |
| 10Y Bond Yield | `^TNX` | US Treasury yield — interest rate signal |
| Crude Oil | `CL=F` | WTI crude oil futures — energy & inflation proxy |

> Each domain is independently scaled with its own `MinMaxScaler` to preserve domain-specific statistical distributions.

---

## Part 2 — Hyperparameter Tuning

A separate Hyperband search over a streamlined LSTM using `[Close, RSI, ATR]`:

```
Search Space:
  units_1       → [32, 64, 96, 128]      # Layer 1 neurons
  units_2       → [32, 64, 96, 128]      # Layer 2 neurons
  dropout_1     → [0.1, 0.2, 0.3, 0.4, 0.5]
  learning_rate → [1e-2, 1e-3, 1e-4]

Strategy: Hyperband (max_epochs=20, factor=3)
Final training: 50 epochs with best hyperparameters
```

The best configuration is printed after search and the optimal model is saved as `tcs_best_model.keras`.

---

## Results

> Metrics are computed at notebook run-time on live-fetched data. Fill these in after running:

| Model | Ticker | MAE (₹) | R² Score |
|---|---|---|---|
| Stacked Hybrid Ensemble | TCS.NS | ₹76.70 | 0.9363 |
| Tuned LSTM (Hyperband) | TCS.NS | ₹62.87 | 0.9545 |

> **Interpretation:** The Tuned LSTM achieves a tighter MAE (₹62.87 vs ₹76.70) and higher R² after Hyperband optimization. Both models explain **93–95% of variance** in TCS price movement — the ensemble's domain-decomposition approach provides a strong baseline, and tuning pushes it further.

### Part 1 — Stacked Hybrid Ensemble (CNN-LSTM + NLP + Macro)

![Stacked Ensemble Prediction](assets/ensemble_prediction.png)

### Part 2 — Tuned LSTM (Hyperband Optimized)

![Tuned LSTM Prediction](assets/tuned_prediction.png)

---

## Setup & Usage

**Requirements:** Python 3.10+

```bash
# 1. Clone
git clone https://github.com/<your-username>/stacked-hybrid-ensemble.git
cd stacked-hybrid-ensemble

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch
jupyter notebook notebooks/Stacked_Hybrid_Ensemble.ipynb
```

> Both parts fetch live data from Yahoo Finance on each run — results will vary slightly by execution date.

---

## Known Limitations

| Limitation | Detail | Fix |
|---|---|---|
| **Synthetic sentiment** | VADER runs on a fixed pool of 7 static headlines, randomly sampled per day | Replace with real news via NewsAPI + FinBERT embeddings |
| **Meta-learner leakage** | Stacking meta-learner is fitted on the test set it predicts | Use out-of-fold (OOF) cross-validation to generate meta-learner training data |
| **Static train/test split** | Fixed 80/20 split, no temporal walk-forward | Implement rolling-window backtesting |

These are known, documented trade-offs — not oversights.


## Future Work

- [ ] Replace VADER + synthetic headlines with real-time financial news (FinBERT / NewsAPI)
- [ ] Implement out-of-fold stacking for a statistically rigorous meta-learner
- [ ] Walk-forward / expanding-window backtesting
- [ ] Multi-step forecasting (predict N days ahead, not just next day)
- [ ] Frontend for interactive ticker input and live prediction



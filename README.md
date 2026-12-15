# ✈️ Aircraft Engine Remaining Useful Life (RUL) Prediction — NASA C-MAPSS (`FD002`)

### A comparative PyTorch sequence modeling benchmark (`Vanilla RNN` vs. `GRU` vs. `LSTM`) on multi-regime turbofan engine degradation

> 🛠️ End-to-end predictive maintenance pipeline built in **PyTorch** on the **NASA C-MAPSS `FD002`** dataset (260 training engines, 259 test engines, 6 operating conditions, 21 sensors). Evaluates identical 2-layer recurrent architectures (`hidden_size=64`, `seq_len=30`) with best-validation checkpointing across both **uncapped** and **piecewise-linear capped (`RUL ≤ 125`)** targets.

---

## 🎯 Project Overview

Turbofan engines degrade over flight cycles until failure. Given a 30-cycle sliding window of operational settings and sensor readings, the goal is to predict how many flight cycles remain (**Remaining Useful Life**) before breakdown:

```text
Input Window: (30 flight cycles × 25 features)  ──►  2-Layer RNN / GRU / LSTM  ──►  Last Step  ──►  Linear(64, 1)  ──►  Predicted RUL
```

**Why `FD002` is challenging:**

- Unlike `FD001` (which operates under a single flight condition), `FD002` switches dynamically across **6 distinct altitude/Mach/throttle regimes**, causing sensor readings to jump dramatically from cycle to cycle independent of actual engine wear.
- Models must separate transient operating-condition shifts from true underlying degradation.

---

## 📊 Benchmark Results (FD002 Test Set — 259 Engines)

All three architectures share the exact same hyperparameters (`input_size=25`, `hidden_size=64`, `num_layers=2`, `dropout=0.2`, `batch_size=64`, Adam `lr=0.001`) and restore their lowest-validation-RMSE checkpoint.

### 1. Piecewise-Linear Capped RUL (`RUL ≤ 125` — Standard C-MAPSS Protocol)

| Model | Trainable Parameters | Best Val RMSE | Test RMSE | Test MAE |
|---|---:|---:|---:|---:|
| Vanilla RNN | 14,209 | 17.94 | 17.41 | 13.82 |
| GRU | 42,497 | 17.88 | 18.56 | 12.99 |
| **LSTM** | 56,641 | **17.52** | **16.69** | **12.55** |

### 2. Uncapped RUL (Raw Linear Countdown)

| Model | Trainable Parameters | Best Val RMSE | Test RMSE | Test MAE |
|---|---:|---:|---:|---:|
| Vanilla RNN | 14,209 | **32.78** | 30.77 | 22.81 |
| **GRU** | 42,497 | 34.12 | **29.12** | **21.56** |
| LSTM | 56,641 | 33.93 | 29.37 | 21.61 |

---

## 🔍 Key Findings

**Impact of Piecewise-Linear RUL Capping:**

- Healthy engines early in their lifecycle (RUL > 125) exhibit no measurable physical wear in sensor telemetry. Under uncapped targets, models hit a prediction ceiling around ~144 cycles on healthy engines while tracking near-failure engines (RUL < 50) closely.
- Capping training targets at 125 cycles aligns the regression objective with observable physical degradation.
- The capped scores (best: 16.69 RMSE) are measured against capped test targets, while the uncapped scores (best: 29.12 RMSE) are measured against the real ones. The two tables use different scales, so they shouldn't be compared directly.

**Gated Memory vs. Multi-Regime Noise:**

- Across both experiments, gated architectures (LSTM on capped RUL at 16.69 RMSE; GRU on uncapped RUL at 29.12 RMSE) outperform Vanilla RNN on the unseen 259-engine test set.
- All three models exhibit an initial ~4–9 epoch plateau around ~41.7 (capped) / ~59.0 (uncapped) validation RMSE while learning to disentangle the 6 operating regimes before converging rapidly.

**Best-Checkpoint Restoration Mitigates Overfitting:**

- Higher-capacity gated models (GRU and LSTM) begin overfitting the 208 training engines around epochs 7–12. Snapshotting `model.state_dict()` at the lowest validation RMSE prevents late-epoch overfitting from degrading test generalization.

---

## 🗂️ Dataset & Preprocessing Pipeline

- **Source:** NASA C-MAPSS (`train_FD002.txt`, `test_FD002.txt`, `RUL_FD002.txt`)
- **Engine-Level Split:** 80/20 split by `engine_num` (208 training engines / 52 validation engines, `random_state=42`) to prevent window leakage across splits.
- **Features (25 total):** `cycle_num` + 3 operational settings + 21 sensor channels, standardized with `StandardScaler` fit strictly on training engines.
- **Sliding Windows (`SEQ_LEN = 30`):**
  - Train: 37,432 windows of shape `(30, 25)`
  - Validation: 8,787 windows of shape `(30, 25)`
  - Test: 259 final-cycle windows of shape `(30, 25)` (engines shorter than 30 cycles are left-padded using their initial cycle reading)

---

## 🏗️ Model Architecture (`RULModel`)

```text
Input Sequence: x  (batch_size, 30, 25)
        │
        ▼
Recurrent Backbone (nn.RNN / nn.GRU / nn.LSTM)
  • input_size = 25, hidden_size = 64
  • num_layers = 2, dropout = 0.2, batch_first = True
        │
        ▼  out: (batch_size, 30, 64)
Last Time-Step Slice: out[:, -1, :]  →  (batch_size, 64)
        │
        ▼
Fully Connected Head: nn.Linear(64, 1)  →  (batch_size, 1)
```

---

## 📁 Project Structure

```text
cmapss-fd002-rul-prediction/
│
├── cmapss_fd002_lstm_gru.ipynb   ← full data pipeline, model training, plots & evaluation
├── data/
│   ├── train_FD002.txt
│   ├── test_FD002.txt
│   └── RUL_FD002.txt
├── checkpoints/
│   ├── rnn_fd002_uncapped.pth
│   ├── gru_fd002_uncapped.pth
│   ├── lstm_fd002_uncapped.pth
│   ├── rnn_fd002_capped125.pth
│   ├── gru_fd002_capped125.pth
│   └── lstm_fd002_capped125.pth
└── README.md
```

---

## 🚀 How to Run

1. **Install dependencies:**

   ```bash
   pip install torch numpy pandas scikit-learn matplotlib
   ```

2. **Place the NASA C-MAPSS FD002 files** (`train_FD002.txt`, `test_FD002.txt`, `RUL_FD002.txt`) inside `data/`.

3. **Run the notebook:** Open `cmapss_fd002_lstm_gru.ipynb` in Jupyter or VS Code and run all cells sequentially.

---

## 👨‍💻 Built By

**Hemanth M**
Computer Science Student • Machine Learning Enthusiast

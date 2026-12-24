---
title: MRAFT Trading
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# MRAFT (Multi-Resolution Adaptive Fusion Trader)

Multi-modal equity forecasting prototype and API backend combining time-series decomposition, deep sequence/graph models, explainability, and an isolated zkML + optimistic-escrow benchmarking layer.

- **Live Frontend:** https://mraft-frontend.vercel.app/
- **Design & Trust Boundary Notes:** [`DESIGN.md`](DESIGN.md)

## Architecture

```text
Market Features (62) ─► Full MRAFT (TFT + BiMamba + Stockformer + GAT + CrossAttention, 4.5M params)
                            │
                            ├──► FastAPI / Pydantic API (api/server.py) + Vercel Frontend
                            └──► PredictionHead.forward_raw() (16.8K params) / DistilledStudentMLP (2.1K params)
                                        │
                                        ▼
                                 ONNX (opset 17) ─► EZKL Halo2 Proof ─► OptimisticInferenceEscrow.sol
```

## Checked-In Model Metrics (`results/`)

> **Note on provenance:** `results/summary.json` and `results/test_metrics.json` were produced by different runs/schemas and disagree on `direction_accuracy` — see [`DESIGN.md`](DESIGN.md#3-metrics-provenance-discrepancy-open-item) before citing externally.

| File | Key Metrics |
| --- | --- |
| `results/summary.json` (`RELIANCE.NS`, 62 features, 4.53M params) | `direction_accuracy`: `0.6709`, `signal_accuracy`: `0.5495`, `total_return`: `0.852`, `sharpe`: `0.98`, `sortino`: `1.36`, `max_drawdown`: `-0.1089`, `trades`: `142` |
| `results/test_metrics.json` (`train.py` output) | `val_loss`: `0.3632`, `accuracy`: `0.6198`, `direction_accuracy`: `0.4824` |
| `zkml/results/ezkl_e2e_metrics.json` (`DistilledStudentMLP(62->16->3, relu)`, `ezkl 23.0.5`) | `params`: `1,059`, `logrows`: `15`, `scale`: `13`, `prove`: `3.619s`, `verify`: `0.102s`, `proof.json`: `17,702 B`, **EVM verify gas: `466,499`** |

## Stack (from `requirements.txt` & `zkml/requirements-zkml.txt`)

- **Core ML:** PyTorch, `torch-geometric`, `EMD-signal`, `hmmlearn`, LightGBM, XGBoost, `scikit-learn`, `stable-baselines3`, SHAP, Optuna
- **Backend & MLOps:** FastAPI, Uvicorn, Pydantic, `google-genai`, MLflow, Prefect, Streamlit, Gradio, Docker, Kubernetes
- **zkML & Contracts (isolated):** ONNX, EZKL (optional in `zkml/requirements-zkml.txt`), Solidity `0.8.28`, Foundry

## Reproducible zkML & Game-Theory Commands

```bash
# 1. Verify exportable PyTorch models (no ONNX/EZKL install required)
python zkml/export_onnx.py --model student --hidden-dim 32 --activation relu --dry-run
python zkml/export_onnx.py --model head --activation relu --dry-run

# 2. Run quantization-drift sweep & generate plot (zkml/results/)
python zkml/benchmark_ezkl.py

# 3. Run optimistic vs. ZK break-even simulation & plot
python zkml/game_theory_sim.py

# 4. Run real EZKL export/proving (optional)
pip install -r zkml/requirements-zkml.txt
python zkml/export_onnx.py --model student --hidden-dim 32 --activation relu --output zkml/artifacts/student.onnx
python zkml/benchmark_ezkl.py --with-ezkl

# 5. Run Foundry escrow tests
cd contracts && forge test -vv
```

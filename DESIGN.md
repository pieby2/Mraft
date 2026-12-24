# MRAFT — Design Decisions & zkML Extension

## 1. Two Proof Modes & Trust Boundary

The full MRAFT model (`4,528,192` parameters: `TFT`, `Bidirectional Mamba`, `Stockformer`, `GAT`, `CrossAttentionFusion`) is **not** a practical target for direct Halo2 proving because of `torch-geometric` scatter/gather ops, sequential `Mamba` scans, and multi-head attention.

Instead, this repository exposes two explicit zkML targets in `models/prediction_head.py`:

| Mode | Input -> Output | Parameters | Trust Boundary |
| --- | --- | --- | --- |
| **`PredictionHead.forward_raw`** | `fused_rep (1, 128)` -> `(logits (1, 3), pred_return (1, 1))` | `16,772` (270x smaller) | **Trusted backbone** — proves only the decision head given an already-computed embedding. |
| **`DistilledStudentMLP`** | `features (1, 62)` -> `logits (1, 3)` | `2,115` (`H=32`) | **End-to-end** — proves the full mapping from 62 engineered features to raw `BUY/HOLD/SELL` logits. |

## 2. zkML-Friendly Changes to `PredictionHead`

`PredictionHead.forward()` is left untouched for `api/inference.py` and `train.py`. For ONNX/EZKL export:
- Added `activation` option (`"gelu" | "relu" | "poly2"`) to compare non-polynomial `GELU` lookups against `ReLU` and quadratic `x^2` (`Poly2`).
- Added `forward_raw()` returning a flat tuple `(clf_logits, pred_return)` — removing `torch.softmax`, `torch.max`, and the Python `dict` wrapper so post-processing happens off-chain.

## 3. Metrics Provenance Discrepancy (Open Item)

Two checked-in metric files in `results/` currently disagree:
- `results/summary.json`: `RELIANCE.NS`, `direction_accuracy = 0.6709`, `signal_accuracy = 0.5495`, `total_return = 0.852`, `sharpe = 0.98`, `sortino = 1.36`, `max_drawdown = -0.1089`, `trades = 142`, `model_parameters = 4528192`. Note that its keys do **not** match the schema written by current `main.py` (`test_direction_accuracy`).
- `results/test_metrics.json`: `val_loss = 0.3632`, `accuracy = 0.6198`, `direction_accuracy = 0.4824` (written by `train.py`).

Both files should be regenerated from a single pinned run before quoting backtest performance externally.

## 4. Optimistic vs. ZK Break-Even Model

`zkml/game_theory_sim.py` compares:
- **ZK-every-call:** $C_{\text{zk}} = C_{\text{prove}} + C_{\text{verify}}$
- **Optimistic commit-reveal + slashing:** $C_{\text{opt}} + p \cdot C_{\text{fraud}}$, with break-even dispute rate $p^* = (C_{\text{zk}} - C_{\text{opt}}) / C_{\text{fraud}}$ and minimum honest stake bond $B^* = g / q$.

`contracts/src/OptimisticInferenceEscrow.sol` implements the minimal commit-reveal escrow state machine with pluggable `IInferenceVerifier` (ready to accept an EZKL-generated Solidity verifier).

## 5. Known Limitations & What Still Needs Measuring

- Real EZKL proving time, peak RAM, proof size, and on-chain Solidity verifier gas require installing `zkml/requirements-zkml.txt` (`ezkl`, `onnx`, `onnxruntime`). Current `zkml/benchmark_ezkl.py` runs in pure-PyTorch quantization-drift simulation mode (`mode = quant_sim`).
- `OptimisticInferenceEscrow.sol` uses a `MockVerifier` in unit tests until a real EZKL verifier contract is generated and linked.

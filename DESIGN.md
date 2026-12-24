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

## 5. Verified End-to-End EZKL Halo2 Benchmark (`DistilledStudentMLP(62->16->3, relu)`)

Measured locally with `ezkl 23.0.5` (`zkml/run_ezkl_e2e.py`) and Foundry `solc 0.8.28` (`contracts/test/RealHalo2Verifier.t.sol`):
- **Parameters:** `1,059` (`input_visibility=private`, `param_visibility=fixed`, `output_visibility=public`)
- **Circuit size:** `logrows = 15`, `input_scale = 13`, `param_scale = 13` (calibration `max_abs_error = 0.000230`)
- **Timing:** compile `0.687s` · setup `3.143s` · prove `3.619s` · local verify `0.102s`
- **Proof size (`proof.json`):** `17,702` bytes
- **On-chain EVM verification gas (`Halo2Verifier.verifyProof`):** **`466,499` gas**

### Real Issues Hit & Documented
1. **Windows `HOME` panic in `ezkl 23.0.5`:** `ezkl.setup()` panicked in `src/execute.rs:75` (`env::var("HOME").unwrap()`) when only `USERPROFILE` was set; `run_ezkl_e2e.py` sets `HOME=USERPROFILE` automatically on Windows.
2. **Async API & positional arg change in `ezkl 23.x`:** `get_srs()` requires `await` inside an event loop, and `prove()` no longer accepts a positional `"single"` string before `srs_path`.
3. **Calibration decomposition warnings:** EZKL automatically searched past `base=16384, n=2` integer overflow errors before settling on `input_scale=13, param_scale=13`.

## 6. Known Limitations

- `OptimisticInferenceEscrow.sol` unit tests use `MockVerifier` because `OptimisticInferenceEscrow.challenge()` expects `instances[0]` to be a hashed output while `Halo2Verifier` verifies raw scaled logit instances directly. Connecting the two requires hashing/binding the proved logit instances inside the escrow adapter.

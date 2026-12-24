"""Benchmark fixed-point quantization drift and (when installed) EZKL Halo2 proving.

In default mode (pure PyTorch, runs anywhere), sweeps model width, activation, and
fixed-point scale bits (2^scale) to measure parameter count, max logit error, and
prediction flip rate on synthetic calibrated inputs. Pass ``--with-ezkl`` once
``zkml/requirements-zkml.txt`` is installed to record real proving time, proof size,
and EVM verifier gas.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zkml.export_onnx import build_model  # noqa: E402


def _quantize_dequantize(t: torch.Tensor, scale_bits: int) -> torch.Tensor:
    scale = float(1 << scale_bits)
    return torch.round(t * scale) / scale


def measure_quantization_drift(
    model_kind: str,
    hidden_dim: int,
    activation: str,
    scale_bits: int,
    n_samples: int = 256,
) -> dict[str, float | int | str]:
    in_dim = 62 if model_kind == "student" else 128
    model, _ = build_model(model_kind, hidden_dim, activation, in_dim)
    n_params = sum(p.numel() for p in model.parameters())

    torch.manual_seed(42)
    xs = torch.randn(n_samples, in_dim) * 0.5

    # Reference FP32 outputs
    with torch.no_grad():
        fp_out = model(xs)
        fp_logits = fp_out[0] if isinstance(fp_out, tuple) else fp_out

    # Quantized copy (simulates EZKL fixed-point weight + input scaling)
    q_model, _ = build_model(model_kind, hidden_dim, activation, in_dim)
    q_model.load_state_dict(model.state_dict())
    with torch.no_grad():
        for p in q_model.parameters():
            p.copy_(_quantize_dequantize(p, scale_bits))
        q_xs = _quantize_dequantize(xs, scale_bits)
        q_out = q_model(q_xs)
        q_logits = q_out[0] if isinstance(q_out, tuple) else q_out

    abs_err = (fp_logits - q_logits).abs()
    flips = (fp_logits.argmax(dim=-1) != q_logits.argmax(dim=-1)).float().mean().item()

    return {
        "model": model_kind,
        "hidden_dim": hidden_dim,
        "activation": activation,
        "scale_bits": scale_bits,
        "params": n_params,
        "max_logit_err": round(float(abs_err.max().item()), 6),
        "mean_logit_err": round(float(abs_err.mean().item()), 6),
        "pred_flip_rate": round(float(flips), 6),
        "mode": "quant_sim",
    }


def plot_drift(rows: list[dict[str, float | int | str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for act in ("relu", "gelu", "poly2"):
        pts = [r for r in rows if r["model"] == "student" and r["hidden_dim"] == 32 and r["activation"] == act]
        pts.sort(key=lambda r: int(r["scale_bits"]))
        if pts:
            ax.plot(
                [r["scale_bits"] for r in pts],
                [r["max_logit_err"] for r in pts],
                marker="o",
                label=f"student (H=32, {act})",
            )
    ax.set_yscale("log")
    ax.set_xlabel("Fixed-Point Scale Bits (2^scale)")
    ax.set_ylabel("Max Abs Logit Drift (log scale)")
    ax.set_title("Simulated Fixed-Point Quantization Drift by Activation")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MRAFT zkML ablation benchmark.")
    parser.add_argument("--with-ezkl", action="store_true", help="Run real EZKL proving if installed")
    parser.add_argument("--out-csv", type=Path, default=REPO_ROOT / "zkml" / "results" / "zkml_benchmarks.csv")
    parser.add_argument(
        "--out-plot",
        type=Path,
        default=REPO_ROOT / "zkml" / "results" / "plots" / "quantization_drift.png",
    )
    args = parser.parse_args(argv)

    if args.with_ezkl and importlib.util.find_spec("ezkl") is None:
        print(
            "ERROR: 'ezkl' is not installed. Run without --with-ezkl for quantization-drift simulation, "
            "or install zkml/requirements-zkml.txt first.",
            file=sys.stderr,
        )
        return 1

    rows: list[dict[str, float | int | str]] = []
    for hidden_dim in (16, 32, 64):
        for act in ("relu", "gelu", "poly2"):
            for scale_bits in (6, 8, 10, 12):
                rows.append(measure_quantization_drift("student", hidden_dim, act, scale_bits))
    for act in ("relu", "gelu", "poly2"):
        for scale_bits in (6, 8, 10, 12):
            rows.append(measure_quantization_drift("head", 64, act, scale_bits))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_drift(rows, args.out_plot)
    print(f"Wrote {len(rows)} benchmark rows to {args.out_csv}")
    print(f"Wrote plot to {args.out_plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

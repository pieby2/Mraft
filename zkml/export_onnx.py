"""Export MRAFT zkML target models (PredictionHead or DistilledStudentMLP) to ONNX.

Usage:
    python zkml/export_onnx.py --model student --hidden-dim 32 --activation relu --dry-run
    python zkml/export_onnx.py --model head --activation relu --output zkml/artifacts/head.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.prediction_head import DistilledStudentMLP, PredictionHead  # noqa: E402


class _PredictionHeadRawWrapper(nn.Module):
    """Wraps PredictionHead.forward_raw() so ONNX emits raw (logits, pred_return) tensors."""

    def __init__(self, head: PredictionHead):
        super().__init__()
        self.head = head

    def forward(self, fused_rep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head.forward_raw(fused_rep)


def build_model(model_kind: str, hidden_dim: int, activation: str, in_dim: int) -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(42)
    if model_kind == "head":
        head = PredictionHead(in_dim=in_dim, num_classes=3, dropout=0.0, activation=activation)
        head.eval()
        return _PredictionHeadRawWrapper(head), torch.randn(1, in_dim)
    student = DistilledStudentMLP(in_dim=in_dim, hidden_dim=hidden_dim, num_classes=3, activation=activation)
    student.eval()
    return student, torch.randn(1, in_dim)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export MRAFT zkML models to fixed-batch ONNX.")
    parser.add_argument("--model", choices=("student", "head"), default="student")
    parser.add_argument("--in-dim", type=int, default=None, help="62 for student, 128 for head by default")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Hidden width for DistilledStudentMLP")
    parser.add_argument("--activation", choices=("relu", "gelu", "poly2"), default="relu")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "zkml" / "artifacts" / "model.onnx")
    parser.add_argument("--dry-run", action="store_true", help="Verify forward pass and parameter count without ONNX")
    args = parser.parse_args(argv)

    in_dim = args.in_dim if args.in_dim is not None else (62 if args.model == "student" else 128)
    model, sample = build_model(args.model, args.hidden_dim, args.activation, in_dim)
    n_params = sum(p.numel() for p in model.parameters())

    with torch.no_grad():
        out = model(sample)
    if isinstance(out, tuple):
        out_shapes = [tuple(t.shape) for t in out]
    else:
        out_shapes = [tuple(out.shape)]

    print(f"Model: {args.model} | in_dim={in_dim} | activation={args.activation} | params={n_params}")
    print(f"Input shape: {tuple(sample.shape)} | Output shapes: {out_shapes}")

    if args.dry_run:
        return 0

    try:
        import onnx  # noqa: F401
    except ImportError:
        print(
            "ERROR: 'onnx' is not installed. Install zkML deps with:\n"
            "  pip install -r zkml/requirements-zkml.txt",
            file=sys.stderr,
        )
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_names = ["clf_logits", "pred_return"] if args.model == "head" else ["clf_logits"]
    torch.onnx.export(
        model,
        sample,
        str(args.output),
        input_names=["input"],
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported ONNX model to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

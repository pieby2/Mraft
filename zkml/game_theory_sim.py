"""Game-theoretic cost comparison: ZK-every-call vs. optimistic commit-reveal + slashing.

All cost inputs are explicit parameters (no hidden hardcoded benchmarks). Outputs a
JSON summary and a break-even dispute-probability plot under ``zkml/results/``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class EconomicParams:
    c_opt_usd: float = 0.02       # Base optimistic commit + settle gas (USD)
    c_prove_usd: float = 0.15     # Off-chain ZK proving compute cost (USD)
    c_verify_usd: float = 0.35    # On-chain ZK verification gas cost (USD)
    c_dispute_overhead_usd: float = 0.05  # Extra dispute/slashing tx gas (USD)
    cheat_gain_usd: float = 2.00  # Executor gain from serving a cheap/wrong model (USD)
    detection_prob: float = 0.25  # Probability a dishonest output is caught & challenged


def break_even_dispute_rate(params: EconomicParams) -> float:
    c_zk = params.c_prove_usd + params.c_verify_usd
    c_fraud = c_zk + params.c_dispute_overhead_usd
    if c_fraud <= 0:
        return 0.0
    return max(0.0, min(1.0, (c_zk - params.c_opt_usd) / c_fraud))


def min_honest_bond(params: EconomicParams) -> float:
    if params.detection_prob <= 0:
        raise ValueError("detection_prob must be > 0")
    return params.cheat_gain_usd / params.detection_prob


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optimistic vs. ZK inference break-even analysis.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "zkml" / "results" / "game_theory_summary.json",
    )
    parser.add_argument(
        "--out-plot",
        type=Path,
        default=REPO_ROOT / "zkml" / "results" / "plots" / "optimistic_vs_zk_breakeven.png",
    )
    args = parser.parse_args(argv)

    params = EconomicParams()
    c_zk = params.c_prove_usd + params.c_verify_usd
    c_fraud = c_zk + params.c_dispute_overhead_usd
    p_star = break_even_dispute_rate(params)
    b_star = min_honest_bond(params)

    summary = {
        "params": asdict(params),
        "c_zk_usd": round(c_zk, 4),
        "c_fraud_usd": round(c_fraud, 4),
        "break_even_dispute_rate_p_star": round(p_star, 4),
        "min_honest_bond_b_star_usd": round(b_star, 4),
        "note": "Illustrative cost parameters — replace with measured EZKL gas/compute costs from --with-ezkl.",
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    p_grid = np.linspace(0.0, 1.0, 200)
    opt_expected = params.c_opt_usd + p_grid * c_fraud
    zk_line = np.full_like(p_grid, c_zk)

    args.out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(p_grid, opt_expected, label="Optimistic expected cost (C_opt + p * C_fraud)")
    ax.plot(p_grid, zk_line, linestyle="--", label="ZK-every-call cost (C_prove + C_verify)")
    ax.axvline(p_star, color="gray", linestyle=":", label=f"Break-even p* = {p_star:.2%}")
    ax.set_xlabel("Dispute Probability p")
    ax.set_ylabel("Expected Cost per Inference (USD)")
    ax.set_title("Optimistic Slashing vs. ZK-Every-Call Cost Break-Even")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_plot, dpi=160)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

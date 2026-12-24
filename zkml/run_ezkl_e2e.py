"""End-to-end EZKL Halo2 proof + Solidity verifier generator for MRAFT DistilledStudentMLP.

Runs:
  ONNX export -> gen_settings -> calibrate_settings -> compile_circuit -> get_srs ->
  setup -> gen_witness -> prove -> verify -> create_evm_verifier -> encode_evm_calldata

Outputs:
  - zkml/results/ezkl_e2e_metrics.json
  - contracts/src/MraftVerifier.sol (real Halo2 Solidity verifier)
  - zkml/artifacts/calldata.json (for Foundry on-chain verification)
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
import time
import os
from pathlib import Path

# EZKL 23.x Rust setup() reads HOME on Windows where only USERPROFILE is set by default.
if os.name == "nt" and "HOME" not in os.environ and "USERPROFILE" in os.environ:
    os.environ["HOME"] = os.environ["USERPROFILE"]

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zkml.export_onnx import build_model  # noqa: E402


async def _maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


async def _run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end EZKL proof for MRAFT student MLP.")
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--activation", choices=("relu", "poly2", "gelu"), default="relu")
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "zkml" / "artifacts")
    parser.add_argument("--out-verifier", type=Path, default=REPO_ROOT / "contracts" / "src" / "MraftVerifier.sol")
    parser.add_argument("--out-metrics", type=Path, default=REPO_ROOT / "zkml" / "results" / "ezkl_e2e_metrics.json")
    args = parser.parse_args(argv)

    import ezkl  # noqa: E402

    art = args.artifacts_dir
    art.mkdir(parents=True, exist_ok=True)
    args.out_verifier.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)

    onnx_path = str(art / "model.onnx")
    input_path = str(art / "input.json")
    settings_path = str(art / "settings.json")
    compiled_path = str(art / "model.compiled")
    pk_path = str(art / "pk.key")
    vk_path = str(art / "vk.key")
    witness_path = str(art / "witness.json")
    proof_path = str(art / "proof.json")
    abi_path = str(art / "verifier.abi.json")
    sol_path = str(args.out_verifier)

    model, sample = build_model("student", args.hidden_dim, args.activation, 62)
    n_params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        fp_logits = model(sample).squeeze(0).tolist()

    torch.onnx.export(
        model,
        sample,
        onnx_path,
        input_names=["input"],
        output_names=["clf_logits"],
        opset_version=17,
        do_constant_folding=True,
    )

    input_data = {"input_data": [sample.flatten().tolist()]}
    Path(input_path).write_text(json.dumps(input_data), encoding="utf-8")

    # Configure visibility: public output, private input, fixed params (standard zkML)
    run_args = ezkl.PyRunArgs()
    run_args.input_visibility = "private"
    run_args.param_visibility = "fixed"
    run_args.output_visibility = "public"

    t0 = time.perf_counter()
    assert await _maybe_await(ezkl.gen_settings(onnx_path, settings_path, py_run_args=run_args))
    assert await _maybe_await(ezkl.calibrate_settings(input_path, onnx_path, settings_path, "resources"))
    settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    assert await _maybe_await(ezkl.compile_circuit(onnx_path, compiled_path, settings_path))
    t_compile = time.perf_counter() - t0

    t_setup_0 = time.perf_counter()
    srs_path = str(art / "kzg.srs")
    logrows = int(settings["run_args"]["logrows"])
    await _maybe_await(ezkl.get_srs(settings_path=settings_path, srs_path=srs_path))
    assert await _maybe_await(ezkl.setup(compiled_path, vk_path, pk_path, srs_path=srs_path))
    t_setup = time.perf_counter() - t_setup_0

    t_prove_0 = time.perf_counter()
    await _maybe_await(ezkl.gen_witness(input_path, compiled_path, witness_path))
    await _maybe_await(ezkl.prove(witness_path, compiled_path, pk_path, proof_path, srs_path=srs_path))
    t_prove = time.perf_counter() - t_prove_0

    t_verify_0 = time.perf_counter()
    verified = bool(await _maybe_await(ezkl.verify(proof_path, settings_path, vk_path, srs_path=srs_path)))
    t_verify = time.perf_counter() - t_verify_0
    assert verified, "Local EZKL verification failed!"

    # Generate Solidity verifier + calldata bytes for Foundry
    await _maybe_await(ezkl.create_evm_verifier(vk_path, settings_path, sol_path, abi_path, srs_path=srs_path))
    calldata_hex = await _maybe_await(ezkl.encode_evm_calldata(proof_path))
    if isinstance(calldata_hex, (bytes, bytearray)):
        calldata_hex = "0x" + calldata_hex.hex()
    (art / "calldata.json").write_text(json.dumps({"calldata": calldata_hex}), encoding="utf-8")

    proof_obj = json.loads(Path(proof_path).read_text(encoding="utf-8"))
    proof_bytes = Path(proof_path).stat().st_size
    metrics = {
        "ezkl_version": getattr(ezkl, "__version__", "unknown"),
        "model": f"DistilledStudentMLP(62->{args.hidden_dim}->3, {args.activation})",
        "params": n_params,
        "logrows": logrows,
        "input_scale": settings["model_input_scales"],
        "param_scale": settings["model_output_scales"],
        "compile_s": round(t_compile, 3),
        "setup_s": round(t_setup, 3),
        "prove_s": round(t_prove, 3),
        "verify_s": round(t_verify, 3),
        "proof_json_bytes": proof_bytes,
        "verified": verified,
        "fp32_logits": [round(x, 6) for x in fp_logits],
        "instances": proof_obj.get("instances", []),
    }
    args.out_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_run(argv))


if __name__ == "__main__":
    raise SystemExit(main())

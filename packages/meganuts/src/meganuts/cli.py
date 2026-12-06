"""Command-line interface for `meganuts`.

Subcommands:
  meganuts info [--json]                      Print bundled header path, version & compilers
  meganuts init <dir> [--dim D]               Scaffold a dual CPU/CUDA Model (`model.cuh` + `.cpp`/`.cu`)
  meganuts build <src> [--target cpu|cuda]    Compile a model and parse `ptxas` registers/spills/SMEM
  meganuts verify <cand.npz> --ref <ref.npz>  Run the fail-closed 5-Gate posterior equivalence audit

Exit codes:
  0  Success / all equivalence gates passed
  2  CLI usage error
  3  Equivalence gate failed (`all_5_gates_pass == False`)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .compiler import compile_cpu, compile_cuda, include_dir
from .verify import evaluate_5gate_equivalence

_SCAFFOLD_MODEL = """#pragma once
// Dual CPU/CUDA `meganuts` model scaffold.
// Replace `eval_datum` and `log_prior` with your analytic likelihood and reverse-mode gradient.

#include <meganuts/meganuts.cuh>

struct CustomModel : meganuts::ModelDefaults<__DIM__, /*BlockThreads=*/128> {
    int n_data;
    const double* x;

    MEGANUTS_HD void eval_datum(
        int i,
        const double u[DIM],
        const Shared& /*sh*/,
        const Scratch* /*sc*/,
        double& ll_acc,
        double g_u_acc[DIM]
    ) const {
        double xi = MEGANUTS_LDG(x + i);
        double resid = xi - u[0];
        ll_acc += -0.5 * resid * resid;
        g_u_acc[0] += resid;
    }

    MEGANUTS_HD void log_prior(const double u[DIM], double& lp, double g_u[DIM]) const {
        lp = 0.0;
        for (int j = 0; j < DIM; ++j) {
            lp += -0.5 * u[j] * u[j];
            g_u[j] = -u[j];
        }
    }
};
"""


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        for key, val in payload.items():
            print(f"{key}: {val}")


def _cmd_info(args: argparse.Namespace) -> int:
    payload = {
        "package": "meganuts",
        "version": __version__,
        "include_dir": str(include_dir()),
        "cxx": shutil.which("c++") or shutil.which("clang++") or shutil.which("g++"),
        "nvcc": shutil.which("nvcc"),
    }
    _emit(payload, args.as_json)
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    target_dir: Path = args.target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / "model.cuh"
    model_path.write_text(_SCAFFOLD_MODEL.replace("__DIM__", str(args.dim)), encoding="utf-8")
    payload = {
        "status": "ok",
        "created": str(model_path),
        "dim": args.dim,
        "include_dir": str(include_dir()),
    }
    _emit(payload, args.as_json)
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    if args.target == "cpu":
        result = compile_cpu(args.src, out_so=args.out)
    else:
        gencodes = tuple(x.strip() for x in args.arch.split(",") if x.strip())
        result = compile_cuda(args.src, out_so=args.out, gencodes=gencodes, maxrregcount=args.maxrregcount)
    _emit(result.to_dict(), args.as_json)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    cand = np.load(args.candidate_npz)
    ref = np.load(args.ref)
    ref_flat = ref["samples_flat"] if "samples_flat" in ref else ref["chains"].reshape(-1, ref["chains"].shape[-1])
    chains = cand.get("chains", None)
    flat = cand.get("samples_flat", None)
    n_div = int(cand["n_div"]) if "n_div" in cand else 0

    report = evaluate_5gate_equivalence(
        ref_flat,
        cand_chains_3d=chains,
        cand_samples_flat=flat,
        n_divergences=n_div,
        min_ess_bulk=args.min_ess_bulk,
        min_ess_tail=args.min_ess_tail,
    )
    _emit(report, args.as_json)
    return 0 if report["all_5_gates_pass"] else 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meganuts",
        description="meganuts: persistent CUDA & C++17 megakernel NUTS sampler CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Print include directory and compiler availability")
    p_info.add_argument("--json", action="store_true", dest="as_json")
    p_info.set_defaults(handler=_cmd_info)

    p_init = sub.add_parser("init", help="Scaffold a new dual CPU/CUDA model directory")
    p_init.add_argument("target_dir", type=Path)
    p_init.add_argument("--dim", type=int, default=4)
    p_init.add_argument("--json", action="store_true", dest="as_json")
    p_init.set_defaults(handler=_cmd_init)

    p_build = sub.add_parser("build", help="Compile a CPU (.cpp) or CUDA (.cu) model with ptxas telemetry")
    p_build.add_argument("src", type=Path)
    p_build.add_argument("--target", choices=["cpu", "cuda"], default="cpu")
    p_build.add_argument("--out", type=Path, default=None)
    p_build.add_argument("--arch", default="sm_80,sm_89", help="Comma-separated CUDA SM targets")
    p_build.add_argument("--maxrregcount", type=int, default=None)
    p_build.add_argument("--json", action="store_true", dest="as_json")
    p_build.set_defaults(handler=_cmd_build)

    p_ver = sub.add_parser("verify", help="Run fail-closed 5-Gate equivalence check on posterior draws")
    p_ver.add_argument("candidate_npz", type=Path)
    p_ver.add_argument("--ref", required=True, type=Path)
    p_ver.add_argument("--min-ess-bulk", type=float, default=4000.0)
    p_ver.add_argument("--min-ess-tail", type=float, default=2000.0)
    p_ver.add_argument("--json", action="store_true", dest="as_json")
    p_ver.set_defaults(handler=_cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())

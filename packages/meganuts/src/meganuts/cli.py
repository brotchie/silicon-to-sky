"""Command-line interface for `meganuts`.

Subcommands:
  meganuts info [--json]                      Print bundled header path, version & compilers
  meganuts init <dir> [--dim D]               Scaffold a dual CPU/CUDA Model (`model.cuh` + `.cpp`/`.cu`)
  meganuts build <src> [--target cpu|cuda]    Compile a model and parse `ptxas` registers/spills/SMEM
  meganuts profile [--ncu] [--sass <lib.so>]  Run NVIDIA Nsight Compute (`ncu`) PMU & SASS audit
  meganuts verify <cand.npz> --ref <ref.npz>  Run the fail-closed 5-Gate posterior equivalence audit

Exit codes:
  0  Success / all equivalence gates passed
  2  CLI usage error
  3  Equivalence gate failed (`all_5_gates_pass == False`)
  5  Missing profiler/compiler binary (`ncu`, `cuobjdump`, `nvcc`)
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
from .profiler import dump_sass, parse_ncu_details, run_ncu_profile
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
        "ncu": shutil.which("ncu") or ("/usr/local/cuda/bin/ncu" if Path("/usr/local/cuda/bin/ncu").exists() else None),
        "cuobjdump": shutil.which("cuobjdump")
        or ("/usr/local/cuda/bin/cuobjdump" if Path("/usr/local/cuda/bin/cuobjdump").exists() else None),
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
        extra = ["-lineinfo"] if args.lineinfo else None
        result = compile_cuda(
            args.src,
            out_so=args.out,
            gencodes=gencodes,
            maxrregcount=args.maxrregcount,
            extra_flags=extra,
        )
    _emit(result.to_dict(), args.as_json)
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    target_cmd = list(args.target_cmd or [])
    if target_cmd and target_cmd[0] == "--":
        target_cmd = target_cmd[1:]

    if not target_cmd and not args.sass and not args.parse_ncu_log:
        _emit(
            {
                "status": "error",
                "error": "Provide a target command (`meganuts profile --ncu -- python run.py`), `--sass <lib.so>`, or `--parse-ncu-log <file>`.",
            },
            args.as_json,
        )
        return 2

    payload: dict[str, Any] = {"status": "ok"}
    try:
        if args.sass is not None:
            payload["sass"] = dump_sass(args.sass, arch=args.sass_arch)
        if args.parse_ncu_log is not None:
            txt = Path(args.parse_ncu_log).read_text(encoding="utf-8")
            payload["kernels"] = [k.to_dict() for k in parse_ncu_details(txt)]
        if target_cmd:
            ncu_res = run_ncu_profile(
                target_cmd,
                kernel_regex=args.kernel_regex or None,
                metric_set=args.metric_set,
                clock_control=args.clock_control,
                launch_count=args.launch_count,
                import_source=not args.no_import_source,
                report_path=args.out_rep,
                include_source_csv=args.source_sass,
            )
            payload.update(ncu_res)
    except FileNotFoundError as exc:
        _emit({"status": "error", "error": str(exc)}, args.as_json)
        return 5

    _emit(payload, args.as_json)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    cand = np.load(args.candidate_npz)
    ref = np.load(args.ref)
    ref_flat = ref["samples_flat"] if "samples_flat" in ref else ref["chains"].reshape(-1, ref["chains"].shape[-1])
    chains = cand.get("chains", None)
    flat = cand.get("samples_flat", None)
    n_div = int(cand["n_div"]) if "n_div" in cand else 0
    ref_n_div = int(ref["n_div"]) if "n_div" in ref else None
    gate1_res: dict[str, Any] | None = None
    if args.gate1_json is not None:
        gate1_res = json.loads(args.gate1_json.read_text(encoding="utf-8"))

    report = evaluate_5gate_equivalence(
        ref_flat,
        cand_chains_3d=chains,
        cand_samples_flat=flat,
        n_divergences=n_div,
        ref_n_divergences=ref_n_div,
        gate1_result=gate1_res,
        require_gate1=not args.skip_gate1,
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
    p_build.add_argument("--lineinfo", action="store_true", help="Emit CUDA -lineinfo for Nsight Compute PC sampling")
    p_build.add_argument("--json", action="store_true", dest="as_json")
    p_build.set_defaults(handler=_cmd_build)

    p_prof = sub.add_parser(
        "profile",
        help="Run NVIDIA Nsight Compute (ncu) hardware PMU & cuobjdump SASS profiling",
    )
    p_prof.add_argument("--ncu", action="store_true", help="Run Nsight Compute hardware PMU profiler on target command")
    p_prof.add_argument("--kernel-regex", default="nuts_megakernel", help="Regex filter for --kernel-name ('' for all)")
    p_prof.add_argument("--set", dest="metric_set", choices=["full", "detailed", "basic"], default="full")
    p_prof.add_argument(
        "--clock-control",
        choices=["none", "base"],
        default="none",
        help="GPU clock locking ('none' required in cloud containers like Modal)",
    )
    p_prof.add_argument("--launch-count", type=int, default=1)
    p_prof.add_argument("--no-import-source", action="store_true")
    p_prof.add_argument("--source-sass", action="store_true", help="Include per-instruction SASS CSV counters")
    p_prof.add_argument("--out-rep", type=Path, default=None, help="Optional path to save .ncu-rep report")
    p_prof.add_argument("--sass", type=Path, default=None, help="Optional .so/.cubin to disassemble with cuobjdump")
    p_prof.add_argument("--sass-arch", default=None, help="Optional SM arch filter for cuobjdump (e.g. sm_80)")
    p_prof.add_argument("--parse-ncu-log", type=Path, default=None, help="Offline parse an `ncu --page details` log")
    p_prof.add_argument("--json", action="store_true", dest="as_json")
    p_prof.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Command after `--`, e.g. `-- python3 run.py`")
    p_prof.set_defaults(handler=_cmd_profile)

    p_ver = sub.add_parser("verify", help="Run fail-closed 5-Gate equivalence check on posterior draws")
    p_ver.add_argument("candidate_npz", type=Path)
    p_ver.add_argument("--ref", required=True, type=Path)
    p_ver.add_argument("--gate1-json", type=Path, default=None, help="JSON file from `check_gate1_pointwise`")
    p_ver.add_argument(
        "--skip-gate1",
        action="store_true",
        help="Explicitly skip Gate 1 (only when reference and candidate share the exact same likelihood)",
    )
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

"""NVIDIA Nsight Compute (`ncu`) hardware PMU profiler & `cuobjdump` SASS instruction-mix analyzer.

Designed for both bare-metal workstations and cloud GPU containers (e.g., Modal A100/H100/L4, where
`--clock-control none` unlocks full hardware PMU counters under `RmProfilingAdminOnly: 0` without
requiring host NVML clock-lock privileges).
"""

from __future__ import annotations

import collections
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class NcuOptimizationAdvice:
    section: str
    est_speedup_pct: float
    is_local_estimate: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NcuKernelProfile:
    kernel_name: str = ""
    grid_size: str = ""
    block_size_str: str = ""
    duration_ms: float = 0.0
    memory_throughput_pct: float = 0.0
    dram_throughput_pct: float = 0.0
    l1_tex_throughput_pct: float = 0.0
    l2_throughput_pct: float = 0.0
    compute_sm_throughput_pct: float = 0.0
    memory_bandwidth_gbps: float = 0.0
    l1_hit_rate_pct: float = 0.0
    l2_hit_rate_pct: float = 0.0
    executed_ipc_active: float = 0.0
    sm_busy_pct: float = 0.0
    registers_per_thread: int = 0
    static_smem_kb: float = 0.0
    theoretical_occupancy_pct: float = 0.0
    achieved_occupancy_pct: float = 0.0
    active_warps_per_scheduler: float = 0.0
    eligible_warps_per_scheduler: float = 0.0
    no_eligible_warp_pct: float = 0.0
    warp_cycles_per_issued_inst: float = 0.0
    branch_efficiency_pct: float = 0.0
    raw_metrics: dict[str, float | str] = field(default_factory=dict)
    advisories: list[NcuOptimizationAdvice] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["advisories"] = [a.to_dict() for a in self.advisories]
        return d


_RE_KERNEL_HDR = re.compile(
    r"^\s{2}(.+?)\s+\((\d+,\s*\d+,\s*\d+)\)x\((\d+,\s*\d+,\s*\d+)\),\s+Context\s+\d+",
)
_RE_SECTION = re.compile(r"^\s{4}Section:\s+(.+?)\s*$")
_RE_METRIC_ROW = re.compile(
    r"^\s{4}([A-Za-z0-9#./()_% -]+?)\s{2,}(?:([A-Za-z0-9/%_.-]+)\s{2,})?([0-9.,]+|[A-Za-z0-9_]+)\s*$"
)
_RE_OPT_SPEEDUP = re.compile(r"^\s{4}OPT\s+Est\.\s+(Local\s+)?Speedup:\s+([0-9.]+)%")
_RE_SASS_OP = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z0-9_.]+)")

_METRIC_FIELD_MAP: dict[str, str] = {
    "Duration": "duration_ms",
    "Memory Throughput|%": "memory_throughput_pct",
    "Memory Throughput|Gbyte/second": "memory_bandwidth_gbps",
    "DRAM Throughput": "dram_throughput_pct",
    "L1/TEX Cache Throughput": "l1_tex_throughput_pct",
    "L2 Cache Throughput": "l2_throughput_pct",
    "Compute (SM) Throughput": "compute_sm_throughput_pct",
    "L1/TEX Hit Rate": "l1_hit_rate_pct",
    "L2 Hit Rate": "l2_hit_rate_pct",
    "Executed Ipc Active": "executed_ipc_active",
    "SM Busy": "sm_busy_pct",
    "Registers Per Thread": "registers_per_thread",
    "Static Shared Memory Per Block": "static_smem_kb",
    "Theoretical Occupancy": "theoretical_occupancy_pct",
    "Achieved Occupancy": "achieved_occupancy_pct",
    "Active Warps Per Scheduler": "active_warps_per_scheduler",
    "Eligible Warps Per Scheduler": "eligible_warps_per_scheduler",
    "No Eligible": "no_eligible_warp_pct",
    "Warp Cycles Per Issued Instruction": "warp_cycles_per_issued_inst",
    "Branch Efficiency": "branch_efficiency_pct",
}


def _parse_num(val: str) -> float | str:
    clean = val.replace(",", "").strip()
    try:
        return float(clean)
    except ValueError:
        return clean


def parse_ncu_details(text: str) -> list[NcuKernelProfile]:
    """Parse `ncu --page details` output into structured `NcuKernelProfile` records."""
    profiles: list[NcuKernelProfile] = []
    cur: NcuKernelProfile | None = None
    cur_section = ""
    lines = text.splitlines()
    i = 0

    while i < len(lines):
        line = lines[i]
        m_kh = _RE_KERNEL_HDR.match(line)
        if m_kh:
            cur = NcuKernelProfile(
                kernel_name=m_kh.group(1).strip(),
                grid_size=m_kh.group(2).strip(),
                block_size_str=m_kh.group(3).strip(),
            )
            profiles.append(cur)
            cur_section = ""
            i += 1
            continue

        if cur is None:
            i += 1
            continue

        m_sec = _RE_SECTION.match(line)
        if m_sec:
            cur_section = m_sec.group(1).strip()
            i += 1
            continue

        m_opt = _RE_OPT_SPEEDUP.match(line)
        if m_opt:
            is_local = bool(m_opt.group(1))
            pct = float(m_opt.group(2))
            msg_parts: list[str] = []
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.startswith("          ") and not nxt.strip().startswith("-----"):
                    msg_parts.append(nxt.strip())
                    i += 1
                else:
                    break
            cur.advisories.append(
                NcuOptimizationAdvice(
                    section=cur_section,
                    est_speedup_pct=pct,
                    is_local_estimate=is_local,
                    message=" ".join(msg_parts),
                )
            )
            continue

        stripped = line.strip()
        if stripped and not stripped.startswith("---") and not stripped.startswith("Metric Name"):
            m_row = _RE_METRIC_ROW.match(line)
            if m_row:
                m_name = m_row.group(1).strip()
                m_unit = (m_row.group(2) or "").strip()
                m_val = _parse_num(m_row.group(3))
                key_with_unit = f"{m_name}|{m_unit}" if m_unit else m_name
                cur.raw_metrics[key_with_unit] = m_val

                attr = _METRIC_FIELD_MAP.get(key_with_unit) or _METRIC_FIELD_MAP.get(m_name)
                if attr and isinstance(m_val, float):
                    if attr == "registers_per_thread":
                        setattr(cur, attr, int(round(m_val)))
                    else:
                        setattr(cur, attr, m_val)
        i += 1

    for p in profiles:
        p.advisories.sort(key=lambda a: a.est_speedup_pct, reverse=True)
    return profiles


def parse_sass_instruction_mix(sass_text: str) -> dict[str, Any]:
    """Summarize SASS opcode families and top instructions from `cuobjdump --dump-sass` output."""
    families: collections.Counter[str] = collections.Counter()
    opcodes: collections.Counter[str] = collections.Counter()
    total = 0

    for line in sass_text.splitlines():
        m = _RE_SASS_OP.match(line)
        if m:
            op = m.group(1)
            base = op.split(".")[0]
            opcodes[op] += 1
            families[base] += 1
            total += 1

    return {
        "total_instructions": total,
        "families": dict(families.most_common()),
        "top_opcodes": dict(opcodes.most_common(30)),
        "highlights": {
            "dmma_tensor_core": families.get("DMMA", 0),
            "dfma_fp64": families.get("DFMA", 0),
            "ffma_fp32": families.get("FFMA", 0),
            "imad_int": families.get("IMAD", 0),
            "ldg_global_load": families.get("LDG", 0),
            "stg_global_store": families.get("STG", 0),
            "lds_shared_load": families.get("LDS", 0),
            "sts_shared_store": families.get("STS", 0),
            "ldl_local_spill_load": families.get("LDL", 0),
            "stl_local_spill_store": families.get("STL", 0),
            "mufu_transcendental": families.get("MUFU", 0),
        },
    }


def dump_sass(so_path: str | Path, arch: str | None = None) -> dict[str, Any]:
    """Run `cuobjdump --dump-sass` on a compiled `.so`/`.cubin` and return instruction-mix stats."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not Path(cuobjdump).exists():
        raise FileNotFoundError("`cuobjdump` not found on PATH or /usr/local/cuda/bin/cuobjdump")
    cmd = [cuobjdump, "--dump-sass"]
    if arch:
        cmd.extend(["-arch", arch])
    cmd.append(str(Path(so_path).resolve()))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    mix = parse_sass_instruction_mix(proc.stdout)
    mix["so_path"] = str(Path(so_path).resolve())
    return mix


def run_ncu_profile(
    target_cmd: list[str],
    *,
    kernel_regex: str | None = "nuts_megakernel",
    metric_set: str = "full",
    clock_control: str = "none",
    launch_count: int = 1,
    import_source: bool = True,
    report_path: str | Path | None = None,
    include_source_csv: bool = False,
    timeout_sec: int = 300,
) -> dict[str, Any]:
    """Execute NVIDIA Nsight Compute (`ncu`) on `target_cmd` and return parsed hardware PMU telemetry.

    Defaults to `clock_control='none'` so hardware PMU replay succeeds inside cloud GPU containers
    (e.g., Modal A100/H100/L4) where guest containers cannot lock host NVML boost clocks.
    """
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    if not Path(ncu_bin).exists():
        raise FileNotFoundError("NVIDIA Nsight Compute (`ncu`) not found on PATH or /usr/local/cuda/bin/ncu")
    if not target_cmd:
        raise ValueError("`target_cmd` must be a non-empty command list (e.g., ['python3', 'run_kernel.py'])")

    with tempfile.TemporaryDirectory(prefix="meganuts_ncu_") as tmpdir:
        if report_path is not None:
            rep_base = Path(report_path).resolve()
            if rep_base.suffix == ".ncu-rep":
                rep_base = rep_base.with_suffix("")
            rep_base.parent.mkdir(parents=True, exist_ok=True)
        else:
            rep_base = Path(tmpdir) / "capture"

        cmd = [
            ncu_bin,
            "--clock-control",
            clock_control,
            "--target-processes",
            "all",
            "--launch-count",
            str(int(launch_count)),
            "--set",
            metric_set,
        ]
        if kernel_regex:
            cmd.extend(["--kernel-name", f"regex:{kernel_regex}"])
        if import_source:
            cmd.extend(["--import-source", "yes"])
        cmd.extend(["-o", str(rep_base), *target_cmd])

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        rep_file = rep_base.with_suffix(".ncu-rep")
        capture_log = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if proc.returncode != 0 or not rep_file.exists():
            raise RuntimeError(f"`ncu` capture failed (rc={proc.returncode}):\n{capture_log}")

        det_proc = subprocess.run(
            [ncu_bin, "-i", str(rep_file), "--page", "details"],
            capture_output=True,
            text=True,
            check=True,
        )
        details_text = det_proc.stdout or ""
        kernels = [k.to_dict() for k in parse_ncu_details(details_text)]

        out: dict[str, Any] = {
            "status": "ok",
            "ncu_command": cmd,
            "report_file": str(rep_file) if report_path is not None else None,
            "kernels": kernels,
        }
        if include_source_csv:
            src_proc = subprocess.run(
                [ncu_bin, "-i", str(rep_file), "--page", "source", "--print-source", "sass", "--csv"],
                capture_output=True,
                text=True,
                check=True,
            )
            out["source_sass_csv"] = src_proc.stdout or ""
        return out

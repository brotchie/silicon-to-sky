"""On-demand C++17 CPU & CUDA NVCC compiler wrappers + structured `ptxas` register/spill parser."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def include_dir() -> Path:
    """Return the absolute path containing `meganuts/*.cuh` and `meganuts/*.hpp` headers."""
    p = Path(__file__).resolve().parent / "include"
    if not (p / "meganuts" / "meganuts.cuh").exists():
        raise FileNotFoundError(f"meganuts headers not found under {p}")
    return p


@dataclass
class PtxasKernelInfo:
    entry_name: str
    arch: str = ""
    registers: int = 0
    stack_bytes: int = 0
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    smem_bytes: int = 0
    cmem0_bytes: int = 0

    def max_blocks_per_sm(self, block_threads: int = 256, sm_regs: int = 65536, sm_smem: int = 167936) -> int:
        if self.registers <= 0:
            return 0
        # NVIDIA Ampere/Ada/Hopper allocates registers in granularities of 256 per warp (32 thr)
        reg_per_block = self.registers * block_threads
        by_regs = sm_regs // max(reg_per_block, 1)
        by_smem = sm_smem // max(self.smem_bytes, 1) if self.smem_bytes > 0 else 32
        return int(min(by_regs, by_smem, 32))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BuildResult:
    so_path: Path
    build_sec: float
    command: list[str]
    log: str
    kernels: list[PtxasKernelInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "so_path": str(self.so_path),
            "build_sec": round(self.build_sec, 3),
            "command": self.command,
            "kernels": [k.to_dict() for k in self.kernels],
        }


_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_RE_REGS = re.compile(
    r"Used (\d+) registers(?:,\s*(\d+) bytes cumulative stack size)?(?:,\s*(\d+) bytes smem)?(?:,\s*(\d+) bytes cmem\[0\])?"
)
_RE_SPILL = re.compile(r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads")


def parse_ptxas_log(log: str) -> list[PtxasKernelInfo]:
    """Parse `nvcc --ptxas-options=-v` stderr/stdout into per-kernel register/spill records."""
    kernels: list[PtxasKernelInfo] = []
    cur: PtxasKernelInfo | None = None
    for line in log.splitlines():
        m_e = _RE_ENTRY.search(line)
        if m_e:
            cur = PtxasKernelInfo(entry_name=m_e.group(1), arch=m_e.group(2))
            kernels.append(cur)
            continue
        if cur is None:
            continue
        m_r = _RE_REGS.search(line)
        if m_r:
            cur.registers = int(m_r.group(1))
            if m_r.group(2):
                cur.stack_bytes = max(cur.stack_bytes, int(m_r.group(2)))
            if m_r.group(3):
                cur.smem_bytes = int(m_r.group(3))
            if m_r.group(4):
                cur.cmem0_bytes = int(m_r.group(4))
            continue
        m_s = _RE_SPILL.search(line)
        if m_s:
            # Sum inner noinline device-function spills belonging to this entry
            cur.stack_bytes = max(cur.stack_bytes, int(m_s.group(1)))
            cur.spill_stores_bytes += int(m_s.group(2))
            cur.spill_loads_bytes += int(m_s.group(3))
    return kernels


def _find_cxx_compiler() -> str:
    for cand in (os.environ.get("CXX"), "c++", "clang++", "g++"):
        if cand and shutil.which(cand):
            return cand
    raise RuntimeError("No C++17 compiler found on PATH (tried $CXX, c++, clang++, g++)")


def compile_cpu(
    src_path: str | Path,
    out_so: str | Path | None = None,
    extra_include_dirs: list[str | Path] | None = None,
    extra_flags: list[str] | None = None,
    opt_level: str = "-O3",
) -> BuildResult:
    """Compile a C++17 CPU mirror shared library linking `meganuts` headers."""
    src = Path(src_path).resolve()
    so = Path(out_so).resolve() if out_so is not None else src.with_suffix(".so")
    cxx = _find_cxx_compiler()
    cmd = [cxx, opt_level, "-std=c++17", "-pthread", "-shared", "-fPIC", f"-I{include_dir()}"]
    for inc in extra_include_dirs or []:
        cmd.append(f"-I{Path(inc).resolve()}")
    if extra_flags:
        cmd.extend(extra_flags)
    cmd.extend([str(src), "-o", str(so)])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    log = (proc.stderr or "") + (proc.stdout or "")
    if proc.returncode != 0:
        raise RuntimeError(f"C++ build failed (rc={proc.returncode}):\n{log}")
    return BuildResult(so_path=so, build_sec=dt, command=cmd, log=log)


def compile_cuda(
    src_path: str | Path,
    out_so: str | Path | None = None,
    gencodes: tuple[str, ...] = ("sm_80", "sm_89"),
    maxrregcount: int | None = None,
    extra_include_dirs: list[str | Path] | None = None,
    extra_flags: list[str] | None = None,
) -> BuildResult:
    """Compile a CUDA `.cu` megakernel with `nvcc --ptxas-options=-v` and parse registers/spills."""
    if not shutil.which("nvcc"):
        raise RuntimeError("`nvcc` not found on PATH. Install CUDA toolkit or run on a CUDA container.")
    src = Path(src_path).resolve()
    so = Path(out_so).resolve() if out_so is not None else src.with_suffix(".so")
    cmd = [
        "nvcc",
        "-O3",
        "-std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "--ptxas-options=-v",
        f"-I{include_dir()}",
    ]
    if maxrregcount is not None:
        cmd.append(f"-maxrregcount={int(maxrregcount)}")
    for sm in gencodes:
        num = sm.replace("sm_", "")
        cmd.extend(["-gencode", f"arch=compute_{num},code={sm}"])
    for inc in extra_include_dirs or []:
        cmd.append(f"-I{Path(inc).resolve()}")
    if extra_flags:
        cmd.extend(extra_flags)
    cmd.extend([str(src), "-o", str(so)])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    log = (proc.stderr or "") + (proc.stdout or "")
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc build failed (rc={proc.returncode}):\n{log}")
    return BuildResult(so_path=so, build_sec=dt, command=cmd, log=log, kernels=parse_ptxas_log(log))

import ctypes
import importlib.metadata as md
import os
import platform
import subprocess
import sys

from evalforge.schema import CodeInfo, EnvInfo

PACKAGES = [
    "pydantic",
    "typer",
    "pyyaml",
    "numpy",
    "ranx",
    "pytrec-eval-terrier",
    "rank-bm25",
    "sentence-transformers",
    "datasets",
]


def _ram_gb() -> float:
    try:
        if sys.platform == "win32":

            class MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = MemStatus()
            st.dwLength = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[unused-ignore,attr-defined]
            return float(round(st.ullTotalPhys / 1024**3, 1))
        return float(round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1))
    except (OSError, ValueError, AttributeError):
        return 0.0


def collect_env() -> EnvInfo:
    pkgs: dict[str, str] = {}
    for p in PACKAGES:
        try:
            pkgs[p] = md.version(p)
        except md.PackageNotFoundError:
            pkgs[p] = "not installed"
    return EnvInfo(
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        ram_gb=_ram_gb(),
        packages=pkgs,
    )


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, timeout=30
    ).stdout.strip()


def collect_code() -> CodeInfo:
    try:
        return CodeInfo(commit=_git("rev-parse", "HEAD"), dirty=bool(_git("status", "--porcelain")))
    except (OSError, subprocess.SubprocessError):
        return CodeInfo(commit="unknown", dirty=True)

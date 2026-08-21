"""Build the native quantcore library.

    python cpp/build.py            # build
    python cpp/build.py --check    # report what a build would use
    python cpp/build.py --clean    # remove build artefacts

Optional: without it the app falls back to NumPy kernels and says so in the UI.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "quantfolio" / "_native"

#: One translation unit per feature; internal/ is header-only.
SOURCES = ["build_info.cpp", "stats.cpp", "timeseries.cpp", "factor.cpp",
           "frontier.cpp"]

IS_WINDOWS = os.name == "nt"
IS_MACOS = sys.platform == "darwin"
PY_BITS = struct.calcsize("P") * 8

if IS_WINDOWS:
    LIB_NAME = "quantcore.dll"
elif IS_MACOS:
    LIB_NAME = "libquantcore.dylib"
else:
    LIB_NAME = "libquantcore.so"


@dataclass
class Toolchain:
    name: str
    kind: str                      # "msvc" | "unix"
    executable: str
    bits: int | None = None
    env: dict[str, str] = field(default_factory=dict)
    note: str = ""

    def describe(self) -> str:
        bits = f"{self.bits}-bit" if self.bits else "unknown arch"
        extra = f" -- {self.note}" if self.note else ""
        return f"{self.name} [{bits}] at {self.executable}{extra}"


def _run(cmd, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kw)


def _sources() -> list[str]:
    return [str(HERE / name) for name in SOURCES]


# --------------------------------------------------------------------------- #
# Toolchain discovery
# --------------------------------------------------------------------------- #

def _gnu_target_bits(exe: str) -> int | None:
    proc = _run([exe, "-dumpmachine"])
    if proc.returncode != 0:
        return None
    triple = proc.stdout.strip().lower()
    if any(t in triple for t in ("x86_64", "amd64", "aarch64", "arm64")):
        return 64
    if any(t in triple for t in ("i686", "i386", "mingw32")):
        return 32
    return None


def _find_msvc() -> Toolchain | None:
    if not IS_WINDOWS:
        return None
    if shutil.which("cl"):
        return Toolchain("MSVC", "msvc", "cl", PY_BITS,
                         note="using the active Developer Command Prompt")

    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) \
        / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return None

    proc = _run([str(vswhere), "-latest", "-products", "*", "-requires",
                 "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                 "-property", "installationPath"])
    install = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not install:
        return None

    vcvars = Path(install[0]) / "VC" / "Auxiliary" / "Build" / "vcvarsall.bat"
    if not vcvars.exists():
        return None

    # cl.exe can't find its own headers without the environment vcvarsall sets,
    # so run it once and diff the result.
    arch = "x64" if PY_BITS == 64 else "x86"
    dump = _run(["cmd", "/c", f'"{vcvars}" {arch} >nul && set'])
    if dump.returncode != 0:
        return None

    env = dict(os.environ)
    for line in dump.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            env[key] = value

    return Toolchain("MSVC", "msvc", "cl", PY_BITS, env,
                     note=f"via vcvarsall.bat {arch}")


def _find_unix_compilers() -> list[Toolchain]:
    found = []
    for exe, label in (("clang++", "clang"), ("g++", "gcc")):
        if shutil.which(exe):
            found.append(Toolchain(label, "unix", exe, _gnu_target_bits(exe)))
    return found


def discover() -> tuple[list[Toolchain], list[str]]:
    """Return (usable toolchains, reasons the others were rejected)."""
    candidates = []
    msvc = _find_msvc()
    if msvc:
        candidates.append(msvc)
    candidates.extend(_find_unix_compilers())

    usable, rejected = [], []
    for tc in candidates:
        # A 32-bit toolchain against 64-bit CPython produces a library that
        # fails to load with a confusing error; refuse it up front instead.
        if tc.bits is not None and tc.bits != PY_BITS:
            rejected.append(f"{tc.name} at {tc.executable} targets {tc.bits}-bit "
                            f"but this Python is {PY_BITS}-bit")
            continue
        usable.append(tc)
    return usable, rejected


# --------------------------------------------------------------------------- #
# Compilation
# --------------------------------------------------------------------------- #

def _msvc_command(out_path: Path, obj_dir: Path) -> list[str]:
    # /fp:precise, not /fp:fast. The kernels emit NaN deliberately
    # (qc_rolling_std's prologue) and branch on std::isfinite; fast float
    # models license the compiler to assume neither exists.
    return ["cl", "/nologo", "/LD", "/EHsc", "/std:c++17", "/O2", "/fp:precise",
            "/GS-", "/W4", "/DNDEBUG", f"/I{HERE}", f"/Fo:{obj_dir}\\",
            f"/Fe:{out_path}", *_sources(), "/link", "/DLL"]


def _unix_command(tc: Toolchain, out_path: Path) -> list[str]:
    # NOT -ffast-math. It implies -ffinite-math-only, under which the
    # compiler may assume NaN/Inf never occur -- and these kernels write NaN
    # on purpose and guard on std::isfinite in four places. GCC also links
    # crtfastmath.o for it, which sets FTZ/DAZ process-wide at load time, so a
    # -ffast-math shared library would silently change NumPy's denormal
    # handling in the same interpreter. -fno-math-errno is the safe part.
    cmd = [tc.executable, "-shared", "-std=c++17", "-O3", "-DNDEBUG",
           "-fno-math-errno", "-fPIC", "-fvisibility=hidden",
           "-Wall", "-Wextra",
           f"-I{HERE}", *_sources(), "-o", str(out_path)]
    if not IS_MACOS:
        cmd.append("-pthread")
    if IS_WINDOWS:
        # Keep the DLL free of libstdc++/libgcc runtime dependencies.
        cmd += ["-static-libgcc", "-static-libstdc++", "-static"]
    return cmd


def build(verbose: bool = True) -> Path | None:
    usable, rejected = discover()

    if verbose:
        print(f"Python      : {platform.python_version()} ({PY_BITS}-bit, "
              f"{sysconfig.get_platform()})")
        print(f"Sources     : {', '.join(SOURCES)}")
        print(f"Destination : {OUT_DIR / LIB_NAME}")
        for reason in rejected:
            print(f"  skipped   : {reason}")

    if not usable:
        print("\nNo usable C++ toolchain found.", file=sys.stderr)
        print("The dashboard runs on its NumPy kernels regardless -- the "
              "Monte-Carlo and optimiser paths are just slower.\n"
              "To build the native core, install one of:\n"
              "  * Visual Studio Build Tools (C++ workload)  -- Windows\n"
              "  * a 64-bit MinGW-w64 g++ (w64devkit, MSYS2)\n"
              "  * clang++", file=sys.stderr)
        return None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / LIB_NAME

    for tc in usable:
        if verbose:
            print(f"\nBuilding with {tc.describe()}")
        with tempfile.TemporaryDirectory() as tmp:
            obj_dir = Path(tmp)
            if tc.kind == "msvc":
                cmd, env, cwd = _msvc_command(out_path, obj_dir), tc.env or None, str(obj_dir)
            else:
                cmd, env, cwd = _unix_command(tc, out_path), None, None
            proc = _run(cmd, env=env, cwd=cwd)

        if proc.returncode == 0 and out_path.exists():
            for junk in (out_path.with_suffix(".lib"), out_path.with_suffix(".exp")):
                junk.unlink(missing_ok=True)
            if verbose:
                print(f"OK -> {out_path}")
                _smoke_test(out_path)
            return out_path

        if verbose:
            error = (proc.stdout + proc.stderr).strip()
            print(f"  failed ({tc.name}):")
            print("\n".join("    " + line for line in error.splitlines()[:40]))

    print("\nAll candidate toolchains failed. Falling back to NumPy kernels.",
          file=sys.stderr)
    return None


def _smoke_test(lib_path: Path) -> None:
    """Load the fresh library and call into it, so a bad build fails here."""
    import ctypes

    lib = ctypes.CDLL(str(lib_path))
    lib.qc_version.restype = ctypes.c_char_p
    lib.qc_thread_count.restype = ctypes.c_int
    print(f"     {lib.qc_version().decode()}")
    print(f"     worker threads available: {lib.qc_thread_count()}")


def clean() -> None:
    removed = 0
    if OUT_DIR.exists():
        for path in OUT_DIR.iterdir():
            if path.suffix in {".dll", ".so", ".dylib", ".lib", ".exp", ".pdb", ".obj"}:
                path.unlink()
                removed += 1
    print(f"Removed {removed} artefact(s) from {OUT_DIR}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="report the detected toolchain without building")
    parser.add_argument("--clean", action="store_true",
                        help="remove built artefacts")
    args = parser.parse_args()

    if args.clean:
        clean()
        return 0

    if args.check:
        usable, rejected = discover()
        print(f"Python {platform.python_version()} ({PY_BITS}-bit)")
        for reason in rejected:
            print(f"  unusable : {reason}")
        for tc in usable:
            print(f"  usable   : {tc.describe()}")
        if not usable:
            print("  usable   : none -- the app will use its NumPy fallback")
        return 0

    return 0 if build() else 1


if __name__ == "__main__":
    raise SystemExit(main())

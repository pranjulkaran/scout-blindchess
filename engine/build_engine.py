"""
@file engine/build_engine.py
@brief Automated platform compilation pipeline manager targeting workspace root with atomic replacement.
"""

import sys
import sysconfig
import subprocess
import os
from pathlib import Path

# Anchor paths relative to this script's directory (engine/) and root (..)
ENGINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = ENGINE_DIR.parent
SRC_DIR = ENGINE_DIR / "src"

# Extract pybind11 internal header path structures
pybind_inc = sysconfig.get_path('purelib') + "/pybind11/include"
try:
    import pybind11  # type: ignore
    pybind_inc = pybind11.get_include()
except ImportError:
    pass

python_inc = sysconfig.get_path('include')

if os.name == 'nt':
    python_libs = os.path.join(sys.base_prefix, 'libs')
    py_lib_name = f"python{sys.version_info.major}{sys.version_info.minor}"
    target_filename = "pomdp64_engine.pyd"
else:
    python_libs = sysconfig.get_config_var('LIBDIR')
    py_lib_name = f"python{sys.version_info.major}.{sys.version_info.minor}"
    target_filename = "pomdp64_engine.so"

# Verify required C++ source files
src_pomdp = SRC_DIR / "pomdp64.cpp"
src_bindings = SRC_DIR / "bindings.cpp"
required_files = [src_pomdp, src_bindings]
missing = [str(f) for f in required_files if not f.exists()]
if missing:
    print(f"[ERROR] Missing source files: {missing}")
    sys.exit(1)

# Destination target placed directly in the repository root
output_path = ROOT_DIR / target_filename

# Remove the existing library file if present to avoid "Text file busy"
if output_path.exists():
    try:
        output_path.unlink()
        print(f"[INFO] Existing {target_filename} removed from root for clean replacement.")
    except OSError as e:
        print(f"[WARNING] Could not unlink existing {target_filename}: {e}")

link_args = ["-O3", "-shared", "-std=c++20", "-march=native", "-fPIC"]

if os.name == 'nt':
    link_args.extend([
        "-static-libgcc", "-static-libstdc++", 
        "-Wl,-Bstatic", "-lstdc++", "-lpthread", 
        "-Wl,-Bdynamic"
    ])

cmd = [
    "g++", *link_args,
    f"-I{pybind_inc}",
    f"-I{python_inc}",
    f"-I{SRC_DIR}",
    str(src_pomdp),
    str(src_bindings),
    "-o", str(output_path),
    f"-L{python_libs}",
    f"-l{py_lib_name}",
    "-Wl,--allow-shlib-undefined"
]

print("Executing Layer 2 Pipeline Compilation...")
print(f"Target Destination: {output_path}")
print(f"Command: {' '.join(cmd)}\n")

result = subprocess.run(cmd, capture_output=True, text=True)

if result.returncode == 0:
    print(f"[SUCCESS] {target_filename} compiled and updated at {output_path}")
else:
    print("[FAILED] Compilation error encountered:")
    print(result.stderr)
    sys.exit(1)
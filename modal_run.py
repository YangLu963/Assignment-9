"""
modal_run.py

Compiles and runs:
  1. deepseek_moe.cu      (original cuBLAS)
  2. deepseek_moe_tk.cu   (ThunderKittens Level-05)
  3. test_enhanced.cu     (enhanced tests with 3 output tables)

Usage:
    modal run modal_run.py

Files needed in the same directory:
    modal_run.py
    deepseek_moe.cu
    deepseek_moe_tk.cu
    test_enhanced.cu
"""

import modal
import os

app = modal.App("deepseek-moe-tk")

image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install(
        "git",
        "libopenmpi-dev",
        "openmpi-bin",
    )
    .run_commands(
        "apt-get install -y --allow-change-held-packages libnccl-dev libnccl2",
        "git clone https://github.com/HazyResearch/ThunderKittens.git /ThunderKittens",
    )
)

def read_file(path: str) -> str:
    with open(path, "r") as f:
        return f.read()

@app.function(
    image=image,
    gpu="B200:2",
    timeout=600,
)
def run_benchmark(original_cu: str, tk_cu: str, enhanced_cu: str):
    import subprocess
    import os

    os.makedirs("/workspace", exist_ok=True)
    with open("/workspace/deepseek_moe.cu", "w") as f:
        f.write(original_cu)
    with open("/workspace/deepseek_moe_tk.cu", "w") as f:
        f.write(tk_cu)
    with open("/workspace/test_enhanced.cu", "w") as f:
        f.write(enhanced_cu)

    def run(cmd, cwd="/workspace"):
        print(f"\n$ {cmd}")
        result = subprocess.run(
            cmd, shell=True, cwd=cwd,
            capture_output=True, text=True
        )
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        if result.returncode != 0:
            raise RuntimeError(
                f"Command failed: {cmd}\n"
                f"STDERR: {result.stderr}"
            )
        return result.stdout

    # shared compile flags
    MPI_INC  = "-I/usr/lib/x86_64-linux-gnu/openmpi/include"
    MPI_LIB  = "-L/usr/lib/x86_64-linux-gnu/openmpi/lib"
    RPATH    = "-Xlinker -rpath,/usr/local/cuda/lib64"
    BASE     = (
        f"-std=c++20 "
        f"--extended-lambda "
        f"--expt-relaxed-constexpr "
        f"-lcublas -lnccl -lmpi -lcuda "
        f"-I/usr/local/cuda/include "
        f"{MPI_INC} {MPI_LIB} {RPATH}"
    )
    TK_FLAGS = (
        f"-O2 "
        f"-gencode arch=compute_100a,code=sm_100a "
        f"-DKITTENS_BLACKWELL "
        f"-I/ThunderKittens/include "
    )

    # ── Compile original (cuBLAS) ─────────────────────────────────────────────
    print("=" * 60)
    print("Compiling original deepseek_moe.cu ...")
    print("=" * 60)
    run(f"nvcc -O2 -arch=sm_90a deepseek_moe.cu {BASE} -o deepseek_moe")
    print("Compile OK.")

    # ── Compile TK version ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Compiling deepseek_moe_tk.cu (TK Level-05) ...")
    print("=" * 60)
    run(f"nvcc {TK_FLAGS} deepseek_moe_tk.cu {BASE} -o deepseek_moe_tk")
    print("Compile OK.")

    # ── Compile enhanced test ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Compiling test_enhanced.cu ...")
    print("=" * 60)
    run(f"nvcc {TK_FLAGS} test_enhanced.cu {BASE} -o test_enhanced")
    print("Compile OK.")

    # ── Run original (cuBLAS) ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Running original (cuBLAS) ...")
    print("=" * 60)
    run("mpirun --allow-run-as-root -np 2 ./deepseek_moe")

    # ── Run TK version ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Running TK Level-05 (TMA + WMMA) ...")
    print("=" * 60)
    run("mpirun --allow-run-as-root -np 2 ./deepseek_moe_tk")

    # ── Run enhanced tests ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Running Enhanced Tests (3 tables) ...")
    print("=" * 60)
    run("mpirun --allow-run-as-root -np 2 ./test_enhanced")

    print("\n" + "=" * 60)
    print("Done.")
    print("=" * 60)


@app.local_entrypoint()
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    orig_path     = os.path.join(here, "deepseek_moe.cu")
    tk_path       = os.path.join(here, "deepseek_moe_tk.cu")
    enhanced_path = os.path.join(here, "test_enhanced.cu")

    if not os.path.exists(orig_path):
        raise FileNotFoundError(f"Cannot find {orig_path}")
    if not os.path.exists(tk_path):
        raise FileNotFoundError(f"Cannot find {tk_path}")
    if not os.path.exists(enhanced_path):
        raise FileNotFoundError(f"Cannot find {enhanced_path}")

    print("Uploading source files to Modal...")
    run_benchmark.remote(
        read_file(orig_path),
        read_file(tk_path),
        read_file(enhanced_path),
    )
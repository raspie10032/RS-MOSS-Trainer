"""Build the optional deterministic dKV extension from pinned FlashAttention sources."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from rs_moss.compat import TORCH_REQUIREMENT, supports_torch

ARCHIVE = "flash_attn-2.8.3.post2.tar.gz"
URL = (
    "https://files.pythonhosted.org/packages/6c/b1/b77625e3d11260d2bd6a4fc249a4be9a3da97ff848e2222e810c4f0e0211/"
    + ARCHIVE
)
SHA = "d0f9f0b08a986cdeadbffcf5ec8b3a8f514366c68ad1853d3ab061bc83cc340b"
ROOT = Path(__file__).resolve().parent / "rs_moss"


def once(s, a, b):
    if s.count(a) != 1:
        raise ValueError("Unexpected FlashAttention header: " + a)
    return s.replace(a, b)


def specialize(src, dest):
    # Modified from FlashAttention 2.8.3.post2. See licenses/FlashAttention.txt.
    head = (src / "flash_bwd_kernel.h").read_text().replace('#include "alibi.h"', "")
    head = once(head, "atomicAdd(&tdQgdQaccum(i), acc_dq(i));", "/* dQ computed separately */")
    head = once(head, "namespace FLASH_NAMESPACE {", "namespace FLASH_NAMESPACE {\nnamespace dkv {")
    head += "\n} // close extra namespace\n"
    dest.write_text(
        head.replace("compute_dq_dk_dv_1colblock", "dkv_1colblock").replace("compute_dq_dk_dv", "only_kv")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="verified local flash_attn source tarball for an offline build"
    )
    parser.add_argument("--ada-1k", "--blackwell", action="store_true", help="Build the shared Ada/Blackwell dS producer")
    args = parser.parse_args()
    import torch

    if not supports_torch(torch):
        raise SystemExit(f"This extension requires {TORCH_REQUIREMENT}")
    nvcc = shutil.which(os.getenv("NVCC", "nvcc"))
    if not nvcc:
        raise SystemExit("Install CUDA Toolkit 13.0 or 13.1 and set NVCC or PATH")
    cuda = Path(nvcc).resolve().parents[1]
    torchroot = Path(torch.__file__).resolve().parent
    cu13 = torchroot.parent / "nvidia/cu13"
    compiler = os.getenv("CXX", "g++")
    output = ROOT / "build"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        archive = args.archive
        if archive is None:
            archive = work / ARCHIVE
            with urlopen(URL, timeout=60) as src, archive.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise SystemExit("FlashAttention source digest mismatch")
            f.seek(0)
            with tarfile.open(fileobj=f, mode="r:gz") as tar:
                tar.extractall(work, filter="data")
        fa = work / ARCHIVE.removesuffix(".tar.gz") / "csrc"
        (work / "build").mkdir()
        specialize(fa / "flash_attn/src", work / "build/dkv.h")
        shutil.copyfile(ROOT / "kv.cu", work / "kv.cu")
        if args.ada_1k:
            from rs_moss.ada.build import specialize_ada
            specialize_ada(work, once)
        includes = [
            torchroot / "include",
            torchroot / "include/torch/csrc/api/include",
            fa / "flash_attn",
            fa / "flash_attn/src",
            fa / "cutlass/include",
            # Prefer headers from the selected nvcc over a different wheel minor.
            cuda / "include",
            cuda / "include/cccl",
            cu13 / "include",
        ]
        host = "-fPIC"
        if os.getenv("CXX_SYSROOT"):
            host += ",--sysroot=" + os.environ["CXX_SYSROOT"]
        subprocess.run(
            [
                nvcc,
                "-ccbin",
                compiler,
                "-std=c++20",
                "-DNDEBUG",
                "-DUNFUSE_FMA",
                "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
                *["-I" + str(x) for x in includes if x.is_dir()],
                *[
                    "-DFLASHATTENTION_DISABLE_" + x
                    for x in ("DROPOUT", "ALIBI", "SOFTCAP", "UNEVEN_K", "LOCAL")
                ],
                "-Xcompiler",
                host,
                "-O3",
                "-arch=compute_80",
                "-code=compute_80",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--use_fast_math",
                "--threads",
                "1",
                "-c",
                "kv.cu",
                "-o",
                "kv.o",
            ],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [
                os.getenv("LINK_CXX", compiler),
                "-shared",
                "-o",
                "kv.so",
                "kv.o",
                "-L" + str(torchroot / "lib"),
                "-L" + str(cu13 / "lib"),
                "-L" + str(cuda / "lib64"),
                "-L" + str(cuda / "lib"),
                "-lc10",
                "-lc10_cuda",
                "-ltorch_cpu",
                "-ltorch_cuda",
                "-ltorch",
                "-l:libcudart.so.13",
            ],
            cwd=work,
            check=True,
        )
        target = output / ("ada_dstream.so" if args.ada_1k else "kv.so")
        (work / "kv.so").replace(target)
        print("Built", target)


if __name__ == "__main__":
    main()

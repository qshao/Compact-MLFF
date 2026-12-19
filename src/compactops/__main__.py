"""Build and validate the optional device library independently of ASE."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import torch

from .operators import contract, message


def check(device):
    """Compare both operator adjoints to finite differences on repeated indices."""
    i = torch.tensor([0, 1, 0], device=device)
    j = torch.tensor([1, 0, 1], device=device)
    jac = torch.arange(18, dtype=torch.float64, device=device).reshape(3, 2, 3) / 10
    x = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64, device=device, requires_grad=True
    )
    w = x.new_tensor([0.5, 0.25, 0.1], requires_grad=True)

    def pull(t):
        return contract(t, i, jac, 2, False)

    def gather(t, u):
        return message(t, u, i, j)

    torch.testing.assert_close(pull(x), (x[i, :, None] * jac).sum(1))
    torch.testing.assert_close(
        gather(x, w), torch.zeros_like(x).index_add(0, i, w[:, None] * x[j])
    )
    for fn, args in [(pull, (x,)), (gather, (x, w))]:
        torch.autograd.gradcheck(fn, args)
        torch.autograd.gradgradcheck(fn, args)


def main():
    parser = argparse.ArgumentParser(prog="python -m compactops")
    commands = parser.add_subparsers(required=True, dest="command")
    build = commands.add_parser("build")
    build.add_argument("directory", type=Path)
    build.add_argument(
        "--arch", type=int, required=True, help="CUDA SM number, e.g. 86"
    )
    build.add_argument("--nvcc", default="nvcc")
    commands.add_parser("check").add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if args.command == "check":
        if args.cuda and torch.cuda.device_count() != 1:
            parser.error("Expose exactly one CUDA device")
        check("cuda" if args.cuda else "cpu")
        print("FP64 forward, gradient and double gradient checks passed")
        return
    if args.arch < 60:
        parser.error("FP64 atomics require SM 60 or higher")
    args.directory.mkdir(exist_ok=True, parents=True)
    dest = args.directory.resolve() / "libcompactops.so"
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        lib = Path(tmp) / dest.name
        subprocess.run(
            [
                args.nvcc,
                f"-arch=sm_{args.arch}",
                "--shared",
                "-Xcompiler=-fPIC",
                "-O3",
                "-std=c++17",
                str(Path(__file__).with_name("kernels.cu")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        lib.replace(dest)
    print(dest)


if __name__ == "__main__":
    main()

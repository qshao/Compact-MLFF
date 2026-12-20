"""Choose a repeat independently of physical GPU numbering."""

import argparse
import os

import torch
from compact_mlff.study.bundle import device

from hybrid_fit import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("--tail-weight", type=float, default=0.0)
    parser.add_argument("--tail-fraction", type=float, default=0.05)
    parser.add_argument("--geometry", action="store_true")
    args = parser.parse_args()
    seed = args.seed
    if not 0 <= args.tail_weight <= 1 or not 0 < args.tail_fraction <= 1:
        parser.error("Invalid tail objective")
    if seed not in (37123, 37124):
        raise ValueError("Unexpected study seed")
    with (
        device(int(os.environ["CUDA_VISIBLE_DEVICES"])),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(seed, args.tail_weight, args.tail_fraction, args.geometry)

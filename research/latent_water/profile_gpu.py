import sys

import torch
from compact_mlff.latent import graph
from compact_mlff.study.bundle import device
from torch.profiler import ProfilerActivity, profile

from common import load

with device(0):
    calc, frames = load("cuda")
    g = graph(frames[0], calc.model.config, "cuda")
    fn = lambda: calc.model.predict(g)
    if len(sys.argv) > 1:
        from accelerated import Engine

        engine = Engine(calc.model, g, mode="native")
        engine.capture()
        fn = lambda: engine.evaluate(g)
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
    for key in ("self_cpu_time_total", "self_cuda_time_total"):
        print(prof.key_averages().table(sort_by=key, row_limit=15))
    print(
        "kernels",
        sum(e.device_type == torch.autograd.DeviceType.CUDA for e in prof.events()),
    )

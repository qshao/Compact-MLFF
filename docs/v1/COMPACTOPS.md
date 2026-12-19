# CompactOps for fixed-geometry training

CompactOps batches structures and caches analytic descriptor derivatives for the radial, angular and one-step message models in [automatic search](AUTO.md). Serial training remains the default. You can use the batched PyTorch path on CPU or GPU without a CUDA compiler. CUDA graph replay and the custom CUDA operators are independent options.

## Try it

Follow the [first neural study](AUTO.md#first-run) through the portable import. From the source tree, with the neural extra installed, run the derivative checks and a CPU search.

```bash
python -m compactops check
echo '{"compactops":{"backend":"torch","batch_size":8}}' > packed.json
compact-mlff study auto runs/solid/data/study.yaml runs/packed --policy packed.json
compact-mlff study verify runs/packed
python examples/benchmark_ops.py runs/solid/data/study.yaml runs/packed
```

For the optional library, use a Linux CUDA toolkit with nvcc and a compatible CUDA PyTorch installation. Substitute the compute capability of your GPU for 86 and your physical GPU index for 1. The build needs FP64 atomics and targets one architecture. Load only trusted libraries.

```bash
python -m compactops build build/ops --arch 86
export COMPACTOPS_LIBRARY="$PWD/build/ops/libcompactops.so"
CUDA_VISIBLE_DEVICES=1 python -m compactops check --cuda
compact-mlff study auto runs/solid/data/study.yaml runs/ops-gpu --policy examples/compactops.json --gpu 1
```

The GPU command submits a persistent user service. Wait for completion before verification or benchmarking on that device. Resume an interrupted search with the same inputs, library, options and output directory plus `--resume`. The example uses short rungs for workflow testing.

```bash
compact-mlff study verify runs/ops-gpu
CUDA_VISIBLE_DEVICES=1 python examples/benchmark_ops.py runs/solid/data/study.yaml runs/ops-gpu --gpu 1 --native
```

The benchmark verifies the campaign and input hashes, then selects up to eight training frames. It checks first-round models against serial PyTorch and reports synchronized medians for cache construction and cached forward and backward passes separately. Differences list energy, force, optional stress, then each parameter gradient in model order. Its diagnostic scalar uses predictions only. It excludes optimizer steps, data loading and checkpoints. Use the search trace for training loss and epoch timing.

## Policy and resource limits

| Key inside compactops | Default | Meaning |
|---|---|---|
| backend | torch | Use batched PyTorch, require the custom library with cuda, or probe both with auto |
| graph | false | Capture loss and parameter gradients on CUDA and replay with updated weights. AdamW, clipping and checkpoints stay outside capture |
| batch_size | 8 | Maximum frames per cached group. Each epoch still takes one optimizer step |
| cache_bytes | 536870912 | Total retained packed inputs and descriptor tensors across groups |

Omit `compactops` to disable. With `auto`, an unavailable library falls back to PyTorch. When both are present, each group must pass loss and parameter-gradient comparisons at absolute and relative tolerance 1e-9. A disagreement stops the run. The selector requires a 3% median eager-time advantage to use CUDA kernels. It probes before graph capture and can choose differently on restart. Pin a backend for controlled comparisons. Each trace records the chosen kernels, probe medians, cache size and graph setting.

The cache limit excludes training targets, optimizer state, graph pools, temporary allocations and the second cache during probing. Lower the batch size for temporary memory pressure. If the total cache is too large, increase the limit within device capacity or omit CompactOps. The method keeps all groups resident.

## Library and inference

The main wheel includes the Python module and CUDA sources. For a separate environment with PyTorch and no Compact-MLFF dependency, build from the repository with `python -m pip wheel --no-deps ./src/compactops -w dist`, install the resulting compact-mlff-ops wheel and run the checks above. Both distributions supply the same module, so install only one per environment. The raw CUDA ABI in `compactops.h` expects caller-owned contiguous device arrays and a stream. Use `native.py` for tensor layout and lifetime handling.

```python
from compactops import Batch, evaluate, prepare

batch = Batch.pack(graphs)
cache = prepare(net, batch, backend="torch")
energies, forces, stresses = evaluate(net, cache, training=True)
```

Here net follows the Compact-MLFF residual model interface. Each graph supplies directed edge indices i and j, species indices z, displacements v, cell volume or None, fixed energy ec and fixed forces fc. Indices are int64 and real tensors are FP64. Group only graphs of the same boundary type. Rebuild after geometry or basis changes. Treat cache tensors as immutable. The operator supports parameter gradients through forces and stress with frozen geometry and basis. Coordinate Hessians, trainable basis parameters, mixed precision and arbitrary foundation architectures are outside its scope.

For small fully periodic axis-aligned boxes, `periodic_edges(x, cell, cutoff, backend="cuda")` returns directed indices and minimum-image vectors. This optional dense helper uses quadratic memory, accepts up to 4096 atoms and requires the cutoff below half the shortest side. Search continues to use ASE geometry for general cells. For evolving coordinates use [resident LAMMPS](SINGLE_GPU.md). Standard checkpoint export remains compatible with the native runtime, which uses its own neighbor lists and width-specialized CUDA kernels without importing PyTorch.

## What was measured

On one RTX A6000, seven archived 64-water training frames and 16 epochs, the serial loop took 3.57–3.78 s across three model families. Cached custom CUDA with graph replay took 0.45–0.52 s including setup and checkpoints. Batched PyTorch without graphs took 0.40–0.53 s. These short, fixed-order trials favor shared initialization in later runs. Most of the improvement came from batching and caching. The automatic selector chose PyTorch for all three. This test measures numerical agreement and speed. It supplies no evidence of improved predictive accuracy or long-time MD stability.

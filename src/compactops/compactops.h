#pragma once
#ifdef __cplusplus
extern "C" {
#endif
/* Device pointers on the current device and CUDA stream. Contiguous FP64,
   signed 64-bit indices. Caller owns lifetime and initializes sums to zero.
   See native.py for the ordered pointer arrays and tensor shapes. */
int compactops_version(void);
int compactops_pairs(void *stream, int nodes, double cutoff, void **arrays);
int compactops_features(void *stream, int edges, int slots, int width,
                        int basis, int angular, int core, double cutoff,
                        double outer, void **arrays);
int compactops_contract(void *stream, int edges, int slots, int width,
                        int transpose, void **arrays);
int compactops_message(void *stream, int edges, int nodes, int width,
                       void **arrays);
#ifdef __cplusplus
}
#endif

#include "compactops.h"
#include <cmath>
#include <cuda_runtime.h>

using Index = long long;
using D = double;
constexpr int block = 128;
extern "C" int compactops_version() { return 1; }

__device__ inline D basis(D r, D c, D center, int k, D &d) {
  if (r >= c) {
    d = 0;
    return 0;
  }
  D scale = (k - 1) / c, x = (r - center) * scale, g = exp(-.5 * x * x);
  D sn, cs;
  constexpr D pi = 3.14159265358979323846;
  sincos((r / c) * pi, &sn, &cs);
  D p = .5 * (1 + cs) * g;
  d = -x * scale * p - .5 * pi / c * sn * g;
  return p;
}
struct Features {
  Index *slot;
  D *v, *centers, *grid, *coeff, *sum, *x, *jac, *w, *dw, *e, *de;
  int m, n, k, b, a, core;
  D c, outer;
};
__global__ void accumulate(Features f) {
  int l = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= f.m)
    return;
  Index row = f.slot[l];
  if (row < 0 || row >= f.n)
    return;
  D *v = f.v + 3 * l;
  D r = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  D w = 0, dw = 0, e = 0, de = 0;
  for (int h = 0; h < f.k; h++) {
    D d, p = basis(r, f.c, f.centers[h], f.k, d);
    D *s = f.sum + 4 * (row * f.k + h);
    atomicAdd(s, p);
    if (f.a)
      for (int t = 0; t < 3; t++)
        atomicAdd(s + 1 + t, p * (v[t] / r));
    w += p;
    dw += d;
  }
  for (int h = 0; h < f.b; h++) {
    D d, coef = .5 * f.coeff[l * f.b + h];
    e += coef * basis(r, f.outer, f.grid[h], f.b, d);
    de += coef * d;
  }
  if (f.core && r < .75) {
    D y = .75 - r;
    e += 10 * y * y * y * y;
    de -= 40 * y * y * y;
  }
  f.w[l] = w;
  f.e[l] = e;
  for (int t = 0; t < 3; t++) {
    f.dw[l * 3 + t] = dw * (v[t] / r);
    f.de[l * 3 + t] = de * (v[t] / r);
  }
}
__global__ void finish(Features f) {
  int l = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= f.n * f.k)
    return;
  D *s = f.sum + 4 * l;
  int out = (l / f.k) * f.k * (1 + f.a) + l % f.k;
  f.x[out] = log1p(s[0]);
  if (f.a)
    f.x[out + f.k] = log1p(s[1] * s[1] + s[2] * s[2] + s[3] * s[3]);
}
__global__ void derivative(Features f) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= f.m * f.k)
    return;
  int l = t / f.k, h = t % f.k;
  Index row = f.slot[l];
  if (row < 0 || row >= f.n)
    return;
  D *s = f.sum + 4 * (row * f.k + h), *v = f.v + l * 3;
  D r = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  D d, p = basis(r, f.c, f.centers[h], f.k, d), proj = 0, norm = 1;
  if (f.a)
    for (int q = 0; q < 3; q++) {
      proj += s[1 + q] * (v[q] / r);
      norm += s[1 + q] * s[1 + q];
    }
  D *jac = f.jac + 3 * (l * f.k * (1 + f.a) + h);
  for (int q = 0; q < 3; q++) {
    D u = v[q] / r;
    jac[q] = d * u / (1 + s[0]);
    if (f.a)
      jac[3 * f.k + q] =
          2 * (proj * d * u + (s[1 + q] - proj * u) * (p / r)) / norm;
  }
}
static int blocks(int n) { return (n + block - 1) / block; }
extern "C" int compactops_features(void *stream, int m, int n, int k, int b,
                                   int a, int core, D c, D outer, void **p) {
  if (!p || m < 1 || n < 1 || k < 2 || k > 256 || b < 2 || b > 256 ||
      m > 300000000 / k || m > 300000000 / b || n > 300000000 / k || a < 0 ||
      a > 1 || !(c > 0 && outer >= c))
    return -1;
  Features f{(Index *)p[0],
             (D *)p[1],
             (D *)p[2],
             (D *)p[3],
             (D *)p[4],
             (D *)p[5],
             (D *)p[6],
             (D *)p[7],
             (D *)p[8],
             (D *)p[9],
             (D *)p[10],
             (D *)p[11],
             m,
             n,
             k,
             b,
             a,
             core,
             c,
             outer};
  cudaStream_t st = (cudaStream_t)stream;
  accumulate<<<blocks(m), block, 0, st>>>(f);
  finish<<<blocks(n * k), block, 0, st>>>(f);
  derivative<<<blocks(m * k), block, 0, st>>>(f);
  return cudaGetLastError();
}
// Pull back a descriptor adjoint, or apply its transpose during force training.
template <bool transpose>
__global__ void contract(int m, int n, int k, const Index *slot, D *jac, D *x,
                         D *y) {
  int l = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= m)
    return;
  Index row = slot[l];
  if (row < 0 || row >= n)
    return;
  D sum[3] = {};
  for (int h = 0; h < k; h++) {
    D *d = jac + 3 * (l * k + h);
    if (transpose) {
      D v = 0;
      for (int q = 0; q < 3; q++)
        v += d[q] * x[3 * l + q];
      atomicAdd(&y[row * k + h], v);
    } else {
      for (int q = 0; q < 3; q++)
        sum[q] += d[q] * x[row * k + h];
    }
  }
  if (!transpose)
    for (int q = 0; q < 3; q++)
      y[l * 3 + q] = sum[q];
}
extern "C" int compactops_contract(void *stream, int m, int n, int k,
                                   int transpose, void **p) {
  if (!p || m < 1 || n < 1 || k < 1 || k > 512 || m > 600000000 / k)
    return -1;
  if (transpose)
    contract<true><<<blocks(m), block, 0, (cudaStream_t)stream>>>(
        m, n, k, (Index *)p[0], (D *)p[1], (D *)p[2], (D *)p[3]);
  else
    contract<false><<<blocks(m), block, 0, (cudaStream_t)stream>>>(
        m, n, k, (Index *)p[0], (D *)p[1], (D *)p[2], (D *)p[3]);
  return cudaGetLastError();
}
__global__ void message(int m, int n, int k, Index *i, Index *j, D *w, D *x,
                        D *y) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= m * k)
    return;
  int e = t / k, l = t % k;
  if (i[e] >= 0 && i[e] < n && j[e] >= 0 && j[e] < n)
    atomicAdd(y + i[e] * k + l, w[e] * x[j[e] * k + l]);
}
extern "C" int compactops_message(void *stream, int m, int n, int k, void **p) {
  if (!p || m < 1 || n < 1 || k < 1 || k > 256 || m > 1000000000 / k)
    return -1;
  message<<<blocks(m * k), block, 0, (cudaStream_t)stream>>>(
      m, n, k, (Index *)p[0], (Index *)p[1], (D *)p[2], (D *)p[3], (D *)p[4]);
  return cudaGetLastError();
}

// Small orthorhombic boxes. Status 2 indicates an invalid atomic contact.
__global__ void pairs(int n, D cutoff, const D *x, const D *length, D *v,
                      unsigned char *status) {
  int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= n * n)
    return;
  int i = edge / n, j = edge % n;
  D r2 = 0;
  for (int q = 0; q < 3; q++) {
    D d = x[3 * j + q] - x[3 * i + q];
    d -= length[q] * nearbyint(d / length[q]);
    v[3 * edge + q] = d;
    r2 += d * d;
  }
  status[edge] =
      i == j ? 0 : (!isfinite(r2) || r2 < .35 * .35 ? 2 : r2 < cutoff * cutoff);
}
extern "C" int compactops_pairs(void *stream, int n, D cutoff, void **p) {
  if (!p || n < 1 || n > 4096 || !(cutoff > 0))
    return -1;
  pairs<<<blocks(n * n), block, 0, (cudaStream_t)stream>>>(
      n, cutoff, (D *)p[0], (D *)p[1], (D *)p[2], (unsigned char *)p[3]);
  return cudaGetLastError();
}

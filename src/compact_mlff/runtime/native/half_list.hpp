#pragma once
#include "resident.hpp"
// One warp per atom traverses up to 27 distinct adjacent bins. The ordered
// pair list occupies the same int storage as the original directed rows.
__global__ void half_rows(State a) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (i >= a.n || !a.state->rebuild)
    return;
  int lane = threadIdx.x % 32, b[3];
  a.bin(i, b);
  int nx = min(3, a.box.dims[0]), ny = min(3, a.box.dims[1]),
      nz = min(3, a.box.dims[2]);
  int j = -1;
  if (lane < nx * ny * nz)
    j = a.head[a.box.bin(b[0] + lane / (ny * nz) - 1,
                         b[1] + (lane / nz) % ny - 1, b[2] + lane % nz - 1)];
  int count = 0;
  while (j >= 0) {
    if (j != i && distance(a.edge(i, j)) < a.cut) {
      count++;
      if (i < j) {
        int index = atomicAdd(&a.state->pairs, 1);
        if (index < a.n * a.cap / 2) {
          a.ids[2 * index] = i;
          a.ids[2 * index + 1] = j;
        } else
          atomicExch(&a.state->bad, 1);
      }
    }
    j = a.next[j];
  }
  count = warp_sum(count);
  if (lane == 0 && count > a.cap)
    atomicExch(&a.state->bad, 1);
  if (lane < 3)
    a.anchor[3 * i + lane] = a.x[3 * i + lane];
}

// A graph has a fixed launch size. Inactive threads only read the pair count.
__device__ inline int half_index(const State &a) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  return t < a.state->pairs && t < a.n * a.cap / 2 ? t : -1;
}

__global__ void half_describe(State a) {
  int t = half_index(a);
  if (t < 0)
    return;
  int i = a.ids[2 * t], j = a.ids[2 * t + 1];
  Edge e = a.edge(i, j);
  double r = distance(e);
  if (!(r >= .35))
    atomicExch(&a.state->bad, 1);
  a.geometry[t] = make_double4(e.v[0], e.v[1], e.v[2], r);
  const Model &m = *a.model;
  if (!(r >= .35 && r < m.c)) {
    if (a.weight)
      a.weight[t] = 0;
    return;
  }
  Basis basis(r, m.c, m.k);
  double sum = 0, inv = 1 / r;
  for (int k = 0; k < m.k; k++) {
    int u = e.b * m.k + k, v = e.a * m.k + k;
    double value = basis.value(k), p = value * basis.fc;
    sum += value;
    add(a.sites[i].sum[u], p);
    add(a.sites[j].sum[v], p);
    if (m.angular)
      for (int q = 0; q < 3; q++) {
        double moment = p * e.v[q] * inv;
        add(a.sites[i].vec[u][q], moment);
        add(a.sites[j].vec[v][q], -moment);
      }
  }
  if (a.weight)
    a.weight[t] = .1 * basis.fc * sum;
}

template <bool Reverse> __global__ void half_exchange(State a) {
  int t = half_index(a);
  if (t < 0)
    return;
  double w = a.weight[t];
  if (!w)
    return;
  Site &x = a.sites[a.ids[2 * t]], &y = a.sites[a.ids[2 * t + 1]];
  for (int k = 0; k < a.model->w; k++) {
    if (Reverse) {
      add(x.back[k], w * y.dm[k]);
      add(y.back[k], w * x.dm[k]);
    } else {
      add(x.message[k], w * y.h[k]);
      add(y.message[k], w * x.h[k]);
    }
  }
}

__global__ void half_force(State a) {
  int t = half_index(a);
  if (t < 0)
    return;
  double4 v = a.geometry[t];
  if (!(v.w >= .35 && v.w < a.model->cutoff))
    return;
  int i = a.ids[2 * t], j = a.ids[2 * t + 1];
  Edge e{i, j, a.z[i], a.z[j], {v.x, v.y, v.z}};
  differentiate<true>(*a.model, e, a.sites, a.forces, false);
}

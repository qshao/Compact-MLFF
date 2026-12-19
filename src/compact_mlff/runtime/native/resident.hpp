#pragma once
// Included inside namespace compact after State. One warp owns a site.
// Reuse the first-layer values in shared memory for the analytic reverse pass.
constexpr unsigned mask32 = 0xffffffffu;
template <class T> struct Layer {
  T input[D], hidden[H], grad[H];
};
template <class T> __device__ T warp_sum(T value) {
  for (int offset = 16; offset; offset /= 2)
    value += __shfl_down_sync(mask32, value, offset);
  return value;
}

template <class T>
__device__ void learned(const Model &m, int z, Site &s, Layer<T> &a,
                        bool reverse) {
  const int l = threadIdx.x % 32, k = m.ns * m.k, w = m.w;
  double norm = 0;
  if (l < m.ns)
    a.input[l] = l == z;
  if (l < k) {
    a.input[m.ns + l] = log1p(s.sum[l]);
    if (m.angular) {
      for (int j = 0; j < 3; j++)
        norm += s.vec[l][j] * s.vec[l][j];
      a.input[m.ns + k + l] = log1p(norm);
    }
  }
  __syncwarp();
  T derivative = 0;
  if (l < w) {
    T t = T(m.b0[l]) + dot<T>(m.w0[l], a.input, m.inputs()), q = sigmoid(t);
    a.hidden[l] = t * q;
    derivative = q * (1 + t * (1 - q));
  }
  __syncwarp();
  T contribution = 0;
  if (l < w) {
    T weight = reverse ? T(s.back[l]) : T(m.out[l]);
    T value = a.hidden[l];
    if (m.depth == 2) {
      T t = T(m.b1[l]) + dot<T>(m.w1[l], a.hidden, w), q = sigmoid(t);
      value = t * q;
      a.grad[l] = weight * q * (1 + t * (1 - q));
    } else
      a.grad[l] = weight;
    if (!reverse) {
      s.h[l] = value;
      contribution = weight * value;
    }
  }
  __syncwarp();
  if (!reverse) {
    T energy = warp_sum(contribution);
    if (!l)
      s.energy += .1 * energy;
    if (m.angular == 2)
      return;
  }
  if (l < w) {
    T g = 0;
    if (m.depth == 2) {
      for (int j = 0; j < w; j++)
        g += a.grad[j] * T(m.w1[j][l]);
    } else
      g = a.grad[l];
    a.hidden[l] = g * derivative;
  }
  __syncwarp();
  if (l < k) {
    T radial = 0, angular = 0;
    for (int j = 0; j < w; j++) {
      radial += a.hidden[j] * T(m.w0[j][m.ns + l]);
      if (m.angular)
        angular += a.hidden[j] * T(m.w0[j][m.ns + k + l]);
    }
    s.ds[l] = .1 * radial / (1 + s.sum[l]);
    if (m.angular)
      for (int j = 0; j < 3; j++)
        s.dv[l][j] = .2 * angular * s.vec[l][j] / (1 + norm);
  }
}

template <class T>
__device__ void message_layer(const Model &m, Site &s, Layer<T> &a) {
  const int l = threadIdx.x % 32, w = m.w;
  if (l < w) {
    a.input[l] = s.h[l];
    a.input[w + l] = s.message[l];
  }
  __syncwarp();
  double energy = 0;
  if (l < w) {
    T t = T(m.bias[l]) + dot<T>(m.update[l], a.input, 2 * w), q = sigmoid(t);
    energy = .1 * T(m.out[l]) * t * q;
    a.grad[l] = T(m.out[l]) * q * (1 + t * (1 - q));
  }
  energy = warp_sum(energy);
  if (!l)
    s.energy += energy;
  __syncwarp();
  if (l < w) {
    double back = T(m.out[l]), dm = 0;
    for (int j = 0; j < w; j++) {
      back += a.grad[j] * T(m.update[j][l]);
      dm += a.grad[j] * T(m.update[j][w + l]);
    }
    s.back[l] = back;
    s.dm[l] = dm;
  }
}

template <class T> __global__ void warp_network(State a, int stage) {
  __shared__ Layer<T> layers[4];
  int warp = threadIdx.x / 32, i = blockIdx.x * 4 + warp;
  if (i >= a.n)
    return;
  if (stage == 3)
    message_layer(*a.model, a.sites[i], layers[warp]);
  else
    learned(*a.model, a.z[i], a.sites[i], layers[warp], stage == 5);
}

// One block per atom. Cache the full row in shared memory, reuse each
// displacement across basis channels, and keep reductions local to this site.
template <class T> __global__ void tile(State a) {
  __shared__ Layer<T> layer;
  __shared__ double moments[K][4];
  __shared__ double4 neighbors[256];
  __shared__ int types[256];
  int i = blockIdx.x, l = threadIdx.x;
  const Model &m = *a.model;
  Site &s = a.sites[i];
  if (l < K)
    for (int q = 0; q < 4; q++)
      moments[l][q] = 0;
  for (int j = l; j < a.size[i]; j += blockDim.x) {
    Edge e = a.edge(i, a.ids[j * a.n + i]);
    double r = distance(e);
    if (!(r >= .35))
      atomicExch(&a.state->bad, 1);
    neighbors[j] = make_double4(e.v[0], e.v[1], e.v[2], r);
    types[j] = e.b;
  }
  __syncthreads();
  // Split long basis expansions across threads when the row is short.
  int count = a.size[i];
  for (int p = l; p < count * m.k; p += blockDim.x) {
    int j = p / m.k, k = p % m.k;
    double4 e = neighbors[j];
    if (e.w >= m.c || !(e.w >= .35))
      continue;
    Basis b(e.w, m.c, m.k);
    double phi = b.fc * b.value(k);
    double *sum = moments[types[j] * m.k + k];
    atomicAdd(sum, phi);
    if (m.angular) {
      atomicAdd(sum + 1, phi * e.x / e.w);
      atomicAdd(sum + 2, phi * e.y / e.w);
      atomicAdd(sum + 3, phi * e.z / e.w);
    }
  }
  __syncthreads();
  if (l < 32) {
    if (l < m.ns * m.k) {
      s.sum[l] = moments[l][0];
      if (m.angular)
        for (int j = 0; j < 3; j++)
          s.vec[l][j] = moments[l][j + 1];
    }
    __syncwarp();
    learned(m, a.z[i], s, layer, false);
  }
}

// The complete directed list contains both directions. Differentiate
// once per pair, sharing the radial basis, core and force scatter.
__global__ void pair_force(State a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.n || blockIdx.y >= a.size[i])
    return;
  int j = a.ids[blockIdx.y * a.n + i];
  if (j <= i)
    return;
  Edge e = a.edge(i, j);
  if (!(distance(e) >= .35)) {
    atomicExch(&a.state->bad, 1);
    return;
  }
  differentiate<true>(*a.model, e, a.sites, a.forces, false);
}

// Clear just the accumulators that are read before being overwritten.
__global__ void reset_rows(State a, bool tiled) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, l = threadIdx.x % 32;
  if (i >= a.n)
    return;
  Site &s = a.sites[i];
  if (!l) {
    s.energy = 0;
    if (!i)
      a.state->rebuild = 0;
  }
  if (!tiled) {
    s.sum[l] = 0;
    if (a.model->angular)
      for (int j = 0; j < 3; j++)
        s.vec[l][j] = 0;
  }
  if (a.model->angular == 2)
    s.message[l] = 0;
  if (l < 3)
    a.forces[i].force[l] = 0;
}

#include "math.hpp"
#include <stdexcept>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>
namespace compact {
struct GPU {
  Model *model = nullptr;
  ~GPU() {
    if (model)
      cudaFree(model);
  }
  thrust::device_vector<Site> sites;
  thrust::device_vector<Result> results;
  thrust::device_vector<int> species;
  thrust::device_vector<Edge> edges;
  thrust::device_vector<double> positions;
};
unsigned long long allocated(const GPU *g) {
  if (!g)
    return 0;
  return sizeof(Model) + g->species.capacity() * sizeof(int) +
         g->sites.capacity() * sizeof(Site) +
         g->positions.capacity() * sizeof(double) +
         g->edges.capacity() * sizeof(Edge) +
         g->results.capacity() * sizeof(Result);
}
void release(GPU *g) { delete g; }
// Fuse clearing site accumulators and owned/ghost force buffers.
struct Clear {
  Site *s;
  Result *f;
  int owned;
  __device__ void operator()(int i) const {
    if (i < owned)
      s[i] = Site{};
    f[i] = Result{};
  }
};
struct Step {
  Model *m;
  Site *s;
  Result *f;
  int *z;
  Edge *edges;
  double *x;
  int stage;
  __device__ void operator()(int i) const {
    if (stage % 2)
      site_step(*m, z[i], s[i], stage);
    else {
      Edge e = edges[i];
      e.a = z[e.i];
      e.b = z[e.j];
      for (int k = 0; k < 3; ++k)
        e.v[k] += x[3 * e.j + k] - x[3 * e.i + k];
      if (distance(e) < .35) {
        if (!stage)
          add(s[e.i].energy, NAN);
        return;
      }
      if (!stage)
        describe(*m, e, s[e.i]);
      else if (stage == 6)
        differentiate(*m, e, s, f);
      else
        exchange(*m, e, s, stage == 4);
    }
  }
};
struct Energy {
  HD double operator()(const Site &s) const { return s.energy; }
};
template <class T> T *ptr(thrust::device_vector<T> &v) {
  return thrust::raw_pointer_cast(v.data());
}
void evaluate(GPU *&g, const Model &m, const std::vector<int> &z,
              const double *x, const std::vector<Edge> *links, Result *res,
              double &energy, int owned) {
  if (!g) {
    g = new GPU;
  }
  if (!g->model) {
    Model *buf = nullptr;
    auto status = cudaMalloc(&buf, sizeof(Model));
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
    status = cudaMemcpy(buf, &m, sizeof(Model), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
      cudaFree(buf);
      throw std::runtime_error(cudaGetErrorString(status));
    }
    g->model = buf;
  }
  g->species.assign(z.begin(), z.end());
  if (links)
    g->edges.assign(links->begin(), links->end());
  g->positions.assign(x, x + 3 * z.size());
  g->sites.resize(owned);
  g->results.resize(z.size());
  thrust::for_each_n(thrust::cuda::par_nosync,
                     thrust::counting_iterator<int>(0), int(z.size()),
                     Clear{ptr(g->sites), ptr(g->results), owned});
  for (int k = 0; k <= 6; k += (k == 1 && m.angular != 2) ? 5 : 1)
    thrust::for_each_n(
        thrust::cuda::par_nosync, thrust::counting_iterator<int>(0),
        int(k % 2 ? owned : g->edges.size()),
        Step{g->model, ptr(g->sites), ptr(g->results), ptr(g->species),
             ptr(g->edges), ptr(g->positions), k});
  energy = thrust::transform_reduce(g->sites.begin(), g->sites.end(), Energy{},
                                    0., thrust::plus<double>());
  thrust::copy(g->results.begin(), g->results.end(), res);
}
} // namespace compact

namespace compact {
// A block owns all atoms. No halo transfers, host list rebuilds or host
// reductions between the first and last velocity Verlet kick.
struct BlockState {
  int n, capacity;
  double3 box;
  double dt, factor, r2;
  double *x, *v, *mass, *anchor;
  int *indices, *size, *rebuild, *bad;
  Site *sites;
  Result *forces;
  Model *model;
  int *z;
  __device__ Edge edge(int i, int j) const {
    Edge e{i, j, z[i], z[j], {}};
    double lengths[3] = {box.x, box.y, box.z};
    for (int k = 0; k < 3; k++) {
      double d = x[3 * j + k] - x[3 * i + k];
      e.v[k] = d - nearbyint(d / lengths[k]) * lengths[k];
    }
    return e;
  }
};
__global__ void build_rows(BlockState a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.n || !*a.rebuild)
    return;
  int count = 0;
  for (int j = 0; j < a.n; j++)
    if (j != i) {
      Edge e = a.edge(i, j);
      if (e.v[0] * e.v[0] + e.v[1] * e.v[1] + e.v[2] * e.v[2] < a.r2) {
        if (count >= a.capacity) {
          atomicExch(a.bad, 1);
          break;
        }
        a.indices[count++ * a.n + i] = j;
      }
    }
  a.size[i] = count;
  for (int k = 3 * i; k < 3 * i + 3; k++)
    a.anchor[k] = a.x[k];
}
__global__ void edge_pass(BlockState a, bool backward) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.n || blockIdx.y >= a.size[i])
    return;
  int j = a.indices[blockIdx.y * a.n + i];
  Edge e = a.edge(i, j);
  if (distance(e) < .35) {
    atomicExch(a.bad, 1);
    return;
  }
  if (backward)
    differentiate(*a.model, e, a.sites, a.forces);
  else
    describe(*a.model, e, a.sites[i]);
}
__global__ void kick(BlockState a, bool move) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.n)
    return;
  double d2 = 0;
  for (int k = 0; k < 3; k++) {
    int idx = 3 * i + k;
    double v =
        a.v[idx] + .5 * a.dt * a.factor / a.mass[i] * a.forces[i].force[k];
    if (!(fabs(v) < 1e9)) {
      atomicExch(a.bad, 1);
      return;
    }
    a.v[idx] = v;
    if (move) {
      a.x[idx] += a.dt * v;
      double d = a.x[idx] - a.anchor[idx];
      d2 += d * d;
      if (!(fabs(d) < .5 * fmin(a.box.x, fmin(a.box.y, a.box.z))))
        atomicExch(a.bad, 1);
    }
  }
  if (d2 >= .0625)
    atomicExch(a.rebuild, 1);
}
void resident(const Model &m, const std::vector<int> &z, double *x, double *v,
              const double *mass, const double *box, double dt, double factor,
              int steps) {
  int n = z.size(), cap = std::min(n - 1, 256), blocks = (n + 127) / 128;
  auto bytes = reinterpret_cast<const unsigned char *>(&m);
  thrust::device_vector<unsigned char> model(bytes, bytes + sizeof(m));
  thrust::device_vector<int> types(z.begin(), z.end()), indices(n * cap),
      size(n), rebuild(1, 1), bad(1, 0);
  thrust::device_vector<double> dx(x, x + 3 * n), dv(v, v + 3 * n),
      dm(mass, mass + n), anchor(n * 3);
  thrust::device_vector<Site> sites(n);
  thrust::device_vector<Result> forces(n);
  BlockState a{n,
               cap,
               make_double3(box[0], box[1], box[2]),
               dt,
               factor,
               (m.cutoff + .5) * (m.cutoff + .5),
               ptr(dx),
               ptr(dv),
               ptr(dm),
               ptr(anchor),
               ptr(indices),
               ptr(size),
               ptr(rebuild),
               ptr(bad),
               ptr(sites),
               ptr(forces),
               reinterpret_cast<Model *>(ptr(model)),
               ptr(types)};
  auto check = [](cudaError_t status) {
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  };
  for (int i = 0; i <= steps; i++) {
    build_rows<<<blocks, 128>>>(a);
    check(cudaMemsetAsync(a.rebuild, 0, sizeof(int)));
    thrust::for_each_n(thrust::cuda::par_nosync,
                       thrust::counting_iterator<int>(0), n,
                       Clear{a.sites, a.forces, n});
    edge_pass<<<dim3(blocks, cap), 128>>>(a, false);
    thrust::for_each_n(thrust::cuda::par_nosync,
                       thrust::counting_iterator<int>(0), n,
                       Step{a.model, a.sites, a.forces, a.z, nullptr, a.x, 1});
    edge_pass<<<dim3(blocks, cap), 128>>>(a, true);
    if (i)
      kick<<<blocks, 128>>>(a, false);
    if (i < steps)
      kick<<<blocks, 128>>>(a, true);
    check(cudaGetLastError());
  }
  check(cudaDeviceSynchronize());
  if (bad[0])
    throw std::runtime_error("CUDA NVE overlap, unsafe motion, nonfinite state "
                             "or neighbor capacity exceeded");
  thrust::copy(dx.begin(), dx.end(), x);
  thrust::copy(dv.begin(), dv.end(), v);
}
} // namespace compact

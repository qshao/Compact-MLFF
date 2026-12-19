#include "math.hpp"
#include <stdexcept>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>
namespace compact {
struct Workspace {
  thrust::device_vector<int> indices, size, head, next;
  thrust::device_vector<double> anchor;
  thrust::device_vector<Site> sites;
  thrust::device_vector<Result> forces;
  thrust::device_vector<double4> geometry;
  thrust::device_vector<double> weight;
  size_t bytes() const {
    return sizeof(int) * (indices.capacity() + size.capacity() +
                          head.capacity() + next.capacity()) +
           sizeof(double) * (anchor.capacity() + weight.capacity()) +
           sizeof(double4) * geometry.capacity() +
           sizeof(Site) * sites.capacity() + sizeof(Result) * forces.capacity();
  }
};
struct GPU {
  Workspace workspace;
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
  return g->workspace.bytes() + sizeof(Model) +
         g->species.capacity() * sizeof(int) +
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

#include <curand_kernel.h>
namespace compact {
// Fractional cell bins. Reciprocal heights guarantee that the only
// candidates within the list radius occur in adjacent periodic bins.
struct Box {
  double h[6], height[3];
  int dims[3];
  __device__ void fractional(double *q, double scale) const {
    q[2] /= scale * h[2];
    q[1] = (q[1] / scale - q[2] * h[5]) / h[1];
    q[0] = (q[0] / scale - q[2] * h[4] - q[1] * h[3]) / h[0];
  }
  __device__ int bin(int i, int j, int k) const {
    return ((i + dims[0]) % dims[0] * dims[1] + (j + dims[1]) % dims[1]) *
               dims[2] +
           (k + dims[2]) % dims[2];
  }
};
struct Control {
  double scale, oldScale, previous, logRatio, move;
  int rebuild, bad, pairs;
};
using RNG = curandStatePhilox4_32_10_t;
struct State {
  int n, cap, bins;
  Box box;
  double dt, factor, cut, temp, pressure, threshold2;
  int kernel;
  double *x, *v, *mass, *anchor;
  int *ids, *size, *head, *next;
  Site *sites;
  Result *forces;
  Model *model;
  int *z;
  Control *state;
  RNG *rng;
  double4 *geometry;
  double *weight;
  __device__ void bin(int i, int *b) const {
    double q[3] = {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
    box.fractional(q, state->scale);
    for (int k = 0; k < 3; k++) {
      if (!isfinite(q[k])) {
        atomicExch(&state->bad, 1);
        q[k] = 0;
      }
      b[k] = min(box.dims[k] - 1, int((q[k] - floor(q[k])) * box.dims[k]));
    }
  }
  __device__ Edge edge(int i, int j) const {
    Edge e{i, j, z[i], z[j], {}};
    double q[3], s = state->scale;
    for (int k = 0; k < 3; k++)
      q[k] = e.v[k] = x[3 * j + k] - x[3 * i + k];
    box.fractional(q, s);
    for (int k = 0; k < 3; k++)
      q[k] = nearbyint(q[k]);
    e.v[0] -= s * (q[0] * box.h[0] + q[1] * box.h[3] + q[2] * box.h[4]);
    e.v[1] -= s * (q[1] * box.h[1] + q[2] * box.h[5]);
    e.v[2] -= s * q[2] * box.h[2];
    return e;
  }
};
#include "half_list.hpp"
__global__ void init_rng(State a, int seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= a.n)
    curand_init(seed, i, 0, a.rng + i);
}
__global__ void clear_bins(State a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < a.bins && a.state->rebuild)
    a.head[i] = -1;
  if (!i && a.state->rebuild)
    a.state->pairs = 0;
}
__global__ void insert(State a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.n || !a.state->rebuild)
    return;
  int b[3];
  a.bin(i, b);
  a.next[i] = atomicExch(&a.head[a.box.bin(b[0], b[1], b[2])], i);
}
__global__ void rows(State a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.n || !a.state->rebuild)
    return;
  int b[3], c = 0;
  a.bin(i, b);
  for (int x = -1; x < min(2, a.box.dims[0] - 1); x++)
    for (int y = -1; y < min(2, a.box.dims[1] - 1); y++)
      for (int z = -1; z < min(2, a.box.dims[2] - 1); z++)
        for (int j = a.head[a.box.bin(b[0] + x, b[1] + y, b[2] + z)]; j >= 0;
             j = a.next[j]) {
          if (j == i)
            continue;
          auto e = a.edge(i, j);
          if (distance(e) < a.cut) {
            if (c == a.cap) {
              atomicExch(&a.state->bad, 1);
              continue;
            }
            a.ids[(c++) * a.n + i] = j;
          }
        }
  a.size[i] = c;
  for (int k = 3 * i; k < 3 * i + 3; k++)
    a.anchor[k] = a.x[k];
}
__global__ void clear_sites(State a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!i)
    a.state->rebuild = 0;
  if (i < a.n) {
    a.sites[i] = Site{};
    a.forces[i] = Result{};
  }
}
__global__ void edges_pass(State a, int stage) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.n || blockIdx.y >= a.size[i])
    return;
  Edge e = a.edge(i, a.ids[blockIdx.y * a.n + i]);
  if (distance(e) < .35) {
    atomicExch(&a.state->bad, 1);
    return;
  }
  if (stage == 2 || stage == 4)
    exchange(*a.model, e, a.sites, stage == 4);
  else if (stage == 6)
    differentiate(*a.model, e, a.sites, a.forces, !a.kernel);
  else
    describe(*a.model, e, a.sites[i]);
}
template <int Width> __global__ void forward(State a, int stage) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < a.n)
    site_step<Width>(*a.model, a.z[i], a.sites[i], stage);
}
// Velocity Verlet with an optional exact Ornstein-Uhlenbeck velocity refresh.
constexpr double kb = 8.617333262145e-5;
__global__ void kick(State a, bool move) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.n)
    return;
  double d2 = 0;
  for (int k = 0; k < 3; k++) {
    int j = 3 * i + k;
    double v = a.v[j] + .5 * a.dt * a.factor / a.mass[i] * a.forces[i].force[k];
    if (!move && a.temp > 0) {
      double decay = exp(-a.dt / .1);
      v = decay * v +
          sqrt((1 - decay * decay) * kb * a.temp * a.factor / a.mass[i]) *
              curand_normal_double(a.rng + i);
    }
    if (!(fabs(v) < 1e9)) {
      atomicExch(&a.state->bad, 1);
      return;
    }
    a.v[j] = v;
    if (move) {
      a.x[j] += a.dt * v;
      double d = a.x[j] - a.anchor[j];
      d2 += d * d;
      if (!(fabs(d) < .5 * a.box.height[k] * a.state->scale))
        atomicExch(&a.state->bad, 1);
    }
  }
  if (move && !a.kernel) {
    a.sites[i] = Site{};
    a.forces[i] = Result{};
  }
  if (move && d2 >= a.threshold2)
    atomicExch(&a.state->rebuild, 1);
}
// Symmetric log-volume proposals. The Jacobian includes the volume measure.
__global__ void volume(State a, bool accept) {
  auto &c = *a.state;
  double e = 0;
  for (int i = 0; i < a.n; i++)
    e += a.sites[i].energy;
  if (!isfinite(e))
    c.bad = 1;
  if (!accept) {
    c.previous = e;
    c.oldScale = c.scale;
    c.logRatio = .006 * (curand_uniform_double(a.rng + a.n) - .5);
    c.move = exp(c.logRatio / 3);
    for (int k = 0; k < 3; k++)
      if (c.scale * c.move * a.box.height[k] <= 2 * a.cut ||
          c.scale * c.move < .9) {
        c.bad = 1;
        c.move = 1;
        c.logRatio = 0;
      }
    c.scale *= c.move;
  } else {
    double dv = a.box.h[0] * a.box.h[1] * a.box.h[2] * pow(c.oldScale, 3) *
                expm1(c.logRatio);
    double logp =
        (a.n + 1) * c.logRatio -
        (e - c.previous + a.pressure * dv / 1602176.634) / (kb * a.temp);
    if (log(curand_uniform_double(a.rng + a.n)) > logp) {
      c.scale = c.oldScale;
      c.move = 1 / c.move;
    } else
      c.move = 1;
  }
  c.rebuild = 1;
}
__global__ void rescale(State a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 3 * a.n)
    a.x[i] *= a.state->move;
}
void check_cuda(cudaError_t err) {
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}
struct Stream {
  cudaStream_t s = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  Stream() { check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~Stream() {
    if (exec)
      cudaGraphExecDestroy(exec);
    if (graph)
      cudaGraphDestroy(graph);
    cudaStreamDestroy(s);
  }
};
void resident(GPU *&buffer, const Model &m, const std::vector<int> &z,
              double *x, double *v, const double *mass, double *h, double dt,
              double factor, int steps, double temp, int baro, double pressure,
              int seed, int graph, int kernel, double skin) {
  int n = z.size(), cap = std::min(n - 1, 256), bins = 1;
  Box box{};
  for (int k = 0; k < 6; k++) {
    if (!std::isfinite(h[k]) || fabs(h[k]) >= 1e9)
      throw std::runtime_error("Invalid box");
    box.h[k] = h[k];
  }
  box.height[0] = h[0] / sqrt(1 + pow(h[3] / h[1], 2) +
                              pow((h[3] * h[5] / h[1] - h[4]) / h[2], 2));
  box.height[1] = h[1] / sqrt(1 + pow(h[5] / h[2], 2));
  box.height[2] = h[2];
  for (int k = 0; k < 3; k++) {
    if (!(box.height[k] > 2 * (m.cutoff + skin)))
      throw std::runtime_error("Cell too narrow for single-image graph");
    box.dims[k] = int(std::min(
        128., floor((baro ? .9 : 1.) * box.height[k] / (m.cutoff + skin))));
    bins *= box.dims[k];
  }
  auto bytes = reinterpret_cast<const unsigned char *>(&m);
  thrust::device_vector<unsigned char> model(bytes, bytes + sizeof(m));
  if (!buffer)
    buffer = new GPU;
  auto &[indices, size, head, next, anchor, sites, forces, geometry, weight] =
      buffer->workspace;
  int capacity = n * cap / 2;
  geometry.resize(kernel == 4 ? capacity : 0);
  weight.resize(kernel == 4 && m.angular == 2 ? capacity : 0);
  indices.resize(n * cap);
  size.resize(n);
  head.resize(bins);
  next.resize(n);
  anchor.resize(3 * n);
  sites.resize(n);
  forces.resize(n);
  thrust::device_vector<int> types(z.begin(), z.end());
  thrust::device_vector<double> dx(x, x + 3 * n), dv(v, v + 3 * n),
      dm(mass, mass + n);
  thrust::device_vector<Control> control(1, Control{1, 1, 0, 0, 1, 1, 0, 0});
  thrust::device_vector<RNG> rng(temp > 0 ? n + 1 : 0);
  State a{n,
          cap,
          bins,
          box,
          dt,
          factor,
          m.cutoff + skin,
          temp,
          pressure,
          .25 * skin * skin,
          kernel,
          ptr(dx),
          ptr(dv),
          ptr(dm),
          ptr(anchor),
          ptr(indices),
          ptr(size),
          ptr(head),
          ptr(next),
          ptr(sites),
          ptr(forces),
          reinterpret_cast<Model *>(ptr(model)),
          ptr(types),
          ptr(control),
          ptr(rng),
          ptr(geometry),
          weight.empty() ? nullptr : ptr(weight)};
  int threads = 128, grid;
  check_cuda(
      cudaOccupancyMaxPotentialBlockSize(&grid, &threads, edges_pass, 0, 256));
  int blocks = (n + threads - 1) / threads;
  Stream stream;
  auto s = stream.s;
  check_cuda(cudaDeviceSynchronize());
  auto compute = [&](bool cleared = false) {
    clear_bins<<<(bins + threads - 1) / threads, threads, 0, s>>>(a);
    insert<<<blocks, threads, 0, s>>>(a);
    if (kernel == 4)
      half_rows<<<(n + 3) / 4, 128, 0, s>>>(a);
    else
      rows<<<blocks, threads, 0, s>>>(a);
    if (kernel)
      reset_rows<<<(n + 3) / 4, 128, 0, s>>>(a, kernel == 2);
    else if (cleared)
      check_cuda(cudaMemsetAsync(&a.state->rebuild, 0, sizeof(int), s));
    else
      clear_sites<<<blocks, threads, 0, s>>>(a);
    for (int stage = 0; stage <= 6;
         stage += (stage == 1 && m.angular != 2) ? 5 : 1) {
      if (kernel == 4 && stage % 2 == 0) {
        int gridPairs = (capacity + 127) / 128;
        if (stage == 0)
          half_describe<<<gridPairs, 128, 0, s>>>(a);
        else if (stage == 2)
          half_exchange<false><<<gridPairs, 128, 0, s>>>(a);
        else if (stage == 4)
          half_exchange<true><<<gridPairs, 128, 0, s>>>(a);
        else
          half_force<<<gridPairs, 128, 0, s>>>(a);
      } else if (kernel == 2 && stage <= 1) {
        if (!stage) {
          if (m.mode == 1)
            tile<float><<<n, 128, 0, s>>>(a);
          else
            tile<double><<<n, 128, 0, s>>>(a);
        }
      } else if (kernel && stage % 2) {
        if (m.mode == 1)
          warp_network<float><<<(n + 3) / 4, 128, 0, s>>>(a, stage);
        else
          warp_network<double><<<(n + 3) / 4, 128, 0, s>>>(a, stage);
      } else if (stage % 2) {
        // Dispatch once per stage. Preserve the generic kernel for custom
        // widths.
        switch (m.w) {
        case 6:
          forward<6><<<blocks, threads, 0, s>>>(a, stage);
          break;
        case 8:
          forward<8><<<blocks, threads, 0, s>>>(a, stage);
          break;
        case 12:
          forward<12><<<blocks, threads, 0, s>>>(a, stage);
          break;
        case 16:
          forward<16><<<blocks, threads, 0, s>>>(a, stage);
          break;
        case 24:
          forward<24><<<blocks, threads, 0, s>>>(a, stage);
          break;
        case 32:
          forward<32><<<blocks, threads, 0, s>>>(a, stage);
          break;
        default:
          forward<0><<<blocks, threads, 0, s>>>(a, stage);
        }
      } else if (kernel == 3 && stage == 6)
        pair_force<<<dim3(blocks, cap), threads, 0, s>>>(a);
      else
        edges_pass<<<dim3(blocks, cap), threads, 0, s>>>(a, stage);
    }
  };
  auto step = [&]() {
    kick<<<blocks, threads, 0, s>>>(a, true);
    compute(true);
    kick<<<blocks, threads, 0, s>>>(a, false);
  };
  if (temp > 0)
    init_rng<<<(n + threads) / threads, threads, 0, s>>>(a, seed);
  compute();
  int bundle = graph && kernel && !baro && steps >= 4 ? 4 : 1;
  if (graph) {
    check_cuda(cudaStreamSynchronize(s));
    check_cuda(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < bundle; i++)
      step();
    check_cuda(cudaStreamEndCapture(s, &stream.graph));
    check_cuda(
        cudaGraphInstantiate(&stream.exec, stream.graph, nullptr, nullptr, 0));
  }
  for (int i = 1; i <= steps; i++) {
    if (graph && i + bundle - 1 <= steps) {
      check_cuda(cudaGraphLaunch(stream.exec, s));
      i += bundle - 1;
    } else
      step();
    if (baro && i % 10 == 0) {
      for (int j = 0; j < 2; j++) {
        volume<<<1, 1, 0, s>>>(a, j == 1);
        rescale<<<(3 * n + threads - 1) / threads, threads, 0, s>>>(a);
        compute();
      }
    }
    check_cuda(cudaGetLastError());
  }
  check_cuda(cudaStreamSynchronize(s));
  Control c = control[0];
  if (c.bad)
    throw std::runtime_error(
        "Unsafe CUDA trajectory, narrow cell or neighbor overflow");
  thrust::copy(dx.begin(), dx.end(), x);
  thrust::copy(dv.begin(), dv.end(), v);
  for (int k = 0; k < 6; k++)
    h[k] *= c.scale;
}
} // namespace compact

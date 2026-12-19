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
};
unsigned long long allocated(const GPU *g) {
  if (!g)
    return 0;
  return sizeof(Model) + g->species.capacity() * sizeof(int) +
         g->sites.capacity() * sizeof(Site) +
         g->edges.capacity() * sizeof(Edge) +
         g->results.capacity() * sizeof(Result);
}
void release(GPU *g) { delete g; }
struct Step {
  Model *m;
  Site *s;
  Result *f;
  int *z;
  Edge *edges;
  int stage;
  __device__ void operator()(int i) const {
    if (stage % 2)
      site_step(*m, z[i], s[i], stage);
    else {
      const Edge &e = edges[i];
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
              const std::vector<Edge> &edges, Result *res, double &energy) {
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
  g->edges.assign(edges.begin(), edges.end());
  g->sites.assign(z.size(), Site{});
  g->results.assign(z.size(), Result{});
  for (int k = 0; k <= 6; k += (k == 1 && m.angular != 2) ? 5 : 1)
    thrust::for_each_n(thrust::device, thrust::counting_iterator<int>(0),
                       int(k % 2 ? z.size() : edges.size()),
                       Step{g->model, ptr(g->sites), ptr(g->results),
                            ptr(g->species), ptr(g->edges), k});
  energy = thrust::transform_reduce(g->sites.begin(), g->sites.end(), Energy{},
                                    0., thrust::plus<double>());
  thrust::copy(g->results.begin(), g->results.end(), res);
}
} // namespace compact

#pragma once
#include <cmath>
#include <vector>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
namespace compact {
constexpr int K = 32, H = 32, S = 4, D = S + 2 * K;
struct Model {
  int periodic, ns, b, angular, w, depth, k, core, mode, z[S], count[S];
  double cutoff, c, offset, pair[S][S][K], w0[H][D], b0[H], w1[H][H], b1[H],
      out[H], update[H][2 * H], bias[H];
  HD int inputs() const { return ns + ns * k * (1 + (angular != 0)); }
};
struct Edge {
  int i, j, a, b;
  double v[3];
};
struct Site {
  double sum[K], vec[K][3], ds[K], dv[K][3], energy;
  double h[H], message[H], back[H], dm[H];
};
struct Result {
  double force[3], vir[9];
};
HD inline void add(double &to, double x) {
#ifdef __CUDA_ARCH__
  atomicAdd(&to, x);
#else
  to += x;
#endif
}
HD inline double sigmoid(double x) { return 1 / (1 + exp(-x)); }
template <class T> HD inline T dot(const double *w, const T *x, int n) {
  T s = 0;
#ifndef __CUDACC__
#pragma omp simd reduction(+ : s)
#endif
  for (int j = 0; j < n; ++j)
    s += T(w[j]) * x[j];
  return s;
}
// Reverse the two possible SiLU layers. Keep geometry and sums in double.
template <class T, int Width = 0>
HD inline void network(const Model &m, int z, Site &s, bool backward = false) {
  const int width = Width ? Width : m.w;
  T x[D], h[H], dh[H], g[H] = {}, gx[D] = {};
  int l = m.ns * m.k, n = m.inputs();
  for (int i = 0; i < m.ns; ++i)
    x[i] = i == z;
  double norm[K];
  for (int i = 0; i < l; ++i) {
    x[m.ns + i] = log1p(s.sum[i]);
    if (m.angular) {
      double *v = s.vec[i];
      norm[i] = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      x[m.ns + l + i] = log1p(norm[i]);
    }
  }
  for (int i = 0; i < width; ++i) {
    T t = T(m.b0[i]) + dot<T>(m.w0[i], x, n), q = sigmoid(t);
    h[i] = t * q;
    dh[i] = q * (1 + t * (1 - q));
  }
  T energy = 0;
  for (int i = 0; i < width; ++i) {
    T weight = backward ? T(s.back[i]) : T(m.out[i]);
    T val = h[i];
    if (m.depth == 1)
      g[i] = weight;
    else {
      T t = T(m.b1[i]) + dot<T>(m.w1[i], h, width), q = sigmoid(t);
      val = t * q;
      T d = weight * q * (1 + t * (1 - q));
      for (int j = 0; j < width; ++j)
        g[j] += d * T(m.w1[i][j]);
    }
    if (!backward) {
      s.h[i] = val;
      energy += weight * val;
    }
  }
  if (!backward) {
    s.energy += .1 * energy;
    if (m.angular == 2)
      return;
  }
  for (int i = 0; i < width; ++i)
    for (int j = m.ns; j < n; ++j)
      gx[j] += g[i] * dh[i] * T(m.w0[i][j]);
  for (int i = 0; i < l; ++i) {
    s.ds[i] = .1 * gx[m.ns + i] / (1 + s.sum[i]);
    if (m.angular)
      for (int j = 0; j < 3; ++j)
        s.dv[i][j] = .2 * gx[m.ns + l + i] * s.vec[i][j] / (1 + norm[i]);
  }
}
HD inline double distance(const Edge &e) {
  return sqrt(e.v[0] * e.v[0] + e.v[1] * e.v[1] + e.v[2] * e.v[2]);
}
struct Basis {
  double u, scale, fc, df;
  HD Basis(double r, double c, int k) {
    double freq = 3.14159265358979323846 / c;
    scale = (k - 1) / c;
    u = r * scale;
    fc = .5 * (1 + cos(freq * r));
    df = -.5 * freq * sin(freq * r);
  }
  HD double value(int k) const {
    double t = u - k;
    return exp(-.5 * t * t);
  }
  HD double deriv(int k, double val) const {
    return val * (df - fc * (u - k) * scale);
  }
};
HD inline void describe(const Model &m, const Edge &e, Site &s) {
  double r = distance(e);
  if (r >= m.c)
    return;
  Basis b(r, m.c, m.k);
  for (int k = 0; k < m.k; ++k) {
    int id = e.b * m.k + k;
    double phi = b.fc * b.value(k);
    add(s.sum[id], phi);
    if (m.angular)
      for (int j = 0; j < 3; ++j)
        add(s.vec[id][j], phi * e.v[j] / r);
  }
}
// Exchange hidden states, then propagate the message adjoints along
// the reverse edges of the symmetric directed neighbor list.
HD inline void exchange(const Model &m, const Edge &e, Site *sites,
                        bool reverse) {
  double r = distance(e);
  if (r >= m.c)
    return;
  Basis b(r, m.c, m.k);
  double a = 0;
  for (int k = 0; k < m.k; ++k)
    a += b.value(k);
  a *= .1 * b.fc;
  for (int j = 0; j < m.w; ++j) {
    if (reverse)
      add(sites[e.i].back[j], a * sites[e.j].dm[j]);
    else
      add(sites[e.i].message[j], a * sites[e.j].h[j]);
  }
}
template <class T> HD inline void update(const Model &m, Site &s) {
  T x[2 * H];
  for (int j = 0; j < m.w; ++j) {
    x[j] = s.h[j];
    x[m.w + j] = s.message[j];
    s.back[j] = T(m.out[j]);
  }
  for (int i = 0; i < m.w; ++i) {
    T t = T(m.bias[i]) + dot<T>(m.update[i], x, 2 * m.w), q = sigmoid(t);
    s.energy += .1 * T(m.out[i]) * t * q;
    T d = T(m.out[i]) * q * (1 + t * (1 - q));
    for (int j = 0; j < m.w; ++j) {
      s.back[j] += d * T(m.update[i][j]);
      s.dm[j] += d * T(m.update[i][m.w + j]);
    }
  }
}
template <int Width = 0>
HD inline void site_step(const Model &m, int z, Site &s, int stage) {
  if (stage == 3) {
    if (m.mode == 1)
      update<float>(m, s);
    else
      update<double>(m, s);
  } else if (m.mode == 1)
    network<float, Width>(m, z, s, stage == 5);
  else
    network<double, Width>(m, z, s, stage == 5);
}
// Directed edge gradient. The pair prior has a half factor, the core
// matches the training graph's directed sum. v = position[j] - position[i].
// Paired mode combines both directed gradients for one unordered pair.
// The opposite displacement reverses the sign of its vector adjoint.
template <bool Paired = false>
HD inline void differentiate(const Model &m, const Edge &e, Site *sites,
                             Result *res, bool virial = true) {
  Site &s = sites[e.i];
  double r = distance(e);
  if (r >= m.cutoff)
    return;
  double energy = 0, dr = 0, tangent[3] = {};
  Basis prior(r, m.cutoff, m.b);
  for (int k = 0; k < m.b; ++k) {
    double w = .5 * m.pair[e.a][e.b][k] * prior.value(k);
    energy += w * prior.fc;
    dr += prior.deriv(k, w);
  }
  if (m.core && r < .75) {
    double t = .75 - r;
    energy += 10 * t * t * t * t;
    dr -= 40 * t * t * t;
  }
  if (Paired) {
    add(sites[e.j].energy, energy);
    dr *= 2;
  }
  add(s.energy, energy);
  if (r < m.c) {
    Basis b(r, m.c, m.k);
    double explicit_term = 0;
    if (m.angular == 2)
      for (int j = 0; j < m.w; ++j)
        explicit_term += .01 * s.dm[j] * sites[e.j].h[j];
    if (Paired && m.angular == 2)
      for (int j = 0; j < m.w; j++)
        explicit_term += .01 * sites[e.j].dm[j] * s.h[j];
    for (int k = 0; k < m.k; ++k) {
      int id = e.b * m.k + k, opposite = e.a * m.k + k;
      double v = b.value(k), proj = 0, ds = s.ds[id];
      if (Paired)
        ds += sites[e.j].ds[opposite];
      if (m.angular) {
        double dv[3];
        for (int j = 0; j < 3; j++) {
          dv[j] = s.dv[id][j];
          if (Paired)
            dv[j] -= sites[e.j].dv[opposite][j];
          proj += dv[j] * e.v[j] / r;
        }
        for (int j = 0; j < 3; ++j)
          tangent[j] += v * b.fc * (dv[j] - proj * e.v[j] / r) / r;
      }
      dr += (ds + proj + explicit_term) * b.deriv(k, v);
    }
  }
  for (int j = 0; j < 3; ++j) {
    double g = dr * e.v[j] / r + tangent[j];
#ifdef __CUDACC__
    add(res[e.i].force[j], g);
    add(res[e.j].force[j], -g);
#else
#pragma omp atomic update
    res[e.i].force[j] += g;
#pragma omp atomic update
    res[e.j].force[j] -= g;
#endif
    if (virial)
      for (int k = 0; k < 3; ++k)
        add(res[e.i].vir[3 * k + j], -e.v[k] * g);
  }
}
#ifdef USE_CUDA
struct GPU;
void resident(GPU *&, const Model &, const std::vector<int> &, double *,
              double *, const double *, double *, double, double, int, double,
              int, double, int, int, int, double);
unsigned long long allocated(const GPU *);
void release(GPU *);
void evaluate(GPU *&, const Model &, const std::vector<int> &, const double *,
              const std::vector<Edge> *, Result *, double &, int);
#endif
} // namespace compact

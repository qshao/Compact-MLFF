#include "cmlff.h"
#include "math.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <memory>
#include <openssl/sha.h>
#include <sstream>
#include <stdexcept>
using namespace compact;
namespace {
thread_local std::string error;
void require(bool ok, const char *s) {
  if (!ok)
    throw std::invalid_argument(s);
}
void load(Model &m, const char *path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(file && file.tellg() > 0 && file.tellg() < 4194304,
          "Invalid file size or path");
  file.seekg(0);
  std::string line;
  std::getline(file, line);
  std::string body((std::istreambuf_iterator<char>(file)), {});
  unsigned char digest[32];
  SHA256(reinterpret_cast<const unsigned char *>(body.data()), body.size(),
         digest);
  std::ostringstream header;
  header << "CMLFF1 " << std::hex << std::setfill('0');
  for (auto c : digest)
    header << std::setw(2) << int(c);
  require(line == header.str(), "Version or checksum mismatch");
  std::istringstream in(body);
  in.imbue(std::locale::classic());
  in >> m.periodic >> m.ns >> m.b >> m.angular >> m.w >> m.depth >> m.k >>
      m.core >> m.cutoff >> m.c;
  require(in && m.ns >= 1 && m.ns <= S && m.b >= 2 && m.b <= K && m.k >= 2 &&
              m.k <= K / m.ns && m.angular >= 0 && m.angular <= 2 &&
              m.core >= 0 && m.core <= 1 && m.w >= 1 && m.w <= H &&
              m.depth >= 1 && m.depth <= 2 && m.periodic >= 0 &&
              m.periodic <= 1 && m.c > 0 && m.c <= m.cutoff &&
              m.cutoff >= .75 && m.cutoff < 100,
          "Unsupported architecture");
  for (int a = 0; a < m.ns; ++a) {
    in >> m.z[a] >> m.count[a];
    require(in && m.z[a] > (a ? m.z[a - 1] : 0) && m.z[a] <= 118 &&
                m.count[a] > 0 && m.count[a] <= 1000000,
            "Invalid elements");
  }
  auto read = [&](double &v) {
    require(bool(in >> v) && std::isfinite(v), "Invalid weight");
  };
  read(m.offset);
  for (int a = 0; a < m.ns; ++a)
    for (int b = a; b < m.ns; ++b)
      for (int k = 0; k < m.b; ++k) {
        read(m.pair[a][b][k]);
        m.pair[b][a][k] = m.pair[a][b][k];
      }
  auto row = [&](double *p, int n, bool quantize) {
    double maxval = 0;
    for (int i = 0; i < n; ++i) {
      read(p[i]);
      maxval = std::max(maxval, std::abs(p[i]));
    }
    if (quantize && m.mode == 2 && maxval > 0)
      for (int i = 0; i < n; ++i)
        p[i] = std::round(p[i] / maxval * 127) * (maxval / 127);
  };
  for (int i = 0; i < m.w; ++i)
    row(m.w0[i], m.inputs(), true);
  row(m.b0, m.w, false);
  if (m.depth == 2) {
    for (int i = 0; i < m.w; ++i)
      row(m.w1[i], m.w, true);
    row(m.b1, m.w, false);
  }
  if (m.angular == 2) {
    for (int i = 0; i < m.w; ++i)
      row(m.update[i], 2 * m.w, true);
    row(m.bias, m.w, false);
  }
  row(m.out, m.w, true);
  std::string token;
  in >> token;
  require(token == "META", "Malformed payload");
}
struct Pair {
  int j;
  double shift[3];
};
} // namespace
struct cmlff_context {
  Model m{};
  int gpu, threads;
  std::vector<double> anchor;
  std::array<double, 9> cell{};
  std::vector<Pair> pairs;
  std::vector<int> start;
#ifdef USE_CUDA
  GPU *buffer = nullptr;
  bool uploaded = false;
  ~cmlff_context() { release(buffer); }
#endif
  void neighbors(int n, const double *x, const double *h) {
    bool rebuild = anchor.size() != size_t(3 * n) ||
                   !std::equal(cell.begin(), cell.end(), h);
    for (int i = 0; i < n && !rebuild; ++i) {
      double d2 = 0;
      for (int k = 3 * i; k < 3 * i + 3; ++k) {
        double d = x[k] - anchor[k];
        d2 += d * d;
      }
      rebuild = d2 >= .0625;
    }
    if (!rebuild)
      return;
    anchor.clear();
#ifdef USE_CUDA
    uploaded = false;
#endif
    double inv[9] = {}, span[3] = {};
    bool multi = false;
    double radius = m.cutoff + .5;
    if (m.periodic) {
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          auto a = [&](int u, int v) {
            return h[3 * ((i + u) % 3) + (j + v) % 3];
          };
          inv[3 * i + j] = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
        }
      double vol = 0;
      for (int k = 0; k < 3; ++k)
        vol += h[k] * inv[k];
      require(std::isfinite(vol) && std::abs(vol) > 1e-8, "Singular cell");
      for (double &v : inv)
        v /= vol;
      for (int i = 0; i < 3; ++i) {
        double norm = 0;
        for (int j = 3 * i; j < 3 * i + 3; ++j)
          norm += inv[j] * inv[j];
        span[i] = radius * std::sqrt(norm);
        require(span[i] < 12, "Excessive periodic image range");
        multi |= span[i] >= .5;
      }
    }
    start.resize(n + 1);
    pairs.clear();
    for (int i = 0; i < n; ++i) {
      start[i] = int(pairs.size());
      for (int j = 0; j < n; ++j)
        if (i != j || multi) {
          Pair p{j, {}};
          double d[3], r2 = 0;
          for (int k = 0; k < 3; ++k)
            d[k] = x[3 * j + k] - x[3 * i + k];
          // A close image must lie within radius times each reciprocal norm.
          if (multi) {
            long lo[3], hi[3];
            for (int k = 0; k < 3; ++k) {
              double center = 0;
              for (int l = 0; l < 3; ++l)
                center -= d[l] * inv[3 * k + l];
              lo[k] = long(std::ceil(center - span[k]));
              hi[k] = long(std::floor(center + span[k]));
            }
            for (long l = lo[0]; l <= hi[0]; ++l)
              for (long u = lo[1]; u <= hi[1]; ++u)
                for (long v = lo[2]; v <= hi[2]; ++v) {
                  if (i == j && !l && !u && !v)
                    continue;
                  r2 = 0;
                  for (int k = 0; k < 3; ++k) {
                    p.shift[k] = l * h[k] + u * h[k + 3] + v * h[k + 6];
                    double dx = d[k] + p.shift[k];
                    r2 += dx * dx;
                  }
                  if (r2 < radius * radius) {
                    require(pairs.size() < 20000000, "Excessive edge count");
                    pairs.push_back(p);
                  }
                }
            continue;
          }
          if (m.periodic)
            for (int l = 0; l < 9; l += 3) {
              double b = std::nearbyint(d[0] * inv[l] + d[1] * inv[l + 1] +
                                        d[2] * inv[l + 2]);
              for (int k = 0; k < 3; ++k)
                p.shift[k] -= b * h[l + k];
            }
          for (int k = 0; k < 3; ++k) {
            double v = d[k] + p.shift[k];
            r2 += v * v;
          }
          if (r2 < radius * radius) {
            require(pairs.size() < 20000000, "Excessive edge count");
            pairs.push_back(p);
          }
        }
    }
    start[n] = int(pairs.size());
    std::copy(h, h + 9, cell.begin());
    anchor.assign(x, x + 3 * n);
  }
  int local_size = -1, total_size = -1;
  std::vector<Result> res;
  std::vector<Edge> edges;
  std::vector<Site> site;
  void run(int n, const int *elements, const double *x, const double *h, int p,
           double *energy, double *f, double *v) {
    require(p == m.periodic && n > 0 && n <= 40000 && elements && x && h &&
                energy && f && v,
            "Invalid shape, buffer or PBC");
    for (int i = 0; i < 3 * n; ++i)
      require(std::abs(x[i]) < 1e9, "Invalid coordinates");
    for (int i = 0; i < 9; ++i)
      require(std::abs(h[i]) < 1e9, "Invalid cell");
    std::vector<int> z(n);
    int count[S] = {};
    for (int i = 0; i < n; ++i) {
      z[i] = int(std::find(m.z, m.z + m.ns, elements[i]) - m.z);
      require(z[i] < m.ns, "Unknown species");
      ++count[z[i]];
    }
    for (int i = 0; i < m.ns; ++i)
      require(p ? long(count[i]) * m.count[0] == long(count[0]) * m.count[i]
                : count[i] == m.count[i],
              "Wrong composition");
    if (local_size != -1) {
      anchor.clear();
      local_size = -1;
    }
    neighbors(n, x, h);
    evaluate_list(n, z, x, energy, f, v);
  }
  void evaluate_list(int n, const std::vector<int> &z, const double *x,
                     double *energy, double *f, double *v) {
    res.assign(z.size(), Result{});
    double sum = 0;
#ifdef USE_CUDA
    if (gpu) {
      // Transfer indices and periodic shifts only when the Verlet list changes.
      std::vector<Edge> links;
      if (!uploaded) {
        links.resize(pairs.size());
        for (int i = 0; i < n; ++i)
          for (int t = start[i]; t < start[i + 1]; ++t) {
            const Pair &p = pairs[t];
            links[t] = {i, p.j, 0, 0, {p.shift[0], p.shift[1], p.shift[2]}};
          }
      }
      evaluate(buffer, m, z, x, uploaded ? nullptr : &links, res.data(), sum,
               n);
      uploaded = true;
    } else
#endif
    {
      edges.resize(pairs.size());

      int bad = 0;
#pragma omp parallel for num_threads(threads) reduction(| : bad)
      for (int i = 0; i < n; ++i)
        for (int t = start[i]; t < start[i + 1]; ++t) {
          int j = pairs[t].j;
          Edge &e = edges[t];
          e = {i, j, z[i], z[j], {}};
          for (int k = 0; k < 3; ++k)
            e.v[k] = x[3 * j + k] - x[3 * i + k] + pairs[t].shift[k];
          if (distance(e) < .35)
            bad = 1;
        }
      require(!bad, "Atomic overlap");
      site.assign(n, Site{});
#pragma omp parallel for num_threads(threads)
      for (int i = 0; i < n; ++i) {
        for (int t = start[i]; t < start[i + 1]; ++t)
          describe(m, edges[t], site[i]);
        site_step(m, z[i], site[i], 1);
      }
      if (m.angular == 2) {
        for (int step : {2, 4}) {
#pragma omp parallel for num_threads(threads)
          for (int i = 0; i < n; ++i) {
            for (int t = start[i]; t < start[i + 1]; ++t)
              exchange(m, edges[t], site.data(), step == 4);
            site_step(m, z[i], site[i], step + 1);
          }
        }
      }
#pragma omp parallel for num_threads(threads) reduction(+ : sum)
      for (int i = 0; i < n; ++i) {
        Site &s = site[i];
        for (int t = start[i]; t < start[i + 1]; ++t)
          differentiate(m, edges[t], site.data(), res.data());
        sum += s.energy;
      }
    }
    *energy = sum + n * m.offset;
    require(std::isfinite(*energy), "Invalid energy");
    std::fill(v, v + 9, 0.);
    for (size_t i = 0; i < z.size(); ++i) {
      for (int k = 0; k < 3; ++k) {
        f[3 * i + k] = res[i].force[k];
        require(std::isfinite(f[3 * i + k]), "Invalid force");
      }
      for (int k = 0; k < 9; ++k)
        v[k] += res[i].vir[k];
    }
    for (int k = 0; k < 9; ++k)
      require(std::isfinite(v[k]), "Invalid virial");
  }
};
int cmlff_version() { return 1; }
const char *cmlff_error() { return error.c_str(); }
cmlff_context *cmlff_load(const char *path, int gpu, int mode, int threads) {
  try {
    require(path && gpu >= 0 && gpu <= 1 && mode >= 0 && mode <= 2 &&
                threads >= 1 && threads <= 256,
            "Invalid runtime options");
#ifndef USE_CUDA
    require(!gpu, "Rebuild with CUDA enabled");
#endif
    auto c = std::make_unique<cmlff_context>();
    c->gpu = gpu;
    c->m.mode = mode;
    c->threads = threads;
    load(c->m, path);
    return c.release();
  } catch (const std::exception &e) {
    error = e.what();
    return nullptr;
  }
}
int cmlff_compute(cmlff_context *c, int n, const int *z, const double *x,
                  const double *h, int p, double *energy, double *f,
                  double *v) {
  try {
    require(c, "Missing context");
    c->run(n, z, x, h, p, energy, f, v);
    return 0;
  } catch (const std::exception &e) {
    error = e.what();
    return -1;
  }
}
void cmlff_free(cmlff_context *c) { delete c; }

unsigned long long cmlff_device_bytes(const cmlff_context *c) {
#ifdef USE_CUDA
  if (c)
    return allocated(c->buffer);
#endif
  return 0;
}

double cmlff_global_cutoff(const cmlff_context *c) {
  return c && c->m.periodic ? c->m.cutoff : 0.;
}
double cmlff_cutoff(const cmlff_context *c) {
  return c && c->m.periodic && c->m.angular != 2 ? c->m.cutoff : 0.;
}
int cmlff_composition(const cmlff_context *c, const int *counts) {
  if (!c || !counts)
    return -1;
  auto &m = c->m;
  for (int k = 1; k <= 118; k++) {
    int i = int(std::find(m.z, m.z + m.ns, k) - m.z);
    if (i == m.ns ? counts[k] != 0
                  : (counts[k] <= 0 || 1LL * counts[k] * m.count[0] !=
                                           1LL * counts[m.z[0]] * m.count[i]))
      return -1;
  }
  return 0;
}
static int evaluate_domain(cmlff_context *c, int owned, int total,
                           const int *elements, const double *x, const int *off,
                           const int *idx, const int *owner, double *energy,
                           double *f, double *v, bool messages) {
  try {
    require((messages ? (cmlff_global_cutoff(c) > 0 && c->m.angular == 2 &&
                         owned <= 40000)
                      : cmlff_cutoff(c) > 0) &&
                owned > 0 && owned <= total && total <= 2000000 && elements &&
                x && energy && f && v,
            "Invalid domain or unsupported model");
    std::vector<int> z(total);
    for (int i = 0; i < total; i++) {
      z[i] = int(std::find(c->m.z, c->m.z + c->m.ns, elements[i]) - c->m.z);
      require(z[i] < c->m.ns, "Unknown species");
      for (int k = 0; k < 3; k++)
        require(std::abs(x[3 * i + k]) < 1e9, "Invalid coordinate");
    }
    if (messages) {
      int counts[119] = {};
      for (int i = 0; i < owned; i++)
        counts[elements[i]]++;
      require(!cmlff_composition(c, counts), "Unsupported message composition");
    }
    if (off) {
      c->local_size = -1;
      c->anchor.clear();
      require(off[0] == 0 && off[owned] >= 0 && off[owned] <= 20000000 &&
                  (!off[owned] || idx),
              "Invalid neighbor count");
      c->start.assign(off, off + owned + 1);
      c->pairs.clear();
      for (int i = 0; i < owned; i++) {
        require(off[i] <= off[i + 1] && off[i + 1] <= off[owned],
                "Invalid row");
        for (int j = off[i]; j < off[i + 1]; j++) {
          require(idx[j] >= 0 && idx[j] < total && idx[j] != i,
                  "Invalid neighbor");
          int image = idx[j];
          Pair pair{image, {}};
          if (messages && image >= owned) {
            require(owner && owner[image] >= 0 && owner[image] < owned,
                    "Missing periodic owner");
            pair.j = owner[image];
            require(z[image] == z[pair.j], "Image species mismatch");
            for (int k = 0; k < 3; k++)
              pair.shift[k] = x[3 * image + k] - x[3 * pair.j + k];
          }
          c->pairs.push_back(pair);
        }
      }
      c->local_size = owned;
      c->total_size = total;
#ifdef USE_CUDA
      c->uploaded = false;
#endif
    }
    require(c->local_size == owned && c->total_size == total,
            "Missing domain rebuild");
    // Every image shares the hidden state of its owner. Collect forces
    // directly there so LAMMPS reverse communication sees zero ghost force.
    if (messages)
      z.resize(owned);
    c->evaluate_list(owned, z, x, energy, f, v);
    if (messages)
      std::fill(f + 3 * owned, f + 3 * total, 0.);
    return 0;
  } catch (const std::exception &e) {
    error = e.what();
    return -1;
  }
}

int cmlff_local(cmlff_context *c, int owned, int total, const int *elements,
                const double *x, const int *off, const int *idx, double *energy,
                double *f, double *v) {
  return evaluate_domain(c, owned, total, elements, x, off, idx, nullptr,
                         energy, f, v, false);
}
int cmlff_message_list(cmlff_context *c, int owned, int total,
                       const int *elements, const double *x, const int *off,
                       const int *idx, const int *owner, double *energy,
                       double *f, double *v) {
  return evaluate_domain(c, owned, total, elements, x, off, idx, owner, energy,
                         f, v, true);
}

int cmlff_nve(cmlff_context *c, int n, const int *z, double *x, double *v,
              const double *mass, const double *box, double dt, double factor,
              int steps) {
  if (!box) {
    error = "Missing box";
    return -1;
  }
  double h[6] = {box[0], box[1], box[2], 0, 0, 0};
  return cmlff_md(c, n, z, x, v, mass, h, dt, factor, steps, 0, 0, 0, 1, 0);
}
int cmlff_md(cmlff_context *c, int n, const int *z, double *x, double *v,
             const double *mass, double *box, double dt, double factor,
             int steps, double temp, int baro, double pressure, int seed,
             int graph) {
  return cmlff_md_ex(c, n, z, x, v, mass, box, dt, factor, steps, temp, baro,
                     pressure, seed, graph, 0, .5);
}
int cmlff_md_ex(cmlff_context *c, int n, const int *z, double *x, double *v,
                const double *mass, double *box, double dt, double factor,
                int steps, double temp, int baro, double pressure, int seed,
                int graph, int kernel, double skin) {
  try {
#ifdef USE_CUDA
    require(kernel >= 0 && kernel <= 4 &&
                (skin == .3 || skin == .5 || skin == .8),
            "Invalid resident kernel or skin");
    require(seed > 0 && std::isfinite(temp) && temp >= 0 &&
                std::isfinite(pressure) &&
                (baro == 0 || (baro == 1 && temp > 0 && steps % 10 == 0)) &&
                (graph == 0 || graph == 1),
            "Invalid ensemble");
    require(cmlff_global_cutoff(c) > 0 && c->gpu &&
                c->m.mode != CMLFF_INT8_WEIGHTS && n >= 2 && n <= 40000 && z &&
                x && v && mass && box && dt > 0 && dt < 1 && factor > 0 &&
                std::isfinite(factor) && steps > 0 && steps <= 100000,
            "Invalid CUDA MD block");
    for (int k = 0; k < 3; k++)
      require(box[k] > 2 * (c->m.cutoff + skin) && box[k] < 1e9,
              "Box must exceed twice cutoff plus skin");
    int counts[119] = {};
    std::vector<int> species(n);
    for (int i = 0; i < n; i++) {
      require(z[i] >= 1 && z[i] <= 118 && mass[i] > 0 && std::isfinite(mass[i]),
              "Invalid mass or element");
      counts[z[i]]++;
      species[i] = int(std::find(c->m.z, c->m.z + c->m.ns, z[i]) - c->m.z);
      for (int k = 3 * i; k < 3 * i + 3; k++)
        require(std::abs(x[k]) < 1e9 && std::abs(v[k]) < 1e9,
                "Invalid NVE input");
    }
    require(!cmlff_composition(c, counts), "Unsupported composition");
    resident(c->buffer, c->m, species, x, v, mass, box, dt, factor, steps, temp,
             baro, pressure, seed, graph, kernel, skin);
    return 0;
#else
    throw std::invalid_argument("Rebuild with CUDA");
#endif
  } catch (const std::exception &e) {
    error = e.what();
    return -1;
  }
}

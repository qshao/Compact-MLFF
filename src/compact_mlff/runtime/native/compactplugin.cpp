// Native LAMMPS pair style. LAMMPS handles halo exchange and reverse forces.
#include "atom.h"
#include "cmlff.h"
#include "command.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "lammpsplugin.h"
#include "memory.h"
#include "modify.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "pair.h"
#include "update.h"
#include "utils.h"
#include "version.h"
#include <array>
#include <chrono>
#include <unordered_map>
#ifdef PLUGIN_CUDA
#include <cuda_runtime_api.h>
#endif
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <vector>

namespace {
using namespace LAMMPS_NS;
int element(const char *name) {
  std::istringstream names(
      "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
      "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb "
      "Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re "
      "Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es "
      "Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og");
  std::string s;
  for (int z = 1; names >> s; z++)
    if (s == name || std::to_string(z) == name)
      return z;
  return 0;
}
class Compact final : public Pair {
  cmlff_context *model = nullptr;
  int gpu = 0, mode = CMLFF_DOUBLE;
  std::vector<int> species, z, offsets, ids;
  std::vector<double> f;
  std::vector<int> owners;
  std::array<double, 6> image_cell{};
  // One rank owns every physical atom, including the origin of every ghost.
  void map_images(int n, int total) {
    std::unordered_map<tagint, int> local;
    local.reserve(n);
    owners.resize(total);
    for (int i = 0; i < n; i++) {
      if (!local.emplace(atom->tag[i], i).second)
        error->one(FLERR, "Duplicate Compact-MLFF atom tag");
      owners[i] = i;
    }
    for (int i = n; i < total; i++) {
      auto it = local.find(atom->tag[i]);
      if (it == local.end())
        error->one(FLERR, "Missing Compact-MLFF periodic image owner");
      owners[i] = it->second;
    }
    std::copy_n(domain->h, 6, image_cell.begin());
  }

public:
  explicit Compact(LAMMPS *l) : Pair(l) {
    single_enable = 0;
    restartinfo = 0;
    manybody_flag = 1;
    no_virial_fdotr_compute = 1;
  }
  ~Compact() override {
    cmlff_free(model);
    if (allocated) {
      memory->destroy(setflag);
      memory->destroy(cutsq);
    }
  }
  void settings(int n, char **arg) override {
    if ((n != 1 && (n != 2 || strcmp(arg[1], "mixed"))) ||
        (strcmp(arg[0], "cpu") && strcmp(arg[0], "cuda")))
      error->all(FLERR, "Use pair_style compactmlff cpu|cuda [mixed]");
    mode = n == 2 ? CMLFF_MIXED : CMLFF_DOUBLE;
    gpu = !strcmp(arg[0], "cuda");
    if (gpu) {
      // Require one explicitly masked physical device per rank on each host.
#ifdef PLUGIN_CUDA
      int visible = 0;
      cudaDeviceProp props{};
      if (cudaGetDeviceCount(&visible) != cudaSuccess || visible != 1 ||
          cudaGetDeviceProperties(&props, 0) != cudaSuccess)
        error->one(FLERR, "Mask exactly one CUDA device per rank");
      MPI_Comm node;
      MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
      int count;
      MPI_Comm_size(node, &count);
      std::vector<cudaUUID_t> masks(count);
      MPI_Allgather(&props.uuid, sizeof(cudaUUID_t), MPI_BYTE, masks.data(),
                    sizeof(cudaUUID_t), MPI_BYTE, node);
      MPI_Comm_free(&node);
      if (std::count_if(masks.begin(), masks.end(), [&](const auto &u) {
            return !memcmp(&u, &props.uuid, sizeof(u));
          }) > 1)
        error->one(FLERR, "Multiple local ranks on one GPU");
#else
      error->all(FLERR, "Rebuild with CUDA enabled");
#endif
    }
  }
  void coeff(int n, char **arg) override {
    int size = atom->ntypes + 1;
    if (n != size + 2 || strcmp(arg[0], "*") || strcmp(arg[1], "*"))
      error->all(FLERR, "Use pair_coeff * * model.cmlff element ...");
    if (!allocated) {
      memory->create(setflag, size, size, "compact:setflag");
      memory->create(cutsq, size, size, "compact:cutsq");
      allocated = 1;
    }
    species.resize(size);
    for (int i = 1; i < size; i++) {
      species[i] = element(arg[i + 2]);
      if (!species[i])
        error->all(FLERR, "Unknown element");
      for (int j = i; j < size; j++)
        setflag[i][j] = 1;
    }
    cmlff_free(model);
    model = cmlff_load(arg[2], gpu, mode, 1);
    if (!model)
      error->one(FLERR, "Compact-MLFF load failed: {}", cmlff_error());
    int ranks;
    MPI_Comm_size(world, &ranks);
    if (!cmlff_global_cutoff(model) || (!cmlff_cutoff(model) && ranks != 1))
      error->all(
          FLERR,
          "Require periodic model and a single rank for message passing");
    offsets.clear();
  }
  double init_one(int, int) override { return cmlff_global_cutoff(model); }
  void init_style() override {
    if (strcmp(update->unit_style, "metal") ||
        strcmp(atom->atom_style, "atomic") || !domain->xperiodic ||
        !domain->yperiodic || !domain->zperiodic || !force->newton_pair ||
        neighbor->exclude || neighbor->includegroup || domain->dimension != 3 ||
        force->pair != this)
      error->all(FLERR, "Require standalone atomic 3D periodic metal units, "
                        "newton on, no exclusions");
    neighbor->add_request(this, NeighConst::REQ_FULL);
    offsets.clear();
  }
  void advance(int steps, double temp, int baro, double pressure, int seed,
               int graph, int kernel = 0, double skin = .5) {
    int n = atom->nlocal;
    if (!gpu || !model || species.size() != size_t(atom->ntypes + 1) ||
        n != atom->natoms || n < 2 || modify->nfix ||
        strcmp(update->unit_style, "metal") ||
        strcmp(atom->atom_style, "atomic") || !domain->xperiodic ||
        !domain->yperiodic || !domain->zperiodic || domain->dimension != 3 ||
        steps <= 0 || steps > 100000)
      error->all(FLERR, "compact_nve requires one CUDA rank, periodic "
                        "atomic metal box, no fixes and 1..100000 steps");
    std::vector<double> masses(n);
    z.resize(n);
    for (int i = 0; i < n; i++) {
      z[i] = species[atom->type[i]];
      masses[i] = atom->mass[atom->type[i]];
    }
    auto begin = std::chrono::steady_clock::now();
    double h[6] = {domain->prd[0], domain->prd[1], domain->prd[2],
                   domain->xy,     domain->xz,     domain->yz};
    // MC volume proposals scale positions relative to the box origin.
    std::vector<double> coords(3 * n);
    for (int i = 0; i < 3 * n; ++i)
      coords[i] = atom->x[i / 3][i % 3] - domain->boxlo[i % 3];
    if (cmlff_md_ex(model, n, z.data(), coords.data(), atom->v[0],
                    masses.data(), h, update->dt, force->ftm2v, steps, temp,
                    baro, pressure, seed, graph, kernel, skin))
      error->all(FLERR, "CUDA integration failure: {}", cmlff_error());
    for (int i = 0; i < 3 * n; ++i)
      atom->x[i / 3][i % 3] = coords[i] + domain->boxlo[i % 3];
    if (baro) {
      for (int k = 0; k < 3; k++)
        domain->boxhi[k] = domain->boxlo[k] + h[k];
      domain->xy = h[3];
      domain->xz = h[4];
      domain->yz = h[5];
      domain->set_global_box();
      domain->set_local_box();
    }
    for (int i = 0; i < n; i++)
      domain->remap(atom->x[i], atom->image[i]);
    offsets.clear();
    update->reset_timestep(update->ntimestep + steps, true);
    double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
            .count();
    utils::logmesg(lmp, "Compact resident {} {} timesteps/s\n",
                   baro ? "NPT" : (temp > 0 ? "NVT" : "NVE"), steps / elapsed);
  }
  void compute(int ef, int vf) override {
    ev_init(ef, vf);
    if (eflag_atom || vflag_atom || cvflag_atom)
      error->all(FLERR, "Compact-MLFF provides global energy and virial only");
    int n = atom->nlocal, total = n + atom->nghost;
    if (list->inum != n || atom->natoms > 2000000000)
      error->one(FLERR, "Incomplete full list or oversized system");
    int counts[119] = {};
    z.resize(total);
    for (int i = 0; i < total; i++) {
      z[i] = species[atom->type[i]];
      if (i < n)
        counts[z[i]]++;
    }
    MPI_Allreduce(MPI_IN_PLACE, counts, 119, MPI_INT, MPI_SUM, world);
    if (cmlff_composition(model, counts))
      error->all(FLERR, "Unsupported composition");
    if (!n) {
      offsets.clear();
      return;
    }
    bool message = !cmlff_cutoff(model);
    bool use_images = message && atom->tag_enable;
    bool rebuild = neighbor->ago == 0 || offsets.size() != size_t(n + 1) ||
                   (use_images && (owners.size() != size_t(total) ||
                                   !std::equal(image_cell.begin(),
                                               image_cell.end(), domain->h)));
    if (use_images && rebuild)
      map_images(n, total);
    if (rebuild && (!message || use_images)) {
      offsets.resize(n + 1);
      ids.clear();
      for (int i = 0; i < n; i++) {
        offsets[i] = ids.size();
        for (int j = 0; j < list->numneigh[i]; j++) {
          if (ids.size() >= 20000000)
            error->one(FLERR, "Excessive neighbor count");
          ids.push_back(list->firstneigh[i][j] & NEIGHMASK);
        }
      }
      offsets[n] = ids.size();
    }
    f.resize(3 * total);
    double e, v[9];
    if (use_images) {
      if (cmlff_message_list(model, n, total, z.data(), atom->x[0],
                             rebuild ? offsets.data() : nullptr, ids.data(),
                             owners.data(), &e, f.data(), v))
        error->one(FLERR, "Compact image list failed: {}", cmlff_error());
    } else if (message) {
      offsets.clear();
      // Complete graph on one rank. Periodic images come from the cell.
      double h[9] = {domain->prd[0], 0, 0,          domain->xy,
                     domain->prd[1], 0, domain->xz, domain->yz,
                     domain->prd[2]};
      std::fill(f.begin(), f.end(), 0.);
      if (cmlff_compute(model, n, z.data(), atom->x[0], h, 1, &e, f.data(), v))
        error->one(FLERR, "Compact global evaluation failed: {}",
                   cmlff_error());
    } else if (cmlff_local(model, n, total, z.data(), atom->x[0],
                           rebuild ? offsets.data() : nullptr, ids.data(), &e,
                           f.data(), v))
      error->one(FLERR, "Compact-MLFF evaluation failed: {}", cmlff_error());
    for (int i = 0; i < total; i++)
      for (int k = 0; k < 3; k++)
        atom->f[i][k] += f[3 * i + k];
    if (eflag_global)
      eng_vdwl += e;
    if (vflag_global) {
      for (int k = 0; k < 3; k++)
        virial[k] += v[4 * k];
      virial[3] += (v[1] + v[3]) / 2;
      virial[4] += (v[2] + v[6]) / 2;
      virial[5] += (v[5] + v[7]) / 2;
    }
  }
};
class Block final : public Command {
public:
  using Command::Command;
  void command(int n, char **args) override {
    int size;
    MPI_Comm_size(world, &size);
    auto *pair = dynamic_cast<Compact *>(force->pair);
    if ((n != 1 && n != 6 && n != 8) || size != 1 || !pair ||
        !domain->box_exist || !atom->mass)
      error->all(
          FLERR,
          "Require compact_nve steps with one configured compactmlff rank");
    auto integer = [&](int i) {
      return utils::inumeric(FLERR, args[i], false, lmp);
    };
    auto real = [&](int i) {
      return utils::numeric(FLERR, args[i], false, lmp);
    };
    if (n == 1)
      pair->advance(integer(0), 0, 0, 0, 1, 0);
    else
      pair->advance(integer(0), real(1), integer(2), real(3), integer(4),
                    integer(5), n == 8 ? integer(6) : 0, n == 8 ? real(7) : .5);
  }
};
void *create_block(void *l) {
  return static_cast<Command *>(new Block(static_cast<LAMMPS *>(l)));
}
void *create_pair(void *l) {
  return static_cast<Pair *>(new Compact(static_cast<LAMMPS *>(l)));
}
} // namespace
extern "C" void lammpsplugin_init(void *lmp, void *handle, void *reg) {
  lammpsplugin_t p{};
  p.version = LAMMPS_VERSION;
  p.style = "pair";
  p.name = "compactmlff";
  p.info = "Compact-MLFF domain-decomposed pair style";
  p.author = "Compact-MLFF contributors";
  p.creator.v1 = create_pair;
  p.handle = handle;
  reinterpret_cast<lammpsplugin_regfunc>(reg)(&p, lmp);
  p.style = "command";
  p.name = "compact_nve";
  p.info = "Compact-MLFF single-GPU NVE";
  p.creator.v1 = create_block;
  reinterpret_cast<lammpsplugin_regfunc>(reg)(&p, lmp);
  p.name = "compact_md";
  p.info = "Compact-MLFF CUDA ensembles";
  reinterpret_cast<lammpsplugin_regfunc>(reg)(&p, lmp);
}

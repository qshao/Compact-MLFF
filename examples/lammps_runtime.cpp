// Link to the LAMMPS library (SMALLBIG). Single-rank, periodic, metal units.
// The setup file defines the atoms and masses, without other interactions.
// The run file supplies the integrator and diagnostics. Both are trusted
// inputs.
#include "cmlff.h"
#include <cstdio>
#include <cstdlib>
#include <library.h>
#include <string>
#include <vector>
struct External {
  void *lmp;
  cmlff_context *model;
  std::vector<int> mapping;
  static void compute(void *arg, int64_t, int n, int *, double **x,
                      double **f) {
    auto &ctx = *static_cast<External *>(arg);
    auto *types = static_cast<int *>(lammps_extract_atom(ctx.lmp, "type"));
    double lo[3], hi[3], xy, yz, xz;
    int flags[3], box;
    lammps_extract_box(ctx.lmp, lo, hi, &xy, &yz, &xz, flags, &box);
    if (!flags[0] || !flags[1] || !flags[2] ||
        n != lammps_get_natoms(ctx.lmp)) {
      std::fprintf(stderr, "Single rank and full periodicity required\n");
      std::exit(2);
    }
    double cell[9] = {hi[0] - lo[0], 0, 0, xy, hi[1] - lo[1], 0, xz, yz,
                      hi[2] - lo[2]};
    std::vector<int> z(n);
    std::vector<double> xyz(n * 3), force(n * 3);
    for (int i = 0; i < n; ++i) {
      if (types[i] < 1 || types[i] > int(ctx.mapping.size()))
        std::exit(3);
      z[i] = ctx.mapping[types[i] - 1];
      for (int j = 0; j < 3; ++j)
        xyz[3 * i + j] = x[i][j];
    }
    double e, v[9];
    if (cmlff_compute(ctx.model, n, z.data(), xyz.data(), cell, 1, &e,
                      force.data(), v)) {
      std::fprintf(stderr, "%s\n", cmlff_error());
      std::exit(4);
    }
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < 3; ++j)
        f[i][j] = force[3 * i + j];
    double vir[6] = {v[0],
                     v[4],
                     v[8],
                     (v[1] + v[3]) / 2,
                     (v[2] + v[6]) / 2,
                     (v[5] + v[7]) / 2};
    lammps_fix_external_set_energy_global(ctx.lmp, "compact", e);
    lammps_fix_external_set_virial_global(ctx.lmp, "compact", vir);
  }
};
int main(int argc, char **argv) {
  if (argc < 6 ||
      !(std::string(argv[2]) == "cpu" || std::string(argv[2]) == "cuda")) {
    std::fprintf(
        stderr,
        "Usage: cmlff-lmp model.cmlff cpu|cuda setup.in run.in Z1 [Z2 ...]\n");
    return 1;
  }
  External ctx{};
  ctx.model =
      cmlff_load(argv[1], std::string(argv[2]) == "cuda", CMLFF_DOUBLE, 1);
  if (!ctx.model) {
    std::fprintf(stderr, "%s\n", cmlff_error());
    return 2;
  }
  for (int i = 5; i < argc; ++i)
    ctx.mapping.push_back(std::stoi(argv[i]));
  ctx.lmp = lammps_open_no_mpi(0, nullptr, nullptr);
  lammps_commands_string(ctx.lmp,
                         "units metal\natom_style atomic\nboundary p p p\n");
  lammps_file(ctx.lmp, argv[3]);
  lammps_commands_string(
      ctx.lmp, "pair_style zero 1.0\npair_coeff * *\nfix compact all external "
               "pf/callback 1 1\nfix_modify compact energy yes virial yes\n");
  lammps_set_fix_external_callback(ctx.lmp, "compact", External::compute, &ctx);
  lammps_file(ctx.lmp, argv[4]);
  lammps_close(ctx.lmp);
  cmlff_free(ctx.model);
  return 0;
}

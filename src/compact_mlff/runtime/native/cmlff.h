#ifndef CMLFF_H
#define CMLFF_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct cmlff_context cmlff_context;
enum { CMLFF_CPU = 0, CMLFF_CUDA = 1 };
enum { CMLFF_DOUBLE = 0, CMLFF_MIXED = 1, CMLFF_INT8_WEIGHTS = 2 };
int cmlff_version(void);
const char *cmlff_error(void);
cmlff_context *cmlff_load(const char *path, int backend, int precision,
                          int threads);
/* Synchronous. One caller per context. z[n], xyz[3*n], cell[9] row vectors.
   Fully periodic or isolated, neutral closed-shell only. eV, Angstrom.
   Returns 0 on success. virial[9] = -dE/dstrain, no kinetic term. */
int cmlff_compute(cmlff_context *, int n, const int *z, const double *xyz,
                  const double *cell, int periodic, double *energy,
                  double *forces, double *virial);
/* Resident CUDA buffers, excluding context and transient allocations. */
unsigned long long cmlff_device_bytes(const cmlff_context *);
/* Distributed full lists. Each directed row belongs to one local atom.
   Ghost positions already include image shifts. Pass null offsets and indices
   to reuse the previous list. Caller reverse-communicates ghost forces.
   This entry point supports radial and angular periodic models only. */
/* Global list cutoff including single-rank message models. */
double cmlff_global_cutoff(const cmlff_context *);
double cmlff_cutoff(const cmlff_context *);
int cmlff_composition(const cmlff_context *, const int counts[119]);
int cmlff_local(cmlff_context *, int owned, int total, const int *z,
                const double *xyz, const int *offsets, const int *indices,
                double *energy, double *forces, double *virial);
/* Single-rank message models. Provide a full symmetric LAMMPS list.
   owner[total] maps periodic copies to owned indices. Rebuild on changes
   to cell, list or atom ordering. Null offsets reuse the last mapping.
   f[3*total] returns folded forces and zeroes for all ghost sites. */
int cmlff_message_list(cmlff_context *c, int owned, int total,
                       const int *elements, const double *x, const int *off,
                       const int *idx, const int *owner, double *energy,
                       double *f, double *v);
/* Single-device orthogonal periodic NVE. Positions and velocities are
   updated in place at block boundaries. Metal units (Angstrom, ps, amu).
   ftm2v is the host engine's metal force-to-acceleration conversion. */
int cmlff_nve(cmlff_context *, int n, const int *z, double *xyz,
              double *velocity, const double *mass, const double *length,
              double dt, double ftm2v, int steps);
/* cell = lx ly lz xy xz yz, temperature in K (0 for NVE), pressure in bar.
   barostat enables isotropic log-volume moves. Seed must vary across blocks. */
int cmlff_md(cmlff_context *, int, const int *, double *, double *,
             const double *, double *cell, double dt, double ftm2v, int steps,
             double temperature, int barostat, double pressure, int seed,
             int graph);
/* kernel 0 = classic, 1 = warp, 2 = tiled, 3 = paired, 4 = half. Verlet skin in
 * Angstrom.
 */
int cmlff_md_ex(cmlff_context *, int, const int *, double *, double *,
                const double *, double *cell, double dt, double ftm2v,
                int steps, double temperature, int barostat, double pressure,
                int seed, int graph, int kernel, double skin);
void cmlff_free(cmlff_context *);
#ifdef __cplusplus
}
#endif
#endif

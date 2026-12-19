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
void cmlff_free(cmlff_context *);
#ifdef __cplusplus
}
#endif
#endif

// Fast full-list transfer via the public LAMMPS C API. Single rank, atom IDs
// 1..N in local order, orthorhombic cell. No LAMMPS-internal layouts.
#include "library.h"
#include <cmath>
#include <cstdint>
#include <limits>

extern "C" int mg_neighbors(void *handle, int list, int n, int capacity,
                             const double *lengths, std::int64_t *src,
                             std::int64_t *dst, double *shift) {
  if (!handle || !lengths || !src || !dst || !shift || list < 0 || n < 1 ||
      capacity <= 0 || capacity > std::numeric_limits<int>::max() / 3)
    return -1;
  for (int d = 0; d < 3; ++d)
    if (!std::isfinite(lengths[d]) || lengths[d] <= 0) return -2;
  if (lammps_extract_setting(handle, "nlocal") != n ||
      lammps_neighlist_num_elements(handle, list) != n ||
      lammps_extract_atom_datatype(handle, "id") != LAMMPS_INT ||
      lammps_extract_atom_datatype(handle, "x") != LAMMPS_DOUBLE_2D)
    return -3;
  auto *tags = static_cast<int *>(lammps_extract_atom(handle, "id"));
  auto **x = static_cast<double **>(lammps_extract_atom(handle, "x"));
  int all = lammps_extract_setting(handle, "nall");
  if (!tags || !x || all < n) return -4;
  for (int k = 0; k < n; ++k) if (tags[k] != k+1) return -5;
  int cursor = 0;
  for (int k = 0; k < n; ++k) {
    int i = -1, count = -1;
    int *indices = nullptr;
    lammps_neighlist_element_neighbors(handle, list, k, &i, &count, &indices);
    if (i < 0 || i >= n || count < 0 || (count && !indices)) return -6;
    if (count > capacity - cursor) return -7;
    for (int p = 0; p < count; ++p, ++cursor) {
      const int j = indices[p] & 0x3fffffff;
      if (j >= all || tags[j] < 1 || tags[j] > n) return -8;
      const int owner = tags[j] - 1;
      src[cursor] = i;
      dst[cursor] = owner;
      for (int d = 0; d < 3; ++d) {
        double delta = x[j][d] - x[owner][d];
        const double image = std::nearbyint(delta / lengths[d]);
        if (!std::isfinite(image) ||
            std::abs(delta - image*lengths[d]) > 1e-8) return -9;
        shift[3*cursor+d] = image;
      }
    }
  }
  for (int p = cursor; p < capacity; ++p) {
    src[p] = dst[p] = 0;
    shift[3*p] = 1;
    shift[3*p+1] = shift[3*p+2] = 0;
  }
  return cursor;
}

"""Rigid-fragment overlap removal by translation and rotation before relaxation."""

import numpy as np
from ase.io import read as load
from ase.io import write as save
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from liquid import INPUT, distances
from salt_common import read, sha256, write


class Rigid:
    def __init__(self, a):
        self.f = a.arrays["fragment"]
        self.L = a.cell[0, 0]
        self.count = int(self.f.max() + 1)
        self.center = np.zeros((self.count, 3))
        self.x = np.zeros_like(a.positions)
        for k in range(self.count):
            idx = self.f == k
            # Packmol already writes each molecule contiguously. Long chains
            # can span more than half the box without crossing a bond image.
            u = a.positions[idx]
            self.center[k] = u.mean(0)
            self.x[idx] = u - self.center[k]
        self.i, self.j = np.where(np.triu(self.f[:, None] != self.f[None, :], 1))
        radius = np.where(a.numbers == 1, 0.88, 1.39)
        self.limit = radius[self.i] + radius[self.j]
        self.initial = np.zeros(6 * self.count)

    def pose(self, y):
        t, w = y.reshape(2, self.count, 3)
        rot = Rotation.from_rotvec(w).as_matrix()
        rel = np.einsum("ijk,ik->ij", rot[self.f], self.x)
        x = rel + (self.center + t)[self.f]
        return x, rel

    def objective(self, y):
        x, rel = self.pose(y)
        v = x[self.i] - x[self.j]
        d = v - self.L * np.rint(v / self.L)
        r = np.linalg.norm(d, axis=1)
        delta = np.minimum(r - self.limit, 0)
        bad = delta < 0
        df = delta[bad, None] * d[bad] / r[bad, None]
        g = np.zeros_like(x)
        np.add.at(g, self.i[bad], df)
        np.add.at(g, self.j[bad], -df)
        w = y.reshape(2, self.count, 3)[1]
        theta = np.linalg.norm(w, axis=1)[:, None]
        # Transposed SO(3) left Jacobian, mapping torques to rotation-vector gradients.
        gt = np.zeros_like(w)
        tau = np.zeros_like(w)
        np.add.at(gt, self.f, g)
        np.add.at(tau, self.f, np.cross(rel, g))
        u = np.cross(w, tau)
        v = np.cross(w, u)
        A = 0.5 * np.sinc(theta / (2 * np.pi)) ** 2
        B = np.where(
            theta < 1e-5, 1 / 6, (theta - np.sin(theta)) / np.maximum(theta, 1e-5) ** 3
        )
        gw = tau - A * u + B * v
        return 0.5 * float(delta @ delta), np.r_[gt.ravel(), gw.ravel()]


def prepare(name="emim-tfsi", packing=8506, target=8606):
    root = INPUT / name
    src = root / str(packing)
    path = root / str(target)
    a = load(src / "cell.extxyz")
    meta = read(src / "manifest.json")
    if sha256(src / "cell.extxyz") != meta["geometry_sha256"]:
        raise ValueError("Input changed")
    i, j = np.array(meta["bonds"]).T
    if (
        np.linalg.norm(a.positions[i] - a.positions[j], axis=1).max()
        >= a.cell[0, 0] / 2
    ):
        raise ValueError("Expected contiguous Packmol coordinates")
    rigid = Rigid(a)
    original = a.positions.copy()
    before = distances(a.positions, rigid.L)
    result = minimize(
        rigid.objective,
        rigid.initial,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "gtol": 1e-7},
    )
    if not result.success:
        raise ValueError(result.message)
    a.positions[:] = rigid.pose(result.x)[0]
    after = distances(a.positions, rigid.L)
    same = rigid.f[:, None] == rigid.f[None, :]
    # Packmol writes connected fragments. Long intramolecular vectors may cross half the cell on rotation.
    for k in range(rigid.count):
        idx = rigid.f == k
        from scipy.spatial.distance import pdist

        np.testing.assert_allclose(
            pdist(original[idx]), pdist(a.positions[idx]), atol=1e-7
        )
    heavy = ~same & (a.numbers[:, None] != 1) & (a.numbers[None, :] != 1)
    print(before[heavy].min(), after[heavy].min(), after[~same].min())
    if after[heavy].min() < 2.4 or after[~same].min() < 1.65:
        raise ValueError("Insufficient clearance")
    path.mkdir(exist_ok=False)
    a.info["seed"] = target
    save(path / "cell.extxyz", a)
    meta.update(
        seed=target,
        geometry_sha256=sha256(path / "cell.extxyz"),
        parent=sha256(src / "manifest.json"),
        code=sha256(__file__),
        status="rigid_prepacked",
        packing_seed=packing,
    )
    write(path / "manifest.json", meta)


if __name__ == "__main__":
    prepare()

"""Build electrically neutral candidate cells. No MD or reference labels here."""

import shutil
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.io import read as read_atoms
from ase.io import write as write_atoms
from ase.neighborlist import neighbor_list
from compact_mlff.study.storage import write


@dataclass(frozen=True)
class Material:
    name: str
    stage: int
    units: int
    density: float
    temperature: float
    parts: tuple
    split: str = "pool"


# Trial packing densities in g/cm³. Independently verify each state before labeling.
MATERIALS = [
    Material("mgcl2", 4, 32, 1.60, 1150, (("Mg", 1), ("Cl", 2))),
    Material("reline", 5, 4, 1.20, 350, (("choline", 1), ("Cl", 1), ("urea", 2))),
    Material("emim-bf4", 6, 8, 1.25, 400, (("EMIM", 1), ("BF4", 1))),
    Material("emim-tfsi", 6, 6, 1.50, 400, (("EMIM", 1), ("TFSI", 1))),
    Material("bmim-bf4", 6, 8, 1.20, 400, (("BMIM", 1), ("BF4", 1))),
    Material("bmim-tfsi", 6, 6, 1.45, 400, (("BMIM", 1), ("TFSI", 1)), "reserved_pair"),
]
for n in (0, 8, 16, 24, 32):
    x = n / 32
    density = (x * 42.39 + (1 - x) * 74.55) / (
        x * 42.39 / 1.41 + (1 - x) * 74.55 / 1.4945
    )
    MATERIALS.append(
        Material(
            f"licl-{int(100 * x):03d}",
            3,
            32,
            density,
            1100,
            tuple((e, k) for e, k in (("Li", n), ("K", 32 - n), ("Cl", 32)) if k),
            "reserved_composition" if n == 16 else "pool",
        )
    )

SMILES = {
    "choline": "C[N+](C)(C)CCO",
    "Cl": "[Cl-]",
    "urea": "NC(=O)N",
    "EMIM": "CCn1cc[n+](C)c1",
    "BMIM": "CCCCn1cc[n+](C)c1",
    "BF4": "[B-](F)(F)(F)F",
    "TFSI": "[N-](S(=O)(=O)C(F)(F)F)S(=O)(=O)C(F)(F)F",
}


def inorganic(mat, seed):
    if mat.stage == 3:
        a = bulk("KCl", "rocksalt", a=6.0, cubic=True).repeat((2, 2, 2))
        cat = np.flatnonzero(a.numbers == 19)
        li = np.random.default_rng(seed).choice(
            cat, dict(mat.parts).get("Li", 0), replace=False
        )
        a.numbers[li] = 3
    elif mat.stage == 4:
        a = bulk("MgCl2", "fluorite", a=6.0, cubic=True).repeat((2, 2, 2))
    else:
        raise ValueError("Invalid inorganic spec")
    length = (a.get_masses().sum() / 0.602214076 / mat.density) ** (1 / 3)
    a.set_cell(np.eye(3) * length, scale_atoms=True)
    formal = np.where(a.numbers == 17, -1, 2 if mat.stage == 4 else 1)
    if formal.sum() != 0:
        raise ValueError("Nonneutral")
    a.new_array("fragment", np.arange(len(a)))
    return a, formal.tolist(), []


def fragment(name, seed):
    from ase import Atoms
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(SMILES[name]))
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        raise ValueError("Embedding failed")
    if mol.GetNumAtoms() > 1:
        if not AllChem.UFFHasAllMoleculeParams(mol):
            raise ValueError("Missing UFF parameters")
        if AllChem.UFFOptimizeMolecule(mol, maxIters=2000) != 0:
            raise ValueError("Conformer did not converge")
    a = Atoms(
        [atom.GetAtomicNum() for atom in mol.GetAtoms()],
        positions=mol.GetConformer().GetPositions(),
    )
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return a, Chem.GetFormalCharge(mol), bonds


def molecular(mat, seed, folder):
    groups = []
    ids = []
    charges = []
    bonds = []
    numbers = []
    volume = 0.0
    for k, (name, number) in enumerate(mat.parts):
        a, q, edges = fragment(name, seed + k)
        write_atoms(folder / f"{name}.xyz", a, format="xyz")
        count = number * mat.units
        volume += a.get_masses().sum() * count / 0.602214076 / mat.density
        groups.append((name, count))
        for _ in range(count):
            bonds.extend((i + len(ids), j + len(ids)) for i, j in edges)
            ids.extend([len(charges)] * len(a))
            charges.append(q)
            numbers.extend(a.numbers.tolist())
    if sum(charges) != 0:
        raise ValueError("Nonneutral molecular composition")
    length = volume ** (1 / 3)
    cmd = f"tolerance 1.8\nfiletype xyz\noutput packed.xyz\nseed {seed}\npbc {length} {length} {length}\n"
    for name, n in groups:
        cmd += f"structure {name}.xyz\n number {n}\n inside box 0. 0. 0. {length} {length} {length}\nend structure\n"
    (folder / "pack.in").write_text(cmd)
    with (folder / "pack.log").open("w") as out, (folder / "pack.in").open() as inp:
        subprocess.run(
            [shutil.which("packmol") or "packmol"],
            cwd=folder,
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=inp,
            text=True,
            timeout=180,
            check=True,
        )
    if "Success!" not in (folder / "pack.log").read_text():
        raise ValueError("Packing failed")
    a = read_atoms(folder / "packed.xyz", format="xyz")
    if not np.array_equal(a.numbers, numbers):
        raise ValueError("Changed atom order")
    a.cell = np.eye(3) * length
    a.pbc = True
    a.new_array("fragment", np.array(ids))
    i, j = neighbor_list("ij", a, 1.75)
    if np.any(a.arrays["fragment"][i] != a.arrays["fragment"][j]):
        raise ValueError("Overlapping fragments")
    return a, charges, bonds


def build(mat, seed, root):
    folder = root / mat.name / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    a, q, bonds = (
        inorganic(mat, seed) if mat.stage < 5 else molecular(mat, seed, folder)
    )
    path = folder / "cell.extxyz"
    a.info.update(
        system=mat.name, seed=seed, split=mat.split, temperature_K=mat.temperature
    )
    write_atoms(path, a)
    if len(a) != len(read_atoms(path)):
        raise ValueError("Export mismatch")
    write(
        folder / "manifest.json",
        {
            "system": mat.name,
            "atoms": len(a),
            "stage": mat.stage,
            "formula": a.get_chemical_formula(),
            "temperature_K": mat.temperature,
            "trial_density": mat.density,
            "box_A": a.cell[0, 0],
            "split": mat.split,
            "seed": seed,
            "formal_fragment_charges": q,
            "bonds": bonds,
            "geometry_sha256": sha256(path.read_bytes()).hexdigest(),
            "status": "unrelaxed",
        },
    )
    print(
        mat.name, len(a), round(a.cell[0, 0], 3), a.get_chemical_formula(), flush=True
    )


if __name__ == "__main__":
    import sys

    for case in MATERIALS:
        if len(sys.argv) < 3 or case.name in sys.argv[2:]:
            build(case, 8300 + case.stage, Path(sys.argv[1]))

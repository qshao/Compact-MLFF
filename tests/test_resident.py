"""Resident dynamics selection and numerical gates."""

import shutil
import subprocess
from pathlib import Path

import pytest
from test_campaign import policy

from compact_mlff.runtime import campaign, lammps, resident
from compact_mlff.study.storage import write


def candidates():
    return [
        dict(
            kernel=k,
            rates=[v - 1, v, v + 1],
            median=v,
            position_A=0,
            velocity_delta=0,
            drift_delta=0,
        )
        for k, v in zip(resident.KERNELS, (100, 103, 115, 117, 121), strict=True)
    ]


def test_qualification():
    rows = candidates()
    assert resident.choose(rows) == "half"
    rows[4]["velocity_delta"] = 1e-6
    assert resident.choose(rows) == "paired"
    rows[3]["position_A"] = 1e-6
    assert resident.choose(rows) == "tiled"
    rows[2]["drift_delta"] = 1e-5
    assert resident.choose(rows) == "classic"
    rows[1]["rates"][0] = float("nan")
    with pytest.raises(ValueError):
        resident.choose(rows)
    with pytest.raises(ValueError):
        resident.choose(rows[1:])


@pytest.mark.parametrize("kernel", [*resident.KERNELS, "auto"])
def test_controls(tmp_path, kernel):
    path = tmp_path / "policy.json"
    write(
        path,
        dict(
            policy(), resident=True, resident_kernel=kernel, graph="auto", skin="auto"
        ),
    )
    assert campaign.config(path)["resident_kernel"] == kernel


@pytest.mark.parametrize(
    "settings",
    [
        dict(resident_kernel="warp"),
        dict(resident=True, resident_kernel=True),
        dict(resident=True, skin=0.1),
    ],
)
def test_invalid(tmp_path, settings):
    path = tmp_path / "policy.json"
    write(path, dict(policy(), **settings))
    with pytest.raises(ValueError):
        campaign.config(path)


def test_pair_reverse(tmp_path):
    """Compare fused and separate directed derivatives including the core."""
    if not shutil.which("c++"):
        pytest.skip("Need C++17")
    include = Path(lammps.__file__).parent / "native"
    source = tmp_path / "pair.cpp"
    source.write_text(r"""
#include "math.hpp"
using namespace compact;
int main(){
 Model m{};
 m.k=5; m.b=6; m.w=3; m.cutoff=4; m.c=3; m.core=1;
 for(int k=0;k<m.b;k++)m.pair[0][1][k]=m.pair[1][0][k]=.02*(k-2);
 for(int family=0;family<3;family++)for(double d:{.48,1.12,3.13,4.22}){
  m.angular=family;
  Edge e{0,1,0,1,{d,.13,-.19}}, r{1,0,1,0,{-d,-.13,.19}};
  Site a[2]={},b[2]={};
  for(int i=0;i<2;i++){
   for(int k=0;k<10;k++){
    a[i].ds[k]=.12*(k+i);
    for(int j=0;j<3;j++)a[i].dv[k][j]=.03*(k-i+j);
   }
   for(int j=0;j<3;j++){
    a[i].h[j]=.12*(j+i);
    a[i].dm[j]=.08*(j-i);
   }
   b[i]=a[i];
  }
  Result x[2]={},y[2]={};
  differentiate(m,e,a,x); differentiate(m,r,a,x);
  differentiate<true>(m,e,b,y);
  for(int i=0;i<2;i++){
   if(!(fabs(a[i].energy-b[i].energy)<1e-12))return 1;
   for(int j=0;j<3;j++)if(!(fabs(x[i].force[j]-y[i].force[j])<1e-12))return 2;
  }
  for(int j=0;j<9;j++)
    if(!(fabs(x[0].vir[j]+x[1].vir[j]-y[0].vir[j]-y[1].vir[j])<1e-12))return 3;
 }
}
""")
    binary = tmp_path / "pair"
    subprocess.run(
        ["c++", "-std=c++17", "-I", str(include), str(source), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_legacy_selection():
    rows = candidates()[:-1]
    assert resident.choose(rows, resident.KERNELS[:4]) == "paired"
    with pytest.raises(ValueError, match="reordered"):
        resident.choose(rows)


def test_half_list_command(tmp_path, monkeypatch):
    """Check the ABI selector and skin emitted for the new resident mode."""
    import numpy as np
    from ase import Atoms

    path = tmp_path / "input.cmlff"
    path.write_text("fixture")
    folder = tmp_path / "case"
    monkeypatch.setattr(lammps, "tools", lambda *_: {})

    class Stop(Exception):
        pass

    def inspect(*args, **kwargs):
        lines = (folder / "run.in").read_text().splitlines()
        assert [s for s in lines if s.startswith("compact_md ")] == [
            "compact_md 23 0 0 1.0 71 1 4 0.3"
        ]
        raise Stop

    monkeypatch.setattr(lammps.subprocess, "run", inspect)
    with pytest.raises(Stop):
        lammps.segment(
            folder,
            "lmp",
            "plugin",
            path,
            Atoms(
                "H2", positions=[[0, 0, 0], [1, 0, 0]], cell=12 * np.eye(3), pbc=True
            ),
            gpu=1,
            steps=23,
            dt=0.25,
            seed=71,
            temperature=300,
            resident=True,
            resident_kernel="half",
            skin=0.3,
            graph=True,
        )

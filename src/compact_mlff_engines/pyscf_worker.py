"""Run in the GPU4PySCF interpreter, independent of the ML training stack."""
import json
from pathlib import Path


def main():
    import cupy as cp
    import gpu4pyscf
    import pyscf
    from gpu4pyscf.dft import rks, uks

    if cp.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError('One CUDA device required')
    data = json.loads(Path('molecule.json').read_text())
    mol = pyscf.gto.M(atom=data['atom'], basis=data['basis'], charge=data['charge'],
                      spin=data['spin'], unit='Angstrom', verbose=4)
    solver = (uks.UKS if mol.spin else rks.RKS)(mol)
    solver.xc = data['xc']
    solver.grids.level = data['grid_level']
    solver.conv_tol = data['scf_tol']
    if data['startup']:
        assert int(cp.arange(3).sum()) == 3
        summary = dict(solver=type(solver).__module__, gradient=type(solver.nuc_grad_method()).__module__,
                       gpu4pyscf=gpu4pyscf.__version__, pyscf=pyscf.__version__, cupy=cp.__version__,
                       orbitals=mol.nao_nr())
        Path('startup.json').write_text(json.dumps(summary))
        return
    energy = solver.kernel()
    density = solver.make_rdm1()
    if not solver.converged or not isinstance(density, cp.ndarray):
        raise RuntimeError('GPU SCF failed or density left device')
    gradient = solver.nuc_grad_method().kernel()
    cp.cuda.get_current_stream().synchronize()
    result = dict(energy=float(energy), gradient=cp.asnumpy(gradient).tolist(),
                  converged=True, grid_level=solver.grids.level, scf_tol=solver.conv_tol, gpu_density=True, device=density.device.id,
                  pyscf=pyscf.__version__, gpu4pyscf=gpu4pyscf.__version__, cupy=cp.__version__)
    Path('gradient.json').write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()

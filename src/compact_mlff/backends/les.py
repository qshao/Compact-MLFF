"""Exact upstream LES dependency and supported charge-only water recipe."""
import importlib.metadata
import json
from pathlib import Path

LES_COMMIT = 'fadfb0ca3b89ed371e5de6b383f4425defabd4a8'
MACE_COMMIT = 'e37c8583a8b1b586e5888fa6dca86e8f591e2606'
LES_ARGUMENTS = {
    'use_atomwise': False, 'use_fixed_atomic_charges': False,
    'use_atomic_alpha': False, 'use_dipole': False, 'use_quad': False,
    'use_induced_charge': False, 'use_induced_dipole': False,
    'compute_bec': False, 'output_scale': 0.1,
    'sigma': 1.0, 'dl': 2.0, 'remove_self_interaction': True,
    'use_epsilon_r_scaling': False, 'remove_mean': True, 'epsilon_factor': 1.0,
}


def check_les_environment():
    """Require VCS provenance, not just an importable module with the same name."""
    try:
        dist = importlib.metadata.distribution('les')
        direct = json.loads(dist.read_text('direct_url.json') or '{}')
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError('Install the MACE-pinned LES dependency first') from exc
    commit = direct.get('vcs_info', {}).get('commit_id')
    if commit != LES_COMMIT:
        raise RuntimeError(f'Unverified LES revision: {commit}; require {LES_COMMIT}')
    from les import Les
    return {'version': dist.version, 'commit': commit,
            'module': str(Path(__import__('les').__file__).resolve()),
            'class': Les.__name__, 'license': 'UNKNOWN in pinned source; local use only'}


def verify_les_arguments(path):
    import yaml
    from compact_mlff.data.split import sha256
    path = Path(path).resolve()
    actual = yaml.safe_load(path.read_text())
    if actual != LES_ARGUMENTS:
        raise ValueError('Only the reviewed charge-only LES water recipe is supported')
    return {'path': str(path), 'sha256': sha256(path), 'arguments': actual,
            'physics': 'Native MACELES latent Ewald sum; k=0 omitted; native self subtraction; no added Coulomb/D3',
            'charge_convention': 'Chemically neutral water; latent channels are not physical atomic charges. remove_mean controls BEC, not energy charge projection.',
            'property_claims': 'No BEC, polarization, dielectric or physical-charge accuracy claim'}


def assert_model_architecture(model, config):
    expected = config.get('architecture', 'MACE')
    actual = type(model).__name__
    if expected == 'MACELES' and actual != 'MACELES':
        raise RuntimeError(f'Expected genuine native MACELES, loaded {actual}')
    if expected != 'MACELES' and actual == 'MACELES':
        raise RuntimeError('Long-range model cannot be described as a local MACE baseline')
    return actual

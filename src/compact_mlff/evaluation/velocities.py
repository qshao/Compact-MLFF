"""Use ASE 3.29 thermalization while supporting the older keyword API."""

try:
    from ase.md.velocitydistribution import thermalize_momenta
except ImportError:
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution as thermalize_momenta

__all__ = ["thermalize_momenta"]

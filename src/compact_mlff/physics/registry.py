"""Fail-closed registry for the single reviewed real physical evaluator."""
from pathlib import Path
import yaml


def create_physics(config):
    from .openmm_water import OpenMMWater, OpenMMWaterRecipe
    if isinstance(config,(str,Path)):
        config=yaml.safe_load(Path(config).read_text())
    if not isinstance(config,dict):
        raise ValueError('A reviewed explicit physical adapter must be selected')
    if config.get('adapter')=='sdftd3_zero_revpbe0_v1':
        from .d3 import D3Physics,D3Recipe
        try:
            return D3Physics(D3Recipe(**config))
        except TypeError as error:
            raise ValueError('Unknown physical recipe setting') from error
    if config.get('adapter')!='openmm_flexible_tip3p_pme_v1':
        raise ValueError('A reviewed explicit physical adapter must be selected')
    try:
        recipe=OpenMMWaterRecipe(**config)
    except TypeError as error:
        raise ValueError('Unknown or missing physical recipe setting') from error
    return OpenMMWater(recipe)

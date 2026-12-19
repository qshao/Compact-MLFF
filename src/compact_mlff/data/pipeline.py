"""Deterministic validated dataset build with immutable evidence artifacts."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .checks import geometry_fingerprint
from .energy_gauge import EnergyGauge
from .extxyz import read_records, write_records
from .provenance import inspect_water
from .split import enforce_firewall, make_split, sha256


ROLES = ('train', 'valid', 'test')
ROUNDTRIP_TOLERANCE = 1e-7


def unique_water_records(records):
    unique, excluded = [], []
    seen = {}
    for index, record in enumerate(records):
        record.validate()
        fingerprint = geometry_fingerprint(record.atoms)
        if fingerprint in seen:
            excluded.append({'id': record.id, 'duplicate_of': seen[fingerprint],
                             'reason': 'quantized_pair_geometry'})
        else:
            seen[fingerprint] = record.id
            unique.append(record)
        if index % 100 == 0:
            print(f'Validated/fingerprinted {index + 1}/{len(records)}', flush=True)
    return unique, excluded


def verify_roundtrip(originals, restored):
    if len(originals) != len(restored):
        raise ValueError('Round-trip configuration count changed')

    max_errors = dict.fromkeys(('energy_eV', 'force_eV_per_A', 'position_A'), 0.0)
    for original, back in zip(originals, restored, strict=True):
        atoms, restored_atoms = original.atoms, back.atoms
        if (original.id != back.id or original.group_id != back.group_id
                or not np.array_equal(atoms.numbers, restored_atoms.numbers)
                or not np.array_equal(atoms.pbc, restored_atoms.pbc)
                or not np.allclose(atoms.cell.array, restored_atoms.cell.array,
                                   atol=ROUNDTRIP_TOLERANCE, rtol=0)):
            raise ValueError(f'Round-trip structural metadata changed: {original.id}')

        errors = {'energy_eV': abs(original.energy_eV - back.energy_eV),
                  'force_eV_per_A': float(np.max(np.abs(original.forces_eV_per_A - back.forces_eV_per_A))),
                  'position_A': float(np.max(np.abs(atoms.positions - restored_atoms.positions)))}
        if any(value > ROUNDTRIP_TOLERANCE for value in errors.values()):
            raise ValueError(f'Round-trip tolerance exceeded: {original.id} {errors}')
        for key, value in errors.items():
            max_errors[key] = max(value, max_errors[key])
    return max_errors


def export_water_roles(out, records, split, gauge):
    exports = {}
    max_errors = dict.fromkeys(('energy_eV', 'force_eV_per_A', 'position_A'), 0.0)
    for backend in ('mace', 'nep'):
        exports[backend] = files = {}
        for role in ROLES:
            # NEP copies valid to a run-local test.xyz. Keep the frozen export separate.
            name = 'holdout' if role == 'test' else role
            path = out / backend / f'{name}.xyz'
            selected = [records[identity] for identity in split[role]]
            write_records(path, selected, gauge, backend)
            errors = verify_roundtrip(selected, read_records(path, gauge, backend))
            for key, value in errors.items():
                max_errors[key] = max(max_errors[key], value)
            files[role] = {'path': str(path.resolve()), 'sha256': sha256(path),
                           'role': role, 'count': len(selected)}
        enforce_firewall([files[role]['path'] for role in ('train', 'valid')], files['test']['path'])
    return exports, max_errors


def prepare_water(raw_dir, output, seed=20261115):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    records, metadata = inspect_water(raw_dir)
    unique, excluded = unique_water_records(records)
    split = make_split(unique, seed)
    by_id = {record.id: record for record in unique}
    train_ids = split['train']
    gauge = EnergyGauge.fit([by_id[identity] for identity in train_ids], allowed_ids=set(train_ids))
    files, max_errors = export_water_roles(out, by_id, split, gauge)
    manifest = {'status': 'PASS', 'seed': seed, 'provenance': metadata, 'splits': split,
                'energy_gauge': asdict(gauge), 'files': files, 'excluded': excluded,
                'raw_count': len(records), 'retained_count': len(unique),
                'roundtrip_max_errors': max_errors, 'roundtrip_tolerance': ROUNDTRIP_TOLERANCE,
                'duplicate_check': 'species-resolved pair-distance hash, rounded to 1e-4 Angstrom',
                'scientific_scope': 'Exploratory in-distribution frame prediction; no independent trajectory claim'}
    (out / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (out / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    for path in out.rglob('*'):
        if path.is_file():
            path.chmod(0o444)
    print(json.dumps({'status': 'PASS', 'counts': {role: len(split[role]) for role in ROLES},
                      'manifest': str(out / 'dataset_manifest.json'), 'roundtrip': max_errors},
                     indent=2), flush=True)
    return manifest

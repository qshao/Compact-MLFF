"""Write and verify complete inventories of regular release files."""

import json
from pathlib import Path, PurePosixPath
import stat

from compact_mlff.data.split import sha256


CONTENTS = 'BUNDLE_CONTENTS.json'


def safe_name(name):
    if not isinstance(name, str):
        return False
    path = PurePosixPath(name)
    return (bool(path.parts) and not path.is_absolute() and path.as_posix() == name
            and '..' not in path.parts and '\\' not in name and ':' not in name
            and all(ord(character) >= 32 for character in name))


def bundle_files(directory):
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError('Bundle root must be a real directory')
    files = {}
    for path in sorted(directory.rglob('*')):
        mode = path.lstat().st_mode
        name = path.relative_to(directory).as_posix()
        if not safe_name(name) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError('Unsafe nonregular bundle member: ' + name)
        if stat.S_ISREG(mode) and name != CONTENTS:
            files[name] = path
    return files


def bundle_inventory(directory):
    directory = Path(directory)
    files = [{'path': name, 'bytes': path.stat().st_size, 'sha256': sha256(path)}
             for name, path in bundle_files(directory).items()]
    report = {'files': files, 'excluded': 'BUNDLE_CONTENTS.json excludes itself to avoid recursive hashing',
              'data_policy': 'No raw/normalized DFT structures, train.xyz, test.xyz or model.xyz included'}
    (directory / CONTENTS).write_text(json.dumps(report, indent=2) + '\n')
    return report


def verify_inventory(directory, *, expected_count=None):
    directory = Path(directory)
    actual = bundle_files(directory)
    manifest_path = directory / CONTENTS
    manifest = json.loads(manifest_path.read_text())
    inventory = {}
    for row in manifest['files']:
        name = row['path']
        if not safe_name(name) or name == CONTENTS or name in inventory:
            raise ValueError(f'Unsafe or duplicate inventory entry: {name!r}')
        inventory[name] = row
    if expected_count is not None and expected_count != len(inventory):
        raise ValueError('Parent inventory count changed')
    if inventory.keys() != actual.keys():
        missing = sorted(inventory.keys() - actual.keys())
        extra = sorted(actual.keys() - inventory.keys())
        raise ValueError(f'Inventory membership mismatch. Missing: {missing!r}. Extra: {extra!r}')
    for name, path in actual.items():
        item = inventory[name]
        if path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            raise ValueError('Bundle size or digest changed: ' + name)
    return {'files': len(actual), 'manifest_sha256': sha256(manifest_path)}

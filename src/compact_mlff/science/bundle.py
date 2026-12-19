"""Bind the deployable payload to the selected fit and original data."""

from ..study.storage import inventory, read, write, verify
from ..data.split import sha256


def passport(out, protocol, choice, meta, selected):
    return dict(
        scope="development",
        contract=sha256(out / "protocol.json"),
        domain=protocol["domain"],
        accuracy=protocol["policy"]["accuracy"],
        reference=protocol["policy"]["methods"],
        winner=dict(
            name=choice, train_ids=selected, bytes=meta["bytes"], sha256=meta["sha256"]
        ),
        model=meta,
        units=["eV", "eV/angstrom"],
        application_validated=False,
    )


def bundle(out, protocol, choice, spec, eligible, selected, *, create=False):
    folder = out / "model"
    if not eligible:
        if folder.exists():
            raise ValueError("Ineligible model export")
        return None
    path = folder / "potential.json"
    if create:
        write(path, spec)
    if read(path) != spec:
        raise ValueError("Selected fit and bundle differ")
    meta = dict(
        family="science", file=path.name, sha256=sha256(path), bytes=path.stat().st_size
    )
    expected = passport(out, protocol, choice, meta, selected)
    if create:
        write(folder / "passport.json", expected)
        write(folder / "CONTENTS.json", inventory(folder))
    if verify(folder) != expected:
        raise ValueError("Campaign passport mismatch")
    return expected["winner"]

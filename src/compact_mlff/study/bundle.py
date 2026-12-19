"""Device leases and export of eligible development models."""

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from compact_mlff.data.split import sha256

from .storage import inventory, local_payload, read, verify, write


@contextmanager
def device(index):
    if index is None:
        yield
    else:
        from compact_mlff.qualification.execution import configure_device
        from compact_mlff.resources import gpu_session

        configure_device(index)
        with gpu_session():
            yield


def package(out, cfg, decision, identity, winner, scope):
    target = out / "model"
    if target.exists():
        passport = verify(target)
        if passport["winner"] != winner or passport["contract"] != sha256(out / "contract.json"):
            raise ValueError("Unexpected existing bundle")
        return
    tmp = Path(tempfile.mkdtemp(dir=out, prefix="bundle-"))
    folder = out / f"iteration-{winner['iteration']}" / winner["name"]
    meta = read(folder / "model.json")
    payload = local_payload(folder, meta["file"])
    name = "potential" + payload.suffix
    shutil.copyfile(payload, tmp / name)
    if sha256(tmp / name) != winner["sha256"]:
        raise ValueError("Model copy failed")
    write(
        tmp / "passport.json",
        dict(
            scope=scope,
            plugins=read(out / "contract.json").get("plugins", {}),
            domain=identity,
            winner=winner,
            method=decision,
            accuracy=cfg["accuracy"],
            reference=cfg["methods"],
            model=dict(meta, file=name),
            contract=sha256(out / "contract.json"),
            units=["eV", "eV/angstrom"],
            application_validated=False,
        ),
    )
    write(tmp / "CONTENTS.json", inventory(tmp))
    verify(tmp)
    tmp.rename(target)

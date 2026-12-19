"""Exercise the installed CLI on a synthetic fixture, including negative verification."""

import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from portable import make


def qualify():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        make(root / "demo-solid", "solid")
        copyfile(Path(__file__).with_name("project.yaml"), root / "project.yaml")

        def command(*args, negative=False):
            proc = subprocess.run(
                [sys.executable, "-m", "compact_mlff.cli", *args],
                cwd=root,
                capture_output=True,
                text=True,
            )
            if negative:
                if (
                    not proc.returncode
                    or "Changed portfolio evidence" not in proc.stderr
                ):
                    raise RuntimeError("Verification did not reject damaged evidence")
                return
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            return json.loads(proc.stdout)

        command("portable", "import", "demo-solid/recipe.json", "demo-solid/data")
        if command("run", "project.yaml", "--preflight")["required_actions"]:
            raise RuntimeError("Preflight failed")
        result = command("run", "project.yaml")
        if (
            result != command("run", "project.yaml", "--resume")
            or result != command("study", "verify", "project-result")
            or result["application_validated"]
        ):
            raise RuntimeError("Inconsistent development result")
        out = root / "project-result"
        for key in ("REPORT.md", "index.html", "request.json", "baseline.json"):
            if not (out / key).stat().st_size:
                raise RuntimeError("Incomplete package")
        (out / "baseline.json").write_text("{}")
        command("study", "verify", "project-result", negative=True)
        return dict(
            software_check="passed", fixture="synthetic", application_validated=False
        )


if __name__ == "__main__":
    print(json.dumps(qualify()))

"""Resume downstream CPU work only after both selection rounds have finished."""

from campaign import wait_for
from salt_common import OUT

if __name__ == "__main__":
    wait_for(OUT / "labels_complete.json")
    from dataset import export

    export()
    from ion_fit import run

    run()

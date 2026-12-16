"""Pack the trained models and enrolled faces for a device.

uv run python -m demo_api.export path/to/bundle
"""

import argparse
import sys
from pathlib import Path

from cvpipeline.bundle import Bundle

from . import config
from .processing import Processor
from .store import Store
from .training import Trainer


def export(data_dir: Path, folder: Path) -> Bundle:
    store = Store(data_dir)
    trainer = Trainer(store, Processor(store), data_dir / "model")
    if trainer.models is None or trainer.info is None:
        raise SystemExit("Train a model first")
    # Only people the device can say something about: a face it knows, or a style it learned.
    gallery = store.faces()
    known = set(gallery) | set(trainer.info["person_ids"])
    names = {person["id"]: person["name"] for person in store.people() if person["id"] in known}
    bundle = Bundle(trainer.models.activity, trainer.models.style, gallery, names)
    bundle.save(folder)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack the trained models for a device")
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if folder.exists() and any(folder.iterdir()) and not (folder / "bundle.json").exists():
        sys.exit(f"{folder} has other files in it. Choose an empty folder")
    bundle = export(config.DATA_DIR, folder)
    print(
        f"Saved to {folder}: {len(bundle.names)} people, {len(bundle.gallery)} faces.\n"
        "It contains names, face measurements and movement data. If you delete someone later,\n"
        "export again and replace every copy."
    )


if __name__ == "__main__":
    main()

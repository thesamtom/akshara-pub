"""Export the public browser app without reading .env or importing FastAPI."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile

from backend.public_assets import PUBLIC_ASSETS

ROOT = Path(__file__).resolve().parent


def export_frontend(destination: Path) -> None:
    """Use a new directory, or a fresh orphan worktree containing only .git."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if any(item.name != ".git" for item in destination.iterdir()):
        raise ValueError("Use an empty export directory to avoid publishing unrelated files.")
    local = (ROOT / "config.js").read_text(encoding="utf8")
    if local.count('DEPLOYMENT_MODE: "local"') != 1 or 'API_BASE_URL: ""' not in local or 'WS_BASE_URL: ""' not in local:
        raise ValueError("Check the local config before creating a disconnected frontend.")
    for name in sorted(PUBLIC_ASSETS):
        source = ROOT / name
        if not source.is_file() or source.resolve() != source:
            raise ValueError(f"Missing or linked public asset: {name}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name == "config.js":
            target.write_text(local.replace('DEPLOYMENT_MODE: "local"', 'DEPLOYMENT_MODE: "frontend-only"'),
                              encoding="utf8", newline="\n")
        else:
            copyfile(source, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export_frontend(parser.parse_args().destination)

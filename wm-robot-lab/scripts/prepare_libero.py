"""Prepare project-local LIBERO configuration and official simulation assets."""

from __future__ import annotations

import json
import os
from importlib.metadata import distribution
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    package = Path(distribution("hf-libero").locate_file("libero/libero"))
    config_dir = Path(os.environ["LIBERO_CONFIG_PATH"])
    assets = project / "data" / "libero_assets"
    demonstrations = project / "data" / "libero_demonstrations"
    config_dir.mkdir(parents=True, exist_ok=True)
    demonstrations.mkdir(parents=True, exist_ok=True)

    manifest = config_dir / "assets_revision.json"
    if manifest.exists():
        revision = json.loads(manifest.read_text())["revision"]
    else:
        revision = HfApi().dataset_info("lerobot/libero-assets").sha
    snapshot_download(
        repo_id="lerobot/libero-assets",
        repo_type="dataset",
        revision=revision,
        local_dir=assets,
    )
    manifest.write_text(
        json.dumps({"repo_id": "lerobot/libero-assets", "revision": revision}, indent=2) + "\n"
    )

    # hf-libero 0.1.4 checks its package directory before consulting cached assets.
    # A link keeps the assets on E: without changing dependency source files.
    package_assets = package / "assets"
    if package_assets.is_symlink():
        if package_assets.resolve() != assets.resolve():
            raise RuntimeError(f"Unexpected existing asset link: {package_assets}")
    elif not package_assets.exists():
        package_assets.symlink_to(assets, target_is_directory=True)
    else:
        raise RuntimeError(f"Expected a fresh environment, found assets at {package_assets}")

    paths = {
        "benchmark_root": str(package),
        "bddl_files": str(package / "bddl_files"),
        "init_states": str(package / "init_files"),
        "datasets": str(demonstrations),
        "assets": str(assets),
    }
    (config_dir / "config.yaml").write_text(yaml.safe_dump(paths, sort_keys=False))
    print(json.dumps({"config": str(config_dir / "config.yaml"), **paths}, indent=2))


if __name__ == "__main__":
    main()

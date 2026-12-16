"""Packaging checks for non-editable installs (wheels and `pip install .`).

An editable install (`pip install -e .`) runs straight out of the repository
checkout, so `core/attack_data.py` always finds `data/*.json`. A regular wheel
install only copies Python modules unless `[tool.setuptools.package-data]`
includes the JSON bundles. This test runs setuptools' own `build_py` data-file
discovery against `pyproject.toml` so missing package data fails CI without
writing a 55 MB wheel to disk.
"""

from __future__ import annotations

from pathlib import Path

from setuptools.config.pyprojecttoml import apply_configuration
from setuptools.dist import Distribution

_REPO_ROOT = Path(__file__).resolve().parent.parent

_REQUIRED_DATA_FILES = {
    "atlas-case-studies.json",
    "enterprise-attack.json",
    "groups.json",
    "groups_ics.json",
    "ics-attack.json",
    "stix-atlas.json",
}


def test_wheel_package_data_includes_all_shipped_mitre_json_files(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(_REPO_ROOT)
    dist = apply_configuration(
        Distribution({"script_name": "setup.py"}), _REPO_ROOT / "pyproject.toml"
    )
    egg_info = dist.get_command_obj("egg_info")
    egg_info.egg_base = str(tmp_path)
    build_py = dist.get_command_obj("build_py")
    build_py.ensure_finalized()

    packaged = {
        filename
        for pkg, _src_dir, _build_dir, filenames in build_py.data_files
        if pkg == "data"
        for filename in filenames
    }
    on_disk = {path.name for path in (_REPO_ROOT / "data").glob("*.json")}

    assert "data" in dist.packages
    assert _REQUIRED_DATA_FILES <= packaged
    assert on_disk <= packaged

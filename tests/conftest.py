"""Shared pytest configuration: isolate default data directory when BENCHRUNNER_DATA_DIR is unset."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolate_default_data_dir(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Prevent accidental leakage from ~/.cache/benchrunner/benchmarks unless operator set BENCHRUNNER_DATA_DIR."""
    if not os.environ.get("BENCHRUNNER_DATA_DIR"):
        clean: Path = tmp_path_factory.mktemp("clean-benchrunner-data")
        os.environ["BENCHRUNNER_DATA_DIR"] = str(clean)

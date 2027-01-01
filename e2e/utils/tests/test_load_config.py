"""Unit tests for e2e config loading."""

import pytest

from e2e.utils.config import load_config


def test_an_explicitly_named_config_must_exist(tmp_path):
    # A missing explicit config must fail loudly: silently falling back
    # to the defaults would point the suite at whatever server they name
    # — localhost in connect/auto mode.
    with pytest.raises(ValueError, match="E2E config file not found"):
        load_config(str(tmp_path / "absent.yaml"))

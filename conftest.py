import shutil
import tempfile
import pytest
from gpustack.config.config import Config, set_global_config


def pytest_configure(config: pytest.Config) -> None:
    if not hasattr(config, "workerinput"):
        return

    # Per-test title changes can flood macOS LaunchServices with notifications.
    # See https://github.com/dvarrazzo/py-setproctitle/issues/170
    # execnet runs xdist's worker in a separate namespace, so patch only its
    # title helper and leave the application's setproctitle calls intact.
    for plugin in config.pluginmanager.get_plugins():
        if type(plugin).__name__ == "WorkerInteractor":
            plugin.run_one_test.__globals__["worker_title"] = lambda title: None
            break


@pytest.fixture(scope="module", autouse=True)
def temp_dir():
    tmp_dir = tempfile.mkdtemp()
    print(f"Created temporary directory: {tmp_dir}")
    yield tmp_dir
    shutil.rmtree(tmp_dir)


@pytest.fixture(scope="module", autouse=True)
def config(temp_dir):
    cfg = Config(
        token="test",
        jwt_secret_key="test",
        data_dir=temp_dir,
    )
    set_global_config(cfg)
    return cfg

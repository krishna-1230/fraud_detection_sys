import shutil

import pytest

from scripts.setup_database import build
from utils import db


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """One small build shared by the session; tests work on copies of it."""
    home = tmp_path_factory.mktemp("build")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FRAUD_HOME", str(home))
        build(num_users=400, num_transactions=8000, fraud_rate=0.03)
    return home


@pytest.fixture
def demo(built, tmp_path, monkeypatch):
    """A private, writable copy of the build."""
    shutil.copytree(built, tmp_path, dirs_exist_ok=True)
    monkeypatch.setenv("FRAUD_HOME", str(tmp_path))
    return db

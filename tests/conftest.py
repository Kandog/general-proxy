import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_govai import FakeGovAI  # noqa: E402
from fakes import FakeLocalAI, FakeStore  # noqa: E402
from govai_proxy.app import create_app  # noqa: E402
from govai_proxy.config import Settings  # noqa: E402


@pytest.fixture
def govai():
    return FakeGovAI()


@pytest.fixture
def local_ai():
    return FakeLocalAI()


@pytest.fixture
def store():
    return FakeStore()


@pytest.fixture
def settings():
    return Settings(
        govai_base_url="https://ca.govai.com/api",
        govai_api_key="govai-secret",
        models=["gpt-4o", "gpt-4o-mini"],
        default_model="gpt-4o",
        api_keys=["anything", "x"],
        local_base_url="http://127.0.0.1:8080/v1",
    )


@pytest.fixture
def make_client(settings, govai, local_ai, store):
    """Build a TestClient; tests may change `settings` before calling it."""
    clients = []

    def make(**overrides):
        app = create_app(settings, transport=govai.transport(), local_transport=local_ai.transport(), store=store)
        app.state.recorder.synchronous = True
        # Default peer 127.0.0.1: requests look like they come through IIS.
        overrides.setdefault("client", ("127.0.0.1", 50000))
        c = TestClient(app, **overrides)
        c.__enter__()
        clients.append(c)
        return c

    yield make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()

"""Keep local-only policy env changes scoped to each test."""

from __future__ import annotations

import os

import pytest

from hyperresearch.local.guard import LOCAL_ONLY_ENV


@pytest.fixture(autouse=True)
def _reset_local_only_env():
    previous = os.environ.get(LOCAL_ONLY_ENV)
    os.environ.pop(LOCAL_ONLY_ENV, None)
    yield
    if previous is None:
        os.environ.pop(LOCAL_ONLY_ENV, None)
    else:
        os.environ[LOCAL_ONLY_ENV] = previous

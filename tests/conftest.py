"""Shared test setup: keep every test offline and independent of the developer's .env.

Provider settings are set to empty strings rather than deleted: ``load_dotenv``
(called by app.py, main.py and the evaluator) never overrides a variable that is
already present, so a real ``GROQ_API_KEY`` in a local ``.env`` can never reach a
test, and no test can call the live Groq API. Empty values count as "not set".
"""

from __future__ import annotations

import pytest

ISOLATED_SETTINGS = ("GROQ_API_KEY", "GROQ_MODEL", "LLM_PROVIDER")


@pytest.fixture(autouse=True)
def isolate_provider_settings(monkeypatch):
    for name in ISOLATED_SETTINGS:
        monkeypatch.setenv(name, "")

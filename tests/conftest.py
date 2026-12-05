"""Test bootstrap.

On a CPU-only box we execute the real Triton kernels through Triton's interpreter
(``TRITON_INTERPRET=1``).  On CUDA they run natively.  The environment variable must be
set *before* ``triton`` is imported, which is why it happens in conftest rather than in
the individual test modules.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--full", action="store_true", default=False,
                     help="run the full shape sweep (default is already full for d<=2048)")


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: requires a CUDA device")
    config.addinivalue_line("markers", "slow: takes more than a few seconds")


@pytest.fixture(scope="session")
def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="session")
def interpreter() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"

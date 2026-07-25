from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tools.check_repository import _external_runtime_import_failures, _method_boundary_failures

METHOD_FILE = Path("src/md_qd_swarm/method/probe.py")


@pytest.mark.parametrize(
    "source",
    (
        "import md_qd_swarm",
        "import md_qd_swarm.contracts",
        "import md_qd_swarm.runtime",
        "import md_qd_swarm.evaluator",
        "import md_qd_swarm.oracle.contracts",
        "from md_qd_swarm import EpisodeSpec",
        "from md_qd_swarm import contracts",
        "from md_qd_swarm.contracts import ScenarioSpec",
        "from md_qd_swarm.runtime import ActionToken",
        "from md_qd_swarm.runtime.receipts import ReceiptBuilder",
        "from .. import contracts",
        "from .. import runtime",
        "from ..contracts import TargetManifest",
        "from ..runtime import ActionReceipt",
        "from ..runtime.receipts import authorize_action",
        "from ..taskgen.generator import generate_targets",
        "from ..scene.catalogue import SceneCatalogue",
        "from ..future_private import secret",
        "__import__('md_qd_swarm.contracts')",
        "import importlib\nimportlib.import_module('md_qd_swarm.runtime.receipts')",
    ),
)
def test_method_boundary_rejects_private_import_routes(source: str) -> None:
    failures = _method_boundary_failures(METHOD_FILE, ast.parse(source))

    assert failures, source


@pytest.mark.parametrize(
    "source",
    (
        "from ..contracts import MethodSpec, PublicEpisodeSpec, PublicScenarioSpec",
        "from ..runtime.receipts import ActionProposal, PublicActionOutcome",
        "from md_qd_swarm.contracts import MethodSpec, PublicEpisodeSpec",
        "from md_qd_swarm.runtime.receipts import PublicActionOutcome",
        "from .helpers import rank_candidates",
    ),
)
def test_method_boundary_allows_only_public_method_abi(source: str) -> None:
    failures = _method_boundary_failures(METHOD_FILE, ast.parse(source))

    assert failures == []


@pytest.mark.parametrize(
    "source",
    (
        "import rivermark_benchmark",
        "from rivermark_benchmark.citylite_scene import resolve_city_lite_authority",
        "__import__('rivermark_benchmark.isaac_capture')",
        "import importlib\nimportlib.import_module('rivermark_benchmark')",
    ),
)
def test_repository_rejects_external_benchmark_runtime_imports(source: str) -> None:
    failures = _external_runtime_import_failures(Path("tools/probe.py"), ast.parse(source))
    assert failures


def test_repository_allows_project_citylite_adapter_import() -> None:
    tree = ast.parse("from md_qd_swarm.citylite_adapter import project_root")
    assert _external_runtime_import_failures(Path("tools/probe.py"), tree) == []

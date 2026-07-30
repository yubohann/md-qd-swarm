"""Fail-closed adapters and audit contracts for isolated upstream baselines."""

from aerocity_method.adapters.c2 import C2CaseRequirement, C2Protocol
from aerocity_method.adapters.external import (
    ExternalBaselineEntry,
    ExternalBaselineRegistry,
    audit_external_baselines,
)
from aerocity_method.adapters.falcon import (
    FALCON_DEVELOPMENT_SCHEMA_VERSION,
    FALCON_RUNTIME_SCHEMA_VERSION,
    FalconEpisodeMetrics,
    FalconProtocol,
    FalconScene,
    summarize_falcon_runtime,
)
from aerocity_method.adapters.marvel import (
    MarvelCandidate,
    MarvelEpisodeMetrics,
    MarvelProtocol,
    select_marvel_candidate,
)

__all__ = [
    "ExternalBaselineEntry",
    "ExternalBaselineRegistry",
    "audit_external_baselines",
    "C2CaseRequirement",
    "C2Protocol",
    "FALCON_DEVELOPMENT_SCHEMA_VERSION",
    "FALCON_RUNTIME_SCHEMA_VERSION",
    "FalconEpisodeMetrics",
    "FalconProtocol",
    "FalconScene",
    "MarvelCandidate",
    "MarvelEpisodeMetrics",
    "MarvelProtocol",
    "select_marvel_candidate",
    "summarize_falcon_runtime",
]

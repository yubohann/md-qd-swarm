"""Versioned public contracts and serialization helpers."""

from aerocity_method.contracts.io import canonical_sha256, write_json_atomic
from aerocity_method.contracts.models import ABI_VERSION

# The formal paper contract is intentionally single-scale. Receipts retain
# this value for provenance, but runtime entry points do not accept another fleet.
FORMAL_FLEET_SIZE = 4

__all__ = ["ABI_VERSION", "FORMAL_FLEET_SIZE", "canonical_sha256", "write_json_atomic"]

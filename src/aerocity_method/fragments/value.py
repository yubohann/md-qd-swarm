"""Fail-closed candidate value estimates for the RFG mechanism."""

from __future__ import annotations

from dataclasses import dataclass

from aerocity_method.contracts.io import finite_number, require_sha256


@dataclass(frozen=True, slots=True)
class CandidateValueEstimate:
    """An additive estimate plus an explicitly observed interaction term.

    A missing residual is an incomplete estimate, not an implicit zero.  This
    prevents a fragment-sum diagnostic from being reported as the full RFG
    candidate value.  Uncertainty is public model uncertainty and is checked
    before a caller may use the estimate for selective reuse.
    """

    additive_value: float
    interaction_residual: float | None
    uncertainty: float
    context_hash: str
    source_receipt_hashes: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "additive_value",
            finite_number(self.additive_value, "additive_value"),
        )
        if self.interaction_residual is not None:
            object.__setattr__(
                self,
                "interaction_residual",
                finite_number(self.interaction_residual, "interaction_residual"),
            )
        uncertainty = finite_number(self.uncertainty, "uncertainty")
        if uncertainty < 0.0:
            raise ValueError("uncertainty must be non-negative")
        object.__setattr__(self, "uncertainty", uncertainty)
        require_sha256(self.context_hash, "context_hash")
        hashes = tuple(self.source_receipt_hashes)
        if not hashes:
            raise ValueError("candidate estimate requires receipt evidence")
        for digest in hashes:
            require_sha256(digest, "source_receipt_hash")
        object.__setattr__(self, "source_receipt_hashes", hashes)

    @property
    def complete(self) -> bool:
        return self.interaction_residual is not None

    def total(self, *, max_uncertainty: float | None = None) -> float:
        if self.interaction_residual is None:
            raise ValueError("interaction residual is required for a complete candidate value")
        if max_uncertainty is not None:
            threshold = finite_number(max_uncertainty, "max_uncertainty")
            if threshold < 0.0:
                raise ValueError("max_uncertainty must be non-negative")
            if self.uncertainty > threshold:
                raise ValueError("candidate value uncertainty exceeds reuse threshold")
        return self.additive_value + self.interaction_residual

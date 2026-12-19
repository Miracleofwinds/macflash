"""Capability Router: strict model resolution and route-to-role capability validation."""

from __future__ import annotations

from typing import Any

from .registry import ModelRecord, resolve_model_record


class ModelNotFoundError(LookupError):
    """Raised when an explicitly requested model does not exist or no compatible default exists."""


class CapabilityMismatchError(ValueError):
    """Raised when an explicitly requested model does not support the requested API capability."""


def required_roles_for_path(path: str) -> tuple[str, ...]:
    p = path.split("?", 1)[0].rstrip("/").lower()
    if p in ("/v1/embeddings", "/embeddings", "/embedding"):
        return ("embedding",)
    if p in ("/v1/rerank", "/v1/reranking", "/rerank", "/reranking"):
        return ("rerank",)
    if p in ("/tokenize", "/detokenize"):
        return ("chat", "vision", "embedding", "rerank")
    return ("chat", "vision")


def route_model(
    records: dict[str, ModelRecord],
    workers: dict[str, Any],
    path: str,
    requested_model: str | None,
) -> ModelRecord:
    """Resolve the target model strictly without silent cross-model or cross-capability fallback."""
    allowed_roles = required_roles_for_path(path)
    req = (requested_model or "").strip()

    if req and req.lower() not in ("default", "auto"):
        rec = resolve_model_record(records, req, raise_on_ambiguous=True)
        if rec is None:
            raise ModelNotFoundError(f"Model not found: {req}")
        if rec.info.role not in allowed_roles:
            raise CapabilityMismatchError(
                f"Model '{rec.id}' has role '{rec.info.role}', which does not support route '{path}' "
                f"(requires one of: {', '.join(allowed_roles)})"
            )
        return rec

    # Default / auto routing: only select a model matching the route's capability
    for mid in workers.keys():
        rec = records.get(mid)
        if rec is not None and rec.info.role in allowed_roles:
            return rec
    for rec in records.values():
        if rec.info.role in allowed_roles:
            return rec

    raise ModelNotFoundError(
        f"No model available for route '{path}' (requires role in: {', '.join(allowed_roles)})"
    )

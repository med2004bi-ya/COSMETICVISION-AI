"""Typed API error used by Phase 5 routers for the shared error envelope."""

from __future__ import annotations


class APIError(Exception):
    """Raise from a route to return ``{"error": {"code", "message"}}``."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers

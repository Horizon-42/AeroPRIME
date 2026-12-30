"""What an endpoint answers when it does not answer: one class for each status a request can be told (audit E1,
2026-11-04). The HTTP layer (`http_server`) maps an `HttpError` to its ``status``; every other exception is the
backend's own fault, a 500 with its reason. Stdlib only: the live executor's errors subclass these without importing
the server, and an error of this module's constructor raised in the casadi worker crosses the process boundary (it
pickles: ``cls(*args)``; a subclass with a constructor of its own, e.g. the Solve service's, is raised in the backend
only)."""

from __future__ import annotations

from typing import Any


class HttpError(Exception):
    """A request the backend answers with ``status``: the message, and the answer's own ``fields`` beside it."""

    status = 500

    def __init__(self, message: str, fields: dict[str, Any] | None = None) -> None:
        super().__init__(message, fields or {})

    def __str__(self) -> str:
        return self.args[0]

    @property
    def fields(self) -> dict[str, Any]:
        return self.args[1]


class Refused(HttpError, ValueError):
    """The request is not one the backend can answer: a field missing, of the wrong kind or out of its range (400). A
    bad value, hence a `ValueError` too; a plain `ValueError` is still the backend's own fault (500)."""

    status = 400


class NotFound(HttpError):
    """The request names what the backend does not have: an airport, a set, a job, a route (404)."""

    status = 404


class Conflict(HttpError):
    """The request clashes with the backend's state: a newer request of the page, a job running, a file of another
    format (409)."""

    status = 409


class NotReady(HttpError):
    """What the request needs is not open yet; the answer carries its ``state`` and the page asks again (503)."""

    status = 503

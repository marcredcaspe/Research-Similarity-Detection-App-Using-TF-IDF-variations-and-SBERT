"""Project-wide DRF exception handling."""

from __future__ import annotations

import logging

from rest_framework.response import Response
from rest_framework.views import exception_handler as drf_exception_handler

from engine.errors import EngineError

logger = logging.getLogger(__name__)


def api_exception_handler(exc, context):
    """
    Map engine errors onto their own HTTP status codes.

    Without this an ``EngineError`` raised below the view layer -- from the
    indexing service, say -- becomes an unhandled 500 with a stack trace. Engine
    errors already carry the right status and a machine-readable code, so they
    are translated rather than swallowed.
    """
    if isinstance(exc, EngineError):
        logger.warning(
            'Engine error in %s: %s',
            context.get('view').__class__.__name__ if context.get('view') else '?',
            exc.message,
        )
        return Response(exc.as_payload(), status=exc.status_code)

    return drf_exception_handler(exc, context)

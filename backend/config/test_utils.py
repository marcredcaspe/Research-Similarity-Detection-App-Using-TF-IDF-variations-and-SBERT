"""
Test helpers.

The throttle helper exists because of a DRF implementation detail that is easy to
get wrong. ``SimpleRateThrottle`` binds the rate table once, at class-definition
time::

    class SimpleRateThrottle(BaseThrottle):
        THROTTLE_RATES = api_settings.DEFAULT_THROTTLE_RATES

That is a *class attribute*, evaluated when ``rest_framework.throttling`` is first
imported. ``override_settings(REST_FRAMEWORK=...)`` updates ``api_settings`` but
cannot reach the already-bound class attribute, so a test that overrides
``DEFAULT_THROTTLE_RATES`` and expects it to take effect will silently keep using
the project's real limits.

Two consequences this module handles:

1. A test asserting that throttling *fires* must patch the class attribute.
2. A test that merely issues many requests must raise the limits, or it will trip
   the real ones -- and because the throttle counter lives in the cache, which
   persists across tests in a single process, the failure surfaces in whichever
   test happens to run last rather than in the one at fault.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest import mock

from django.core.cache import cache
from rest_framework.throttling import SimpleRateThrottle

#: Limits high enough that no test trips them by accident.
UNLIMITED_RATES = {
    'login': '10000/min',
    'register': '10000/min',
    'compare': '10000/min',
}


@contextmanager
def throttle_rates(**rates: str):
    """
    Apply throttle rates for the duration of the block, and reset the counters.

    Args:
        **rates: Scope name to rate string, e.g. ``login='3/min'``. Scopes not
            named keep the generous defaults from :data:`UNLIMITED_RATES`.

    Usage::

        with throttle_rates(login='3/min'):
            ...          # the fourth login attempt is rejected with 429
    """
    merged = {**UNLIMITED_RATES, **rates}
    # The cache holds request counts keyed by scope and client identity. Without
    # clearing it, counts from an earlier test leak into this one.
    cache.clear()
    with mock.patch.object(SimpleRateThrottle, 'THROTTLE_RATES', merged):
        try:
            yield
        finally:
            cache.clear()


@contextmanager
def no_throttling():
    """Raise every limit out of the way, for tests not about rate limiting."""
    with throttle_rates():
        yield

"""
Typed engine exceptions.

The engine never raises bare ``Exception`` and never lets a missing optional
dependency propagate as an ``ImportError`` into a request. Every failure mode
that a caller might reasonably want to handle has its own class here, so views
can map engine problems onto meaningful HTTP responses instead of 500s.
"""


class EngineError(Exception):
    """Base class for every error raised by the similarity engine."""

    #: Short machine-readable code surfaced in API error payloads.
    code = 'engine_error'

    #: HTTP status a view should use when this error reaches the API boundary.
    status_code = 500

    def __init__(self, message: str, *, detail: dict | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail or {}

    def as_payload(self) -> dict:
        """Serialise the error for an API response body."""
        payload = {'code': self.code, 'detail': self.message}
        if self.detail:
            payload['context'] = self.detail
        return payload


class EngineConfigurationError(EngineError):
    """
    The engine was asked to run with an invalid configuration.

    Raised for an unknown mode, an unknown TF-IDF variant, or weights that do
    not form a convex combination. A Django system check surfaces these at
    ``manage.py check`` time so a typo in ``settings.py`` is caught on startup
    rather than on a student's first comparison.
    """

    code = 'engine_misconfigured'
    status_code = 500


class UnknownVariantError(EngineConfigurationError):
    """A TF-IDF variant was requested by a name that is not registered."""

    code = 'unknown_tfidf_variant'


class UnknownModeError(EngineConfigurationError):
    """A similarity mode was requested by a name that is not supported."""

    code = 'unknown_mode'


class ComponentUnavailableError(EngineError):
    """
    A scoring component cannot run in this deployment.

    This is the error behind "use TF-IDF and SBERT separately without crashing":
    when ``sentence-transformers`` is not installed, or its model weights have
    never been downloaded, SBERT raises this instead of an ``ImportError`` or an
    ``OSError``. Hybrid mode catches it and degrades to lexical-only scoring;
    an explicit ``mode='sbert'`` request surfaces it as a clean 503.
    """

    code = 'component_unavailable'
    status_code = 503

    def __init__(self, component: str, message: str, *, detail: dict | None = None):
        super().__init__(message, detail=detail)
        self.component = component

    def as_payload(self) -> dict:
        payload = super().as_payload()
        payload['component'] = self.component
        return payload


class EmptyCorpusError(EngineError):
    """There are no archived documents to compare a query against."""

    code = 'empty_corpus'
    status_code = 400


class EmptyQueryError(EngineError):
    """The query contained no usable content once sanitised and tokenised."""

    code = 'empty_query'
    status_code = 400

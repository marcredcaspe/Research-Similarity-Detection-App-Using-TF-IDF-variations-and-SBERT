"""
TF-IDF variant package.

Three interchangeable term-frequency weighting schemes, each in its own module
and each usable on its own:

- :mod:`engine.tfidf.raw`          ``TF = f(t,d)``                     (default)
- :mod:`engine.tfidf.logarithmic`  ``TF = 1 + log(f(t,d))``
- :mod:`engine.tfidf.augmented`    ``TF = 0.5 + 0.5 f / max f``

All three inherit every other step -- vocabulary, smoothed IDF, L2
normalisation, cosine, and the step-by-step breakdown -- from
:mod:`engine.tfidf.base`, so they differ in exactly one function and are
therefore genuinely comparable.

Selecting a variant
-------------------
Set it once in ``settings.py``::

    SIMILARITY_ENGINE = {'TFIDF_VARIANT': 'logarithmic', ...}

or ask for one directly::

    from engine.tfidf import get_variant

    variant = get_variant('augmented')
    index = variant.fit(corpus_tokens)

An unregistered name raises :class:`engine.errors.UnknownVariantError` -- a typed
error carrying the list of valid names -- rather than a ``KeyError`` or an
``AttributeError``. Combined with the Django system check in
:mod:`engine.config`, a bad variant name in settings is caught at startup.
"""

from __future__ import annotations

from ..errors import UnknownVariantError
from .augmented import AugmentedTFIDF
from .base import LexicalIndex, TFIDFVariant
from .logarithmic import LogarithmicTFIDF
from .raw import RawTFIDF

#: Registry of every available variant, keyed by its settings name.
VARIANT_REGISTRY: dict[str, type[TFIDFVariant]] = {
    RawTFIDF.name: RawTFIDF,
    LogarithmicTFIDF.name: LogarithmicTFIDF,
    AugmentedTFIDF.name: AugmentedTFIDF,
}

#: Alias -> canonical name, so shorthand in settings resolves instead of failing.
VARIANT_ALIASES: dict[str, str] = {
    'natural': RawTFIDF.name,
    'count': RawTFIDF.name,
    'log': LogarithmicTFIDF.name,
    'sublinear': LogarithmicTFIDF.name,
    'logarithmic_tf': LogarithmicTFIDF.name,
    'aug': AugmentedTFIDF.name,
    'normalized': AugmentedTFIDF.name,
}

#: Variants are stateless, so one shared instance each is safe and avoids
#: reallocating on every request. Nothing about a variant mutates after
#: construction -- the fitted state lives in the LexicalIndex it returns.
_INSTANCES: dict[str, TFIDFVariant] = {
    name: cls() for name, cls in VARIANT_REGISTRY.items()
}


def canonical_variant_name(name: str) -> str:
    """Resolve aliases and casing to a registered variant name."""
    candidate = str(name).strip().lower().replace('-', '_')
    return VARIANT_ALIASES.get(candidate, candidate)


def get_variant(name: str) -> TFIDFVariant:
    """
    Look up a variant by name.

    Args:
        name: A registered name or documented alias, case-insensitive.

    Returns:
        The shared, stateless variant instance.

    Raises:
        UnknownVariantError: If the name is not registered. The error carries
            the valid names so the message is actionable.
    """
    canonical = canonical_variant_name(name)
    variant = _INSTANCES.get(canonical)
    if variant is None:
        raise UnknownVariantError(
            f'Unknown TF-IDF variant {name!r}. Valid variants are: '
            f'{", ".join(sorted(VARIANT_REGISTRY))}.',
            detail={'received': name, 'valid': sorted(VARIANT_REGISTRY)},
        )
    return variant


def available_variants() -> list[dict]:
    """Metadata for every variant, for the engine-configuration endpoint."""
    return [_INSTANCES[name].describe() for name in sorted(VARIANT_REGISTRY)]


__all__ = [
    'TFIDFVariant',
    'LexicalIndex',
    'RawTFIDF',
    'LogarithmicTFIDF',
    'AugmentedTFIDF',
    'VARIANT_REGISTRY',
    'get_variant',
    'available_variants',
    'canonical_variant_name',
]

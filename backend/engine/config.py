"""
Engine configuration: one place that decides which scoring mode and which
TF-IDF variant a comparison runs with.

Everything is driven by a single ``SIMILARITY_ENGINE`` dict in ``settings.py``::

    SIMILARITY_ENGINE = {
        'MODE': 'hybrid',            # 'hybrid' | 'tfidf' | 'sbert'
        'TFIDF_VARIANT': 'raw',      # 'raw' | 'logarithmic' | 'augmented'
        'WEIGHTS': {'tfidf': 0.4, 'sbert': 0.6},
        'TOP_K': 5,
        'SBERT_MODEL': 'all-MiniLM-L6-v2',
        'ALLOW_DEGRADED': True,
        'MAX_INPUT_CHARS': 10000,
        'SBERT_LONG_TEXT': 'truncate',  # 'truncate' | 'chunk'
    }

Two properties matter and are the reason this module exists:

1. **Configuration is read per call, never cached at import time.** The previous
   engine read its weights in ``SimilarityEngine.__init__`` and built a module
   level singleton, so ``override_settings`` in a test and any runtime change
   were silently ignored. Here ``resolve()`` re-reads settings every time.

2. **Invalid configuration fails loudly and early.** ``check_engine_settings``
   is registered as a Django system check, so a typo like
   ``'TFIDF_VARIANT': 'logarthmic'`` is reported by ``manage.py check`` and
   blocks ``runserver`` with a message naming the valid options — instead of
   raising a 500 the first time a student presses "Run analysis".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from django.conf import settings
from django.core.checks import Error, register

from .errors import EngineConfigurationError, UnknownModeError, UnknownVariantError

# ── Vocabulary of valid choices ────────────────────────────────────────────

#: Scoring modes. ``hybrid`` is the default and combines a TF-IDF variant with
#: SBERT; ``tfidf`` and ``sbert`` run one component in complete isolation.
MODE_HYBRID = 'hybrid'
MODE_TFIDF = 'tfidf'
MODE_SBERT = 'sbert'

MODES: tuple[str, ...] = (MODE_HYBRID, MODE_TFIDF, MODE_SBERT)

MODE_LABELS: dict[str, str] = {
    MODE_HYBRID: 'Hybrid (TF-IDF + SBERT)',
    MODE_TFIDF: 'Lexical only (TF-IDF)',
    MODE_SBERT: 'Semantic only (SBERT)',
}

#: Registered TF-IDF variant names. The authoritative registry of *classes*
#: lives in ``engine.tfidf``; this tuple exists so configuration can be
#: validated without importing numpy or building any model.
VARIANT_RAW = 'raw'
VARIANT_LOGARITHMIC = 'logarithmic'
VARIANT_AUGMENTED = 'augmented'

VARIANTS: tuple[str, ...] = (VARIANT_RAW, VARIANT_LOGARITHMIC, VARIANT_AUGMENTED)

#: Accepted aliases, so a shorthand in settings.py does not hard-fail.
VARIANT_ALIASES: dict[str, str] = {
    'natural': VARIANT_RAW,
    'count': VARIANT_RAW,
    'log': VARIANT_LOGARITHMIC,
    'sublinear': VARIANT_LOGARITHMIC,
    'logarithmic_tf': VARIANT_LOGARITHMIC,
    'aug': VARIANT_AUGMENTED,
    'normalized': VARIANT_AUGMENTED,
}

#: How SBERT treats a text longer than the model's input limit (256 word
#: pieces for all-MiniLM-L6-v2). ``truncate`` is the behaviour the engine was
#: evaluated with: the model reads the first 256 word pieces and ignores the
#: rest. ``chunk`` splits the text at sentence boundaries into pieces that fit,
#: encodes each, and averages them (weighted by length), so the whole abstract
#: contributes. Text that already fits gives the identical vector either way.
LONG_TEXT_TRUNCATE = 'truncate'
LONG_TEXT_CHUNK = 'chunk'
LONG_TEXT_MODES: tuple[str, ...] = (LONG_TEXT_TRUNCATE, LONG_TEXT_CHUNK)


# ── Defaults ───────────────────────────────────────────────────────────────

DEFAULTS: dict = {
    'MODE': MODE_HYBRID,
    'TFIDF_VARIANT': VARIANT_RAW,
    'WEIGHTS': {'tfidf': 0.4, 'sbert': 0.6},
    'TOP_K': 5,
    'SBERT_MODEL': 'all-MiniLM-L6-v2',
    'ALLOW_DEGRADED': True,
    'MAX_INPUT_CHARS': 10000,
    'SBERT_LONG_TEXT': LONG_TEXT_TRUNCATE,
}

#: Floating point slack allowed when checking that the weights sum to 1.
WEIGHT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class EngineConfig:
    """A validated, immutable snapshot of the engine configuration."""

    mode: str
    variant: str
    alpha: float               # TF-IDF weight
    beta: float                # SBERT weight
    top_k: int
    sbert_model: str
    allow_degraded: bool
    max_input_chars: int
    warnings: tuple[str, ...] = field(default=())
    #: How SBERT handles text beyond its input limit; see LONG_TEXT_MODES.
    sbert_long_text: str = LONG_TEXT_TRUNCATE

    # ── Derived predicates, so callers stop comparing strings ──────────

    @property
    def uses_tfidf(self) -> bool:
        return self.mode in (MODE_HYBRID, MODE_TFIDF)

    @property
    def uses_sbert(self) -> bool:
        return self.mode in (MODE_HYBRID, MODE_SBERT)

    @property
    def is_hybrid(self) -> bool:
        return self.mode == MODE_HYBRID

    @property
    def mode_label(self) -> str:
        return MODE_LABELS[self.mode]

    def formula(self) -> str:
        """The scoring formula actually in force, for display and for logs."""
        if self.mode == MODE_HYBRID:
            return (
                f'S(total) = {self.alpha} x TF-IDF_cosine '
                f'+ {self.beta} x SBERT_cosine'
            )
        if self.mode == MODE_TFIDF:
            return 'S(total) = TF-IDF_cosine'
        return 'S(total) = SBERT_cosine'

    def describe(self) -> dict:
        """
        Serialise the active configuration for the API.

        The frontend renders this read-only so the interface always states which
        mode and which TF-IDF variant produced the numbers on screen.
        """
        # Resolved at call time rather than construction: PRESETS is defined
        # below this class, and the lookup is a handful of comparisons.
        preset = preset_for(self.mode, self.variant)
        return {
            'mode': self.mode,
            'mode_label': self.mode_label,
            # Null in semantic-only mode: a variant is still resolved internally
            # so the config stays uniform, but reporting one here would claim a
            # TF-IDF scheme took part in a score it had no role in.
            'tfidf_variant': self.variant if self.uses_tfidf else None,
            'preset': preset.key if preset else None,
            'preset_label': preset.label if preset else self.mode_label,
            'preset_short_label': preset.short_label if preset else self.mode_label,
            'weights': {'tfidf': self.alpha, 'sbert': self.beta},
            'top_k': self.top_k,
            'sbert_model': self.sbert_model,
            'sbert_long_text': self.sbert_long_text if self.uses_sbert else None,
            'formula': self.formula(),
            'uses_tfidf': self.uses_tfidf,
            'uses_sbert': self.uses_sbert,
            'available_modes': list(MODES),
            'available_variants': list(VARIANTS),
            'warnings': list(self.warnings),
        }

    def degraded_to_tfidf(self, reason: str) -> 'EngineConfig':
        """
        Return a lexical-only copy of this configuration.

        Used when hybrid mode is requested but SBERT is unavailable. Rather than
        failing the request, the engine reweights onto TF-IDF alone and records
        why, so the response is still useful and still honest about what ran.
        """
        return EngineConfig(
            mode=MODE_TFIDF,
            variant=self.variant,
            alpha=1.0,
            beta=0.0,
            top_k=self.top_k,
            sbert_model=self.sbert_model,
            allow_degraded=self.allow_degraded,
            max_input_chars=self.max_input_chars,
            warnings=self.warnings + (reason,),
            sbert_long_text=self.sbert_long_text,
        )


# ── Normalisation helpers ──────────────────────────────────────────────────

def normalize_mode(value: str | None) -> str:
    """Validate and canonicalise a mode name."""
    if value is None:
        return DEFAULTS['MODE']
    candidate = str(value).strip().lower()
    if candidate not in MODES:
        raise UnknownModeError(
            f"Unknown similarity mode {value!r}. Valid modes are: "
            f"{', '.join(MODES)}.",
            detail={'received': value, 'valid': list(MODES)},
        )
    return candidate


def normalize_variant(value: str | None) -> str:
    """
    Validate and canonicalise a TF-IDF variant name.

    Accepts the documented aliases (``log`` for ``logarithmic``, and so on) so
    that a reasonable shorthand in ``settings.py`` works rather than erroring.
    """
    if value is None:
        return DEFAULTS['TFIDF_VARIANT']
    candidate = str(value).strip().lower().replace('-', '_')
    candidate = VARIANT_ALIASES.get(candidate, candidate)
    if candidate not in VARIANTS:
        raise UnknownVariantError(
            f"Unknown TF-IDF variant {value!r}. Valid variants are: "
            f"{', '.join(VARIANTS)}.",
            detail={'received': value, 'valid': list(VARIANTS)},
        )
    return candidate


def normalize_long_text(value: str | None) -> str:
    """Validate how SBERT treats text longer than its input limit."""
    if value is None:
        return LONG_TEXT_TRUNCATE
    candidate = str(value).strip().lower()
    if candidate not in LONG_TEXT_MODES:
        raise EngineConfigurationError(
            f"Unknown SBERT_LONG_TEXT {value!r}. Valid values are: "
            f"{', '.join(LONG_TEXT_MODES)}.",
            detail={'received': value, 'valid': list(LONG_TEXT_MODES)},
        )
    return candidate


def _engine_settings() -> dict:
    """Merge ``settings.SIMILARITY_ENGINE`` over the defaults."""
    configured = getattr(settings, 'SIMILARITY_ENGINE', None) or {}
    if not isinstance(configured, dict):
        raise EngineConfigurationError(
            'SIMILARITY_ENGINE must be a dict, got '
            f'{type(configured).__name__}.'
        )
    merged = dict(DEFAULTS)
    merged.update(configured)
    return merged


def _normalize_weights(raw: object, mode: str) -> tuple[float, float]:
    """
    Validate the hybrid weights.

    In the single-component modes the weights are forced to 1/0 or 0/1, because
    a lexical-only score scaled by 0.4 would report 40% for an identical
    document -- a bug the old code would have had if its mode had been
    switchable.
    """
    if mode == MODE_TFIDF:
        return 1.0, 0.0
    if mode == MODE_SBERT:
        return 0.0, 1.0

    if not isinstance(raw, dict):
        raise EngineConfigurationError(
            "SIMILARITY_ENGINE['WEIGHTS'] must be a dict with 'tfidf' and "
            f"'sbert' keys, got {type(raw).__name__}."
        )

    try:
        alpha = float(raw.get('tfidf', DEFAULTS['WEIGHTS']['tfidf']))
        beta = float(raw.get('sbert', DEFAULTS['WEIGHTS']['sbert']))
    except (TypeError, ValueError) as exc:
        raise EngineConfigurationError(
            f"SIMILARITY_ENGINE['WEIGHTS'] values must be numbers: {exc}"
        ) from exc

    if alpha < 0 or beta < 0:
        raise EngineConfigurationError(
            f'Similarity weights must be non-negative, got tfidf={alpha}, '
            f'sbert={beta}.'
        )
    if not math.isclose(alpha + beta, 1.0, abs_tol=WEIGHT_TOLERANCE):
        raise EngineConfigurationError(
            f'Similarity weights must sum to 1.0, got tfidf={alpha} + '
            f'sbert={beta} = {alpha + beta}.'
        )
    return alpha, beta


def validate_weights(alpha: float, beta: float) -> tuple[float, float]:
    """
    Validate a hybrid weight pair supplied at run time.

    The same rules as ``SIMILARITY_ENGINE['WEIGHTS']``: both non-negative and
    summing to one, so a sensitivity run can never score with a split the
    configured default would have been refused for.

    Raises:
        EngineConfigurationError: Naming the pair that was rejected.
    """
    return _normalize_weights({'tfidf': alpha, 'sbert': beta}, MODE_HYBRID)


def _positive_int(raw: object, key: str, minimum: int = 1) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise EngineConfigurationError(
            f"SIMILARITY_ENGINE['{key}'] must be an integer, got {raw!r}."
        ) from exc
    if value < minimum:
        raise EngineConfigurationError(
            f"SIMILARITY_ENGINE['{key}'] must be >= {minimum}, got {value}."
        )
    return value


def resolve(
    *,
    mode: str | None = None,
    variant: str | None = None,
    top_k: int | None = None,
    weights: tuple[float, float] | None = None,
) -> EngineConfig:
    """
    Build a validated :class:`EngineConfig` from settings.

    Settings supply the defaults; the keyword arguments exist so tests and
    management commands can score the same query under a different mode or
    variant without mutating global state. Over HTTP, only an administrator can
    reach them: through a preset on a comparison, or through the sensitivity
    analysis, which passes ``weights`` as ``(alpha, beta)``. The weights apply to
    hybrid mode only; the single-component modes always force 1/0 or 0/1.
    """
    conf = _engine_settings()

    resolved_mode = normalize_mode(mode if mode is not None else conf['MODE'])
    resolved_variant = normalize_variant(
        variant if variant is not None else conf['TFIDF_VARIANT']
    )
    raw_weights = (
        {'tfidf': weights[0], 'sbert': weights[1]}
        if weights is not None else conf['WEIGHTS']
    )
    alpha, beta = _normalize_weights(raw_weights, resolved_mode)

    return EngineConfig(
        mode=resolved_mode,
        variant=resolved_variant,
        alpha=alpha,
        beta=beta,
        top_k=_positive_int(top_k if top_k is not None else conf['TOP_K'], 'TOP_K'),
        sbert_model=str(conf['SBERT_MODEL']),
        allow_degraded=bool(conf['ALLOW_DEGRADED']),
        max_input_chars=_positive_int(
            conf['MAX_INPUT_CHARS'], 'MAX_INPUT_CHARS', minimum=100
        ),
        sbert_long_text=normalize_long_text(conf['SBERT_LONG_TEXT']),
    )


# ── Presets ────────────────────────────────────────────────────────────────
#
# The named combinations of mode and variant that the interface offers. They
# exist so that the selector, the API and the documentation cannot drift apart
# on what is available, and so a stored comparison can be described in one
# phrase rather than two fields.
#
# Every combination is a mode plus a variant, so nothing here adds capability
# the engine did not already have -- it is a vocabulary over the existing axes.


@dataclass(frozen=True)
class EnginePreset:
    """One offered combination of scoring mode and TF-IDF variant."""

    key: str
    label: str
    short_label: str
    mode: str
    #: None for the semantic-only preset, where no TF-IDF variant applies.
    variant: str | None
    description: str

    def as_dict(self) -> dict:
        return {
            'key': self.key,
            'label': self.label,
            'short_label': self.short_label,
            'mode': self.mode,
            'variant': self.variant,
            'description': self.description,
            'uses_sbert': self.mode in (MODE_HYBRID, MODE_SBERT),
        }


PRESETS: tuple[EnginePreset, ...] = (
    EnginePreset(
        key='hybrid-raw',
        label='Hybrid: Raw TF-IDF + SBERT',
        short_label='Hybrid (raw)',
        mode=MODE_HYBRID, variant=VARIANT_RAW,
        description='Counts terms as they appear. The default.',
    ),
    EnginePreset(
        key='hybrid-logarithmic',
        label='Hybrid: Logarithmic TF-IDF + SBERT',
        short_label='Hybrid (logarithmic)',
        mode=MODE_HYBRID, variant=VARIANT_LOGARITHMIC,
        description='Repetition counts for less.',
    ),
    EnginePreset(
        key='hybrid-augmented',
        label='Hybrid: Augmented TF-IDF + SBERT',
        short_label='Hybrid (augmented)',
        mode=MODE_HYBRID, variant=VARIANT_AUGMENTED,
        description='Ignores document length. Suits short titles.',
    ),
    EnginePreset(
        key='tfidf-raw',
        label='Raw TF-IDF only',
        short_label='Raw TF-IDF',
        mode=MODE_TFIDF, variant=VARIANT_RAW,
        description='Word matching only.',
    ),
    EnginePreset(
        key='tfidf-logarithmic',
        label='Logarithmic TF-IDF only',
        short_label='Logarithmic TF-IDF',
        mode=MODE_TFIDF, variant=VARIANT_LOGARITHMIC,
        description='Word matching, repetition counts for less.',
    ),
    EnginePreset(
        key='tfidf-augmented',
        label='Augmented TF-IDF only',
        short_label='Augmented TF-IDF',
        mode=MODE_TFIDF, variant=VARIANT_AUGMENTED,
        description='Word matching, ignoring document length.',
    ),
    EnginePreset(
        key='sbert',
        label='SBERT only',
        short_label='SBERT',
        mode=MODE_SBERT, variant=None,
        description='Meaning only, ignoring shared words.',
    ),
)

PRESET_BY_KEY: dict[str, EnginePreset] = {p.key: p for p in PRESETS}


def preset_for(mode: str, variant: str | None) -> EnginePreset | None:
    """Find the preset matching a mode and variant, if one exists."""
    for preset in PRESETS:
        if preset.mode != mode:
            continue
        if preset.mode == MODE_SBERT or preset.variant == variant:
            return preset
    return None


def resolve_preset(key: str) -> tuple[str, str | None]:
    """
    Turn a preset key into ``(mode, variant)``.

    Raises:
        EngineConfigurationError: If the key is not one of the offered
            combinations. Listing them keeps the message actionable.
    """
    preset = PRESET_BY_KEY.get(str(key).strip().lower())
    if preset is None:
        raise EngineConfigurationError(
            f'Unknown engine preset {key!r}. Valid presets are: '
            f'{", ".join(PRESET_BY_KEY)}.',
            detail={'received': key, 'valid': list(PRESET_BY_KEY)},
        )
    return preset.mode, preset.variant


def describe_presets() -> list[dict]:
    """Every offered combination, for the selector and the documentation."""
    return [preset.as_dict() for preset in PRESETS]


# ── Django system check ────────────────────────────────────────────────────

@register()
def check_engine_settings(app_configs, **kwargs):
    """
    Validate ``SIMILARITY_ENGINE`` during ``manage.py check``.

    This is what turns a configuration typo from a runtime 500 into a startup
    error that names the valid options.
    """
    try:
        resolve()
    except EngineConfigurationError as exc:
        return [
            Error(
                str(exc),
                hint=(
                    "Check SIMILARITY_ENGINE in config/settings.py. "
                    f"MODE must be one of {MODES}; TFIDF_VARIANT must be one "
                    f"of {VARIANTS}; WEIGHTS['tfidf'] + WEIGHTS['sbert'] must "
                    "equal 1.0."
                ),
                id='engine.E001',
            )
        ]
    return []

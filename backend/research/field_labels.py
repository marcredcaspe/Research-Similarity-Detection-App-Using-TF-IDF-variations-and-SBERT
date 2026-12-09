"""
Field labels under a chosen engine preset.

The domain and technique saved on each record were assigned by the configured
default engine (``SIMILARITY_ENGINE`` in ``settings.py``). This module answers a
different question: *what would the fields be under another preset?* The archive
screen uses it to let an administrator switch the classification method the same
way the comparison screen switches the scoring method. Other roles always see
the stored labels; the views refuse them a non-default preset.

Nothing here writes to the database. A preview is computed, cached against the
state of the archive, and thrown away when the archive changes, so one viewer's
choice never alters another viewer's statistics or the stored labels. Making a
different preset the permanent default is still a ``settings.py`` change
followed by ``manage.py classify_fields --force``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from django.core.cache import cache
from django.db.models import Count, Max

from engine import config as engine_config
from engine.errors import ComponentUnavailableError

from .models import ResearchArchive

#: Classifying the archive costs one TF-IDF fit per axis plus encoding the field
#: descriptors, so a preview is kept until the archive changes. The key carries
#: the archive's state, so the timeout only bounds memory, not staleness.
CACHE_SECONDS = 60 * 60


@dataclass(frozen=True)
class FieldLabel:
    """One record's fields under one preset."""

    domain: str
    technique: str
    domain_confidence: float = 0.0
    technique_confidence: float = 0.0


@dataclass(frozen=True)
class LabelSet:
    """Every record's fields under one preset."""

    preset: dict
    #: True when these are the labels saved on the records (the default preset),
    #: in which case ``labels`` is empty and callers read the columns directly.
    stored: bool
    labels: dict
    warnings: tuple = ()

    def label_of(self, record_id: int) -> FieldLabel | None:
        return self.labels.get(record_id)

    def describe(self) -> dict:
        """What produced these fields, for the API response."""
        return {
            'preset': self.preset['key'],
            'label': self.preset['label'],
            'short_label': self.preset['short_label'],
            'mode': self.preset['mode'],
            'variant': self.preset['variant'],
            'stored': self.stored,
            'warnings': list(self.warnings),
        }


def archive_stamp() -> str:
    """
    A short digest of the archive's state.

    Row count plus the latest edit and classification times: adding, editing,
    removing or re-classifying a study changes it, which retires every cached
    statistic and preview computed from the old archive.
    """
    stamp = ResearchArchive.objects.aggregate(
        n=Count('id'), last=Max('classified_at'), touched=Max('updated_at'),
    )
    # Hashed, because the raw stamp contains spaces and colons from the
    # timestamps. Those are legal for the local-memory backend but not for
    # memcached, which warns and then silently degrades.
    return hashlib.sha1(
        f"{stamp['n']}|{stamp['last']}|{stamp['touched']}".encode('utf-8')
    ).hexdigest()[:24]


def default_preset_key() -> str | None:
    """The preset matching ``SIMILARITY_ENGINE``, i.e. the stored labels."""
    return engine_config.resolve().describe()['preset']


def is_default(preset_key: str | None) -> bool:
    return not preset_key or preset_key == default_preset_key()


def labels_for(preset_key: str | None) -> LabelSet:
    """
    The archive's fields under a preset.

    Args:
        preset_key: A key from :data:`engine.config.PRESET_BY_KEY`, already
            validated by the caller. ``None`` or the default preset returns the
            stored labels without classifying anything.

    Raises:
        ComponentUnavailableError: SBERT-only was requested and SBERT cannot
            run. A hybrid preset in the same situation degrades to word matching
            and says so in ``warnings`` instead, as a comparison does.
    """
    default_key = default_preset_key()
    key = preset_key or default_key
    preset = engine_config.PRESET_BY_KEY[key].as_dict()

    if key == default_key:
        return LabelSet(preset=preset, stored=True, labels={})

    cache_key = f'field-labels-{key}-{archive_stamp()}'
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    label_set = _classify(preset)
    cache.set(cache_key, label_set, CACHE_SECONDS)
    return label_set


def _classify(preset: dict) -> LabelSet:
    """Run the classifier over the whole archive under one preset."""
    from engine.classifier import field_classifier  # noqa: PLC0415
    from engine.sbert_engine import get_sbert_engine  # noqa: PLC0415

    from .indexing import load_documents  # noqa: PLC0415

    warnings: list[str] = []
    use_semantic = True
    if preset['uses_sbert'] and not get_sbert_engine().availability()['available']:
        if preset['mode'] == engine_config.MODE_SBERT:
            raise ComponentUnavailableError(
                'sbert',
                'Semantic scoring is unavailable on this server, so the archive '
                'cannot be classified by SBERT alone. Choose a method that uses '
                'TF-IDF.',
            )
        use_semantic = False
        warnings.append(
            'Semantic scoring is unavailable, so these fields use word matching '
            'only.'
        )

    documents = load_documents()
    results = field_classifier.classify(
        documents,
        mode=preset['mode'],
        variant=preset['variant'],
        use_semantic=use_semantic,
    )
    labels = {
        doc.id: FieldLabel(
            domain=result.domain.field_key,
            technique=result.technique.field_key,
            domain_confidence=result.domain.confidence,
            technique_confidence=result.technique.confidence,
        )
        for doc, result in zip(documents, results)
    }
    return LabelSet(
        preset=preset, stored=False, labels=labels, warnings=tuple(warnings)
    )

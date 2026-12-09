"""
Research models.

- :class:`ResearchArchive`  -- an archived study.
- :class:`LexicalIndex`     -- its preprocessed token list.
- :class:`SemanticVector`   -- its SBERT embedding.
- :class:`SimilarityLog`    -- a record of one comparison.
"""

from __future__ import annotations

import hashlib

import numpy as np
from django.conf import settings
from django.db import models


#: Days a removed study stays in the recycle bin before it is deleted for good.
RECYCLE_BIN_DAYS = 30


class ActiveResearchManager(models.Manager):
    """
    Archived studies that are not in the recycle bin.

    The default manager, so every existing query -- comparison, archive list,
    trends, duplicate-title check, index coverage -- ignores removed studies
    without each having to remember to filter them out.
    """

    def get_queryset(self):
        return super().get_queryset().filter(deleted_at__isnull=True)


class ResearchArchive(models.Model):
    """An archived study that proposals are compared against."""

    title = models.TextField()
    abstract = models.TextField()

    #: SHA-256 of the normalised title, indexed for duplicate detection.
    #:
    #: MySQL cannot index an unbounded TEXT column, and the previous code
    #: deduplicated with ``get_or_create(title=...)`` on exactly such a column --
    #: a full table scan on every insert, and no constraint at all, so re-running
    #: the SQL seed silently duplicated all 100 rows.
    #:
    #: Indexed rather than ``unique``: a UNIQUE constraint could not be applied
    #: to an existing archive without deleting whatever duplicate rows it already
    #: contains, and silently destroying archived studies to satisfy a schema
    #: change is not an acceptable trade. Uniqueness is enforced in
    #: ``ResearchWriteSerializer`` for every write that goes through the API, and
    #: ``manage.py reindex --report-duplicates`` lists any that predate it.
    title_hash = models.CharField(
        max_length=64,
        db_index=True,
        editable=False,
        default='',
        help_text='SHA-256 of the case-folded, whitespace-normalised title.',
    )

    added_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name='added_research',
    )

    #: Year the study was completed. Optional, because the archive was seeded
    #: without it. Trend charts fall back to the date the record was added.
    publication_year = models.PositiveIntegerField(
        null=True, blank=True, db_index=True,
        help_text='Year the study was completed, if known.',
    )

    # ── Field classification ───────────────────────────────────────────
    # Written by engine.classifier, which scores this study against the
    # taxonomy descriptors using the same TF-IDF/SBERT similarity the
    # comparison engine uses.
    #
    # Two independent axes: the domain is the problem area the work serves
    # ("agriculture"), the technique is the technology it uses ("vision").
    # A single combined axis loses one or the other, because a study such as
    # "Rice Leaf Disease Classification Using CNN" is genuinely both.
    #
    # Blank means never classified; 'unclassified' means classified and
    # nothing matched with enough confidence.

    research_domain = models.CharField(
        max_length=32, blank=True, default='', db_index=True,
        help_text='Domain key from engine.taxonomy, or "unclassified".',
    )
    domain_confidence = models.FloatField(
        default=0.0,
        help_text="Assigned domain's share of this study's total affinity.",
    )
    research_technique = models.CharField(
        max_length=32, blank=True, default='', db_index=True,
        help_text='Technique key from engine.taxonomy, or "unclassified".',
    )
    technique_confidence = models.FloatField(default=0.0)

    field_scores = models.JSONField(
        default=dict, blank=True,
        help_text='Full affinity distribution for both axes, for explaining '
                  'why a study was placed where it was.',
    )
    classified_at = models.DateTimeField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    # ── Recycle bin ────────────────────────────────────────────────────
    # Removing a study moves it here instead of deleting it, so a mistaken
    # removal can be undone. Its stored index is kept, so a restore is instant.
    deleted_at = models.DateTimeField(null=True, blank=True, db_index=True)
    deleted_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name='removed_research',
    )

    #: Studies not in the recycle bin. Declared first, so it is the default.
    objects = ActiveResearchManager()
    #: Every study, including those in the recycle bin.
    all_objects = models.Manager()

    class Meta:
        db_table = 'research_archive'
        ordering = ['-created_at']
        # Related lookups (an index row's study) must still reach a study in
        # the bin, so the base manager stays unfiltered.
        base_manager_name = 'all_objects'
        indexes = [
            models.Index(fields=['-created_at'], name='research_created_idx'),
            models.Index(
                fields=['research_domain', '-created_at'],
                name='research_domain_idx',
            ),
            models.Index(
                fields=['research_technique'], name='research_technique_idx'
            ),
        ]

    def __str__(self):
        return self.title[:80]

    @staticmethod
    def hash_title(title: str) -> str:
        """Normalise and hash a title for duplicate detection."""
        normalized = ' '.join((title or '').split()).casefold()
        return hashlib.sha256(normalized.encode('utf-8')).hexdigest()

    def save(self, *args, **kwargs):
        self.title_hash = self.hash_title(self.title)
        super().save(*args, **kwargs)

    @property
    def combined_text(self) -> str:
        """Title and abstract as one string -- what both engines index."""
        return f'{self.title}. {self.abstract}'

    @property
    def is_indexed(self) -> bool:
        """Whether a usable lexical index exists for this record."""
        index = getattr(self, 'lexical_index', None)
        return bool(index and index.tokens)

    @property
    def domain_label(self) -> str:
        """Display name of the assigned domain."""
        from engine.taxonomy import AXIS_DOMAIN, label_for  # noqa: PLC0415

        return label_for(self.research_domain, AXIS_DOMAIN)

    @property
    def technique_label(self) -> str:
        """Display name of the assigned technique."""
        from engine.taxonomy import AXIS_TECHNIQUE, label_for  # noqa: PLC0415

        return label_for(self.research_technique, AXIS_TECHNIQUE)

    @property
    def trend_year(self) -> int:
        """
        The year this study counts toward in trend statistics.

        Publication year when known, otherwise the year the record was added --
        which is the best available signal for an archive seeded without dates.
        """
        if self.publication_year:
            return self.publication_year
        return self.created_at.year if self.created_at else 0


class LexicalIndex(models.Model):
    """
    Preprocessed tokens for one archived study.

    This replaces the previous ``tfidf_data`` field, which stored per-term TF-IDF
    weights computed over a corpus of **one document**. IDF over a single
    document is constant for every term, so those weights carried no
    discriminative information -- and nothing ever read them: the engine refit its
    vectorizer over the whole corpus on every request regardless.

    Storing *tokens* instead is what makes pre-indexing real. TF-IDF weights are
    corpus-relative and cannot be precomputed per document, but tokenisation and
    lemmatisation are per-document and are by far the expensive part -- the old
    engine ran the full spaCy pipeline over all ~115 archived documents on every
    single comparison. With tokens stored, a comparison only counts them.
    """

    research = models.OneToOneField(
        ResearchArchive,
        on_delete=models.CASCADE,
        related_name='lexical_index',
    )
    tokens = models.JSONField(
        default=list,
        help_text='Preprocessed token list, in document order.',
    )
    token_count = models.PositiveIntegerField(default=0)

    #: Which preprocessing backend produced these tokens. A mixed archive --
    #: some documents indexed with spaCy, others with the regex fallback -- is
    #: not directly comparable, so it needs to be visible.
    backend = models.CharField(max_length=32, default='spacy')

    #: Fingerprint of the source text, so a reindex can skip unchanged records.
    source_hash = models.CharField(max_length=64, blank=True, default='')

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'lexical_index'
        verbose_name_plural = 'lexical indexes'

    def __str__(self):
        return f'{self.token_count} tokens for: {self.research.title[:50]}'

    @staticmethod
    def hash_source(text: str) -> str:
        return hashlib.sha256((text or '').encode('utf-8')).hexdigest()


class SemanticVector(models.Model):
    """
    SBERT embedding for one archived study.

    Stored as raw little-endian float32 bytes, not as a pickle. The previous
    implementation used ``pickle.dumps``/``pickle.loads`` on a ``BinaryField``,
    which made loading a database row equivalent to executing whatever that row
    contained, and tied the stored format to a numpy version.
    """

    research = models.OneToOneField(
        ResearchArchive,
        on_delete=models.CASCADE,
        related_name='semantic_vector',
    )
    vector_blob = models.BinaryField(
        help_text='Raw little-endian float32 embedding bytes.',
    )
    dimension = models.PositiveIntegerField(
        default=0,
        help_text='Embedding length, so a corrupt row is detectable.',
    )
    model_name = models.CharField(max_length=100, default='all-MiniLM-L6-v2')
    source_hash = models.CharField(max_length=64, blank=True, default='')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'semantic_vectors'
        indexes = [models.Index(fields=['model_name'], name='vector_model_idx')]

    def __str__(self):
        return f'{self.dimension}-dim vector for: {self.research.title[:50]}'

    def as_array(self) -> np.ndarray | None:
        """
        Decode the embedding, or return ``None`` if the row is unusable.

        A corrupt or dimension-mismatched row makes *this* document fall back to
        live encoding; it must not fail the whole comparison. The old code's
        equivalent path aborted the loop and silently truncated the archive.
        """
        from engine.sbert_engine import SBERTEngine  # noqa: PLC0415

        if not self.vector_blob:
            return None
        try:
            array = SBERTEngine.deserialize_vector(self.vector_blob)
        except (ValueError, TypeError):
            return None
        if self.dimension and array.shape[0] != self.dimension:
            return None
        return array


class SimilarityLog(models.Model):
    """
    A record of one comparison.

    ``results_json`` holds scores and titles only. The previous version stored
    the *entire* response -- WordPiece token lists, embedding samples and full
    per-term breakdowns for five documents -- producing rows of hundreds of
    kilobytes each. The breakdown is reproducible from the query, so archiving it
    bought nothing.

    ``mode`` and ``tfidf_variant`` are recorded because they are now
    configurable: without them a stored score is uninterpretable, since the same
    query yields different numbers under different settings.
    """

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='similarity_logs',
    )
    query_title = models.TextField()
    query_background = models.TextField(blank=True, default='')
    query_problem_statement = models.TextField(blank=True, default='')

    mode = models.CharField(
        max_length=16,
        default='hybrid',
        help_text='Scoring mode in force for this comparison.',
    )
    tfidf_variant = models.CharField(
        max_length=24,
        default='raw',
        help_text='TF-IDF variant in force for this comparison.',
    )
    degraded = models.BooleanField(
        default=False,
        help_text='True if a component was unavailable and the mode fell back.',
    )
    #: The weights that scored the comparison. Null on rows logged before they
    #: were recorded; those ran the configured default.
    tfidf_weight = models.FloatField(
        null=True, blank=True,
        help_text='Weight α on the TF-IDF cosine for this comparison.',
    )
    sbert_weight = models.FloatField(
        null=True, blank=True,
        help_text='Weight β on the SBERT cosine for this comparison.',
    )

    #: Field the submitted proposal was classified into.
    #:
    #: Recorded because it turns the log into demand-side evidence: the archive
    #: shows what has already been studied, while these show what students are
    #: currently proposing. Comparing the two is what makes a field look
    #: saturated or open.
    research_domain = models.CharField(
        max_length=32, blank=True, default='', db_index=True,
        help_text='Domain the submitted proposal was classified into.',
    )
    research_technique = models.CharField(
        max_length=32, blank=True, default='',
        help_text='Technique the submitted proposal was classified into.',
    )
    domain_confidence = models.FloatField(default=0.0)

    results_json = models.JSONField(
        default=list,
        help_text='Ranked summaries: id, title and scores. No breakdowns.',
    )
    documents_compared = models.PositiveIntegerField(default=0)
    top_score = models.FloatField(
        default=0.0,
        help_text='Highest score returned, denormalised for history listings.',
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'similarity_logs'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['user', '-created_at'], name='log_user_created_idx'),
        ]

    def __str__(self):
        return f'{self.user.email}: {self.query_title[:50]} ({self.mode})'

    @staticmethod
    def summarize(results: list[dict]) -> list[dict]:
        """Reduce full engine results to the subset worth archiving."""
        summary = []
        for item in results:
            scores = item.get('scores', {})
            summary.append({
                'rank': item.get('rank'),
                'research_id': item.get('research_id'),
                'title': item.get('title'),
                'total_score': scores.get('total_score'),
                'total_percentage': scores.get('total_percentage'),
                'tfidf_score': scores.get('tfidf_score'),
                'sbert_score': scores.get('sbert_score'),
                'band': (scores.get('interpretation') or {}).get('band'),
            })
        return summary

"""
Archive indexing service.

One place that knows how to build and refresh the stored index for an archived
study. Previously this logic lived as a ``@staticmethod`` on
``ResearchCreateView`` and was reached from the seed command as
``ResearchCreateView._index_research(...)`` -- a management command calling a
private method on an HTTP view.

Indexing has two independent halves, and that independence is the point:

- **Lexical** -- preprocess the text and store the token list. Needs spaCy at
  best, and degrades to the regex fallback. Never needs SBERT.
- **Semantic** -- encode the text and store the embedding. Needs
  ``sentence-transformers``. Never needs spaCy.

Either half can fail without affecting the other or raising. The functions report
what happened so a caller can decide whether that matters: a lexical-only
deployment indexes lexically, reports semantic as skipped, and works.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from engine.errors import ComponentUnavailableError
from engine.preprocessor import preprocessor

from django.utils import timezone

from .models import LexicalIndex, ResearchArchive, SemanticVector

logger = logging.getLogger(__name__)


@dataclass
class IndexOutcome:
    """What indexing one record accomplished."""

    research_id: int
    lexical: str            # 'created' | 'updated' | 'unchanged' | 'failed'
    semantic: str           # 'created' | 'updated' | 'unchanged' | 'skipped' | 'failed'
    classification: str = 'skipped'   # 'assigned' | 'unclassified' | 'skipped' | 'failed'
    domain: str = ''
    technique: str = ''
    token_count: int = 0
    dimension: int = 0
    notes: list[str] = None

    def __post_init__(self):
        if self.notes is None:
            self.notes = []

    @property
    def lexical_ok(self) -> bool:
        return self.lexical in ('created', 'updated', 'unchanged')

    @property
    def semantic_ok(self) -> bool:
        return self.semantic in ('created', 'updated', 'unchanged')


def index_research(
    research: ResearchArchive,
    *,
    force: bool = False,
    include_semantic: bool = True,
) -> IndexOutcome:
    """
    Build or refresh the stored index for one archived study.

    Args:
        research: The record to index.
        force: Rebuild even when the source text is unchanged.
        include_semantic: Attempt SBERT encoding. Set ``False`` to index
            lexically only, which needs no ML dependencies at all.

    Returns:
        An :class:`IndexOutcome`. Never raises for an unavailable component.
    """
    text = research.combined_text
    source_hash = LexicalIndex.hash_source(text)
    notes: list[str] = []

    lexical_status, token_count = _index_lexical(research, text, source_hash, force, notes)

    if include_semantic:
        semantic_status, dimension = _index_semantic(
            research, text, source_hash, force, notes
        )
    else:
        semantic_status, dimension = 'skipped', 0
        notes.append('Semantic indexing was not requested.')

    return IndexOutcome(
        research_id=research.id,
        lexical=lexical_status,
        semantic=semantic_status,
        token_count=token_count,
        dimension=dimension,
        notes=notes,
    )


def classify_research(research: ResearchArchive, *, corpus=None) -> tuple[str, str, str]:
    """
    Classify one study and store the result.

    Classification is corpus-relative -- IDF only means something against the
    rest of the archive -- so the whole corpus is loaded unless the caller
    already has it. For bulk work use ``manage.py classify_fields``, which fits
    once for every record instead of once per record.

    Returns:
        ``(status, domain_key, technique_key)``. Never raises: a classification
        failure leaves the study usable for comparison, which is the feature
        that matters.
    """
    from engine.classifier import field_classifier  # noqa: PLC0415
    from engine.taxonomy import UNCLASSIFIED  # noqa: PLC0415
    from engine.similarity import Document  # noqa: PLC0415

    try:
        index = getattr(research, 'lexical_index', None)
        target = Document(
            id=research.id,
            title=research.title,
            abstract=research.abstract,
            tokens=(index.tokens if index and index.tokens else None),
        )
        documents = corpus if corpus is not None else load_documents()
        result = field_classifier.classify_one(target, documents)
    except Exception as exc:
        logger.warning('Field classification failed for %s: %s', research.id, exc)
        return 'failed', '', ''

    ResearchArchive.objects.filter(pk=research.pk).update(
        research_domain=result.domain.field_key,
        domain_confidence=result.domain.confidence,
        research_technique=result.technique.field_key,
        technique_confidence=result.technique.confidence,
        field_scores=result.as_dict(),
        classified_at=timezone.now(),
    )
    status = (
        'assigned' if result.domain.field_key != UNCLASSIFIED else 'unclassified'
    )
    return status, result.domain.field_key, result.technique.field_key


def _index_lexical(research, text, source_hash, force, notes) -> tuple[str, int]:
    """Store the preprocessed token list."""
    existing = getattr(research, 'lexical_index', None)

    if (
        existing is not None
        and not force
        and existing.source_hash == source_hash
        and existing.tokens
    ):
        return 'unchanged', existing.token_count

    try:
        result = preprocessor.preprocess(text, return_steps=False)
    except Exception as exc:
        notes.append(f'Lexical indexing failed: {type(exc).__name__}: {exc}')
        return 'failed', 0

    if not result.tokens:
        notes.append(
            'Preprocessing produced no tokens; the text may be empty or consist '
            'entirely of stop words.'
        )

    _, created = LexicalIndex.objects.update_or_create(
        research=research,
        defaults={
            'tokens': result.tokens,
            'token_count': result.token_count,
            'backend': result.backend,
            'source_hash': source_hash,
        },
    )
    return ('created' if created else 'updated'), result.token_count


def _index_semantic(research, text, source_hash, force, notes) -> tuple[str, int]:
    """Store the SBERT embedding, or report why it was skipped."""
    from engine.sbert_engine import get_sbert_engine  # noqa: PLC0415

    # Acquiring the engine is inside the guard, not before it. Resolving the
    # configured model can itself fail -- a bad SBERT_MODEL name, or a settings
    # lookup problem -- and indexing must degrade rather than propagate that.
    try:
        engine = get_sbert_engine()
    except ComponentUnavailableError as exc:
        notes.append(f'Semantic indexing skipped: {exc.message}')
        return 'skipped', 0
    except Exception as exc:
        notes.append(
            f'Semantic indexing unavailable: {type(exc).__name__}: {exc}'
        )
        return 'skipped', 0

    existing = getattr(research, 'semantic_vector', None)

    from engine import config as engine_config  # noqa: PLC0415

    long_text = engine_config.resolve().sbert_long_text
    tag = engine.storage_tag(long_text)

    if (
        existing is not None
        and not force
        and existing.source_hash == source_hash
        and existing.model_name == tag
        and existing.vector_blob
    ):
        return 'unchanged', existing.dimension

    try:
        vector = engine.encode_text(text, long_text=long_text)
    except ComponentUnavailableError as exc:
        # Expected on a lexical-only deployment. Not an error.
        notes.append(f'Semantic indexing skipped: {exc.message}')
        return 'skipped', 0
    except Exception as exc:
        notes.append(f'Semantic indexing failed: {type(exc).__name__}: {exc}')
        return 'failed', 0

    _, created = SemanticVector.objects.update_or_create(
        research=research,
        defaults={
            'vector_blob': engine.serialize_vector(vector),
            'dimension': int(vector.shape[0]),
            'model_name': tag,
            'source_hash': source_hash,
        },
    )
    return ('created' if created else 'updated'), int(vector.shape[0])


def load_documents(queryset=None) -> list:
    """
    Load the archive as engine :class:`~engine.similarity.Document` objects.

    Two bugs from the previous implementation are fixed here.

    **The archive is no longer truncated.** The old loop appended each paper to
    the document list and then ``break``-ed out entirely on the first paper
    missing an SBERT vector -- so the comparison silently ran against only the
    papers preceding it. Since the 100 records loaded from the raw SQL seed have
    no vectors at all, that path was the normal one. Here a missing vector simply
    means ``vector=None`` for that document, and the engine encodes it live.

    **The N+1 query is gone.** ``select_related`` fetches both the lexical index
    and the semantic vector in the same query as the archive rows.
    """
    from engine.similarity import Document  # noqa: PLC0415

    if queryset is None:
        queryset = ResearchArchive.objects.all()

    queryset = queryset.select_related('lexical_index', 'semantic_vector')

    documents = []
    for paper in queryset:
        index = getattr(paper, 'lexical_index', None)
        vector_row = getattr(paper, 'semantic_vector', None)

        documents.append(Document(
            id=paper.id,
            title=paper.title,
            abstract=paper.abstract,
            tokens=(index.tokens if index and index.tokens else None),
            vector=(vector_row.as_array() if vector_row else None),
            vector_long_text=(
                'chunk' if vector_row and vector_row.model_name.endswith('+chunk')
                else 'truncate'
            ),
        ))
    return documents


def index_health() -> dict:
    """
    Coverage summary for the archive.

    Surfaced by the engine-configuration endpoint so an administrator can see
    that, say, 100 of 115 records lack embeddings and need a reindex -- rather
    than inferring it from slow comparisons.
    """
    total = ResearchArchive.objects.count()
    # Studies in the recycle bin keep their index for a quick restore, so they
    # are left out here or coverage would read higher than the archive.
    lexical = (LexicalIndex.objects.exclude(tokens=[])
               .filter(research__deleted_at__isnull=True).count())
    semantic = (SemanticVector.objects.exclude(vector_blob=b'')
                .filter(research__deleted_at__isnull=True).count())
    return {
        'total_records': total,
        'lexically_indexed': lexical,
        'semantically_indexed': semantic,
        'missing_lexical': max(total - lexical, 0),
        'missing_semantic': max(total - semantic, 0),
        'fully_indexed': total > 0 and lexical == total and semantic == total,
        # Administrator-facing maintenance note; the command stays because
        # the person who sees this is the one who would run it.
        'hint': (
            'Run "python manage.py reindex" to index the remaining records.'
            if total and (lexical < total or semantic < total)
            else None
        ),
    }

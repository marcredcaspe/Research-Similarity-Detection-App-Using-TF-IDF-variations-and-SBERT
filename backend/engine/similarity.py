"""
Similarity orchestrator.

Runs the full pipeline -- sanitise, preprocess, score, rank, explain -- in one of
three modes:

=============  ======================================================
``hybrid``     ``S = alpha x TF-IDF_cosine + beta x SBERT_cosine``
               (default; alpha=0.4, beta=0.6)
``tfidf``      ``S = TF-IDF_cosine``     lexical only
``sbert``      ``S = SBERT_cosine``      semantic only
=============  ======================================================

Mode, TF-IDF variant and weights come from ``SIMILARITY_ENGINE`` in
``settings.py``. The keyword arguments on :meth:`SimilarityEngine.compare` exist
for tests and management commands; over HTTP only an administrator reaches them,
through a preset or the sensitivity analysis.

Isolation guarantees
--------------------
The two scoring components never depend on each other:

- ``mode='tfidf'`` never imports ``sentence_transformers``. A machine with no
  PyTorch install runs lexical scoring at full capability.
- ``mode='sbert'`` never builds a TF-IDF index, and works even if preprocessing
  has degraded to the regex fallback, because SBERT scores the cleaned text
  rather than the token stream.
- ``mode='hybrid'`` needs both. If SBERT is unavailable and ``ALLOW_DEGRADED`` is
  on, it falls back to lexical-only scoring and says so in ``warnings`` rather
  than failing the request.

Efficiency
----------
The previous implementation computed a complete step-by-step breakdown for every
document in the archive and then returned the top five, discarding the rest.
Here scoring runs vectorised over the whole corpus, ranking happens on plain
float arrays, and breakdowns are built only for the documents that survive into
the response.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as engine_config
from .errors import ComponentUnavailableError, EmptyCorpusError, EmptyQueryError
from .preprocessor import preprocessor
from .sanitizer import sanitizer
from .sbert_engine import get_sbert_engine
from .tfidf import get_variant

#: Interpretation bands for a final score.
#:
#: These exist because a bare percentage invites the single worst misreading of
#: this system: that "62%" means "62% plagiarised". It does not. The score is a
#: weighted cosine between vector representations -- a measure of topical similarity,
#: not of copied text. The bands give the number an explicit, bounded meaning and
#: state the action it implies.
SCORE_BANDS: tuple[tuple[float, str, str, str], ...] = (
    (0.80, 'very-high', 'Very high similarity', (
        'This proposal is topically very close to an existing study. Expect to '
        'justify what is new, or to change direction.'
    )),
    (0.65, 'high', 'High similarity', (
        'Substantial similarity to existing work. Narrow the scope or shift the '
        'contribution before proceeding.'
    )),
    (0.45, 'moderate', 'Moderate similarity', (
        'Shares a domain and some methods with existing work. Normal for a '
        'field with active research; review the closest matches.'
    )),
    (0.25, 'low', 'Low similarity', (
        'Only general subject vocabulary is shared. No specific conflict '
        'indicated.'
    )),
    (0.00, 'minimal', 'Minimal similarity', (
        'No meaningful similarity to the archived studies.'
    )),
)


def hybrid_score(tfidf, sbert, alpha: float, beta: float):
    """
    The final score: ``S_total = alpha x TF-IDF_cosine + beta x SBERT_cosine``.

    Works on scalars and on whole score arrays alike. ``alpha`` and ``beta`` are
    validated on every call -- non-negative and summing to one -- so a weight
    split supplied at run time (the sensitivity analysis) obeys exactly the rule
    the configured default does, and a bad pair fails here rather than producing
    scores outside [0, 1].

    The single-component modes are the special cases (1, 0) and (0, 1), which is
    how one expression covers all seven configurations.
    """
    alpha, beta = engine_config.validate_weights(alpha, beta)
    return (alpha * tfidf) + (beta * sbert)


def interpret_score(score: float) -> dict:
    """Map a score onto its interpretation band."""
    for threshold, key, label, guidance in SCORE_BANDS:
        if score >= threshold:
            return {
                'band': key,
                'label': label,
                'guidance': guidance,
                'threshold': threshold,
            }
    # Unreachable: the final band has threshold 0.0 and scores are clipped to
    # [0, 1]. Kept so a future edit to SCORE_BANDS cannot return None.
    return {
        'band': 'minimal', 'label': 'Minimal similarity',
        'guidance': '', 'threshold': 0.0,
    }


@dataclass
class Document:
    """One archived study, as the engine needs it."""

    id: int
    title: str
    abstract: str
    #: Preprocessed tokens, read from the stored index. When absent the engine
    #: preprocesses on the fly -- correct but far slower, so callers should
    #: supply them.
    tokens: list[str] | None = None
    #: Stored SBERT embedding, if one exists.
    vector: np.ndarray | None = None
    #: How the stored embedding was produced (``truncate`` or ``chunk``). A
    #: stored vector is used only when it matches the configured
    #: SBERT_LONG_TEXT; otherwise the study is encoded live the configured way.
    vector_long_text: str = 'truncate'

    @property
    def combined_text(self) -> str:
        return f'{self.title}. {self.abstract}'


class SimilarityEngine:
    """
    Stateless orchestrator.

    Holds no configuration of its own: every call re-reads settings through
    :func:`engine.config.resolve`. The previous implementation captured its
    weights in ``__init__`` on a module-level singleton, so ``override_settings``
    and any runtime change were silently ignored.
    """

    def compare(
        self,
        *,
        query_title: str,
        query_background: str = '',
        query_problem: str = '',
        documents: list[Document],
        mode: str | None = None,
        variant: str | None = None,
        top_k: int | None = None,
        weights: tuple[float, float] | None = None,
        track_ids: list[int] | None = None,
        explain_terms: int | None = 10,
    ) -> dict:
        """
        Compare a proposal against archived studies.

        Args:
            query_title: The proposed research title.
            query_background: Background and context.
            query_problem: Problem statement.
            documents: The archive to score against.
            mode: Override the configured mode. For tests and management
                commands; the API passes it only for an administrator's preset.
            variant: Override the configured TF-IDF variant. Likewise.
            top_k: Override how many results to return.
            weights: Override the hybrid ``(alpha, beta)``. Validated like the
                configured weights; ignored outside hybrid mode.
            track_ids: Archive ids to report wherever they rank, not only when
                they reach the top k. Used to read an anchor study's scores
                during data collection; an id not in ``documents`` is ignored.
            explain_terms: How many shared terms each TF-IDF breakdown lists,
                largest contribution first. ``None`` lists them all, so the
                listed contributions sum to the cosine exactly.

        Returns:
            A dict with ``results``, ``engine``, ``preprocessing``,
            ``sanitization``, ``warnings`` and ``tracked`` (one full result,
            with its rank among all documents, per tracked id found).

        Raises:
            EmptyCorpusError: No documents to compare against.
            EmptyQueryError: The query held no usable content.
            ComponentUnavailableError: A single-component mode was requested and
                that component cannot run.
        """
        cfg = engine_config.resolve(
            mode=mode, variant=variant, top_k=top_k, weights=weights
        )

        if not documents:
            raise EmptyCorpusError(
                'There are no archived studies to compare against yet.'
            )

        # ── Stages 1 and 2: sanitise, then preprocess the query ────────
        reports, query_text, query_prep = self._prepare_query(
            cfg, query_title, query_background, query_problem
        )

        # ── Stage 3: score ─────────────────────────────────────────────
        warnings: list[str] = []
        n = len(documents)
        tfidf_scores = np.zeros(n)
        sbert_scores = np.zeros(n)
        tfidf_index = None
        query_tfidf_vector = None
        query_tfidf_counts = None
        query_embedding = None
        doc_embeddings = None

        active = cfg

        if active.uses_sbert:
            try:
                sbert_scores, query_embedding, doc_embeddings = self._score_sbert(
                    query_text, documents, active
                )
            except ComponentUnavailableError as exc:
                # Lexical-only can still answer usefully; semantic-only cannot.
                if active.is_hybrid and active.allow_degraded:
                    active = active.degraded_to_tfidf(
                        f'Semantic scoring was skipped: {exc.message} '
                        'Scores below are lexical only.'
                    )
                    warnings.extend(active.warnings)
                else:
                    raise

        if active.uses_tfidf:
            (
                tfidf_scores,
                tfidf_index,
                query_tfidf_vector,
                query_tfidf_counts,
            ) = self._score_tfidf(query_prep.tokens, documents, active)

        totals = hybrid_score(tfidf_scores, sbert_scores, active.alpha, active.beta)

        if preprocessor.backend != preprocessor.BACKEND_SPACY and active.uses_tfidf:
            # Wording kept plain: this is shown to whoever ran the
            # comparison, and the remedy is a server-side install.
            warnings.append(
                'The language model is unavailable, so word matching is '
                'approximate.'
            )

        # ── Stage 4: rank, then explain only what is returned ──────────
        k = min(active.top_k, n)
        # argpartition finds the top k without sorting all n, then only those k
        # are sorted. At archive scale the difference is small; the point is that
        # no work beyond this is done for documents nobody will see.
        top_indices = np.argpartition(-totals, k - 1)[:k] if k < n else np.arange(n)
        top_indices = top_indices[np.argsort(-totals[top_indices], kind='stable')]

        def build(rank, idx):
            return self._build_result(
                rank=rank,
                doc=documents[idx],
                cfg=active,
                tfidf_score=float(tfidf_scores[idx]),
                sbert_score=float(sbert_scores[idx]),
                total=float(totals[idx]),
                tfidf_index=tfidf_index,
                doc_position=int(idx),
                query_tfidf_vector=query_tfidf_vector,
                query_tfidf_counts=query_tfidf_counts,
                query_token_count=query_prep.token_count,
                query_text=query_text,
                query_embedding=query_embedding,
                doc_embedding=(
                    doc_embeddings[idx] if doc_embeddings is not None else None
                ),
                explain_terms=explain_terms,
            )

        results = [build(rank, idx) for rank, idx in enumerate(top_indices, start=1)]

        # Tracked studies: scored like any result, ranked among all documents.
        # Ties count in the study's favour, matching research.sensitivity.
        position = {doc.id: i for i, doc in enumerate(documents)}
        tracked = [
            build(int(np.sum(totals > totals[position[doc_id]])) + 1, position[doc_id])
            for doc_id in dict.fromkeys(track_ids or ())
            if doc_id in position
        ]

        return {
            'engine': {
                **active.describe(),
                'requested_mode': cfg.mode,
                'degraded': active.mode != cfg.mode,
                'preprocessing_backend': preprocessor.backend,
            },
            'results': results,
            'tracked': tracked,
            'total_documents_compared': n,
            'preprocessing': {
                'steps': query_prep.steps,
                'token_count': query_prep.token_count,
                'processed_text': query_prep.processed_text,
                'backend': query_prep.backend,
            },
            'sanitization': {
                field: report.as_dict() for field, report in reports.items()
            },
            'sanitization_report': {      # retained for existing consumers
                field: report.as_dict() for field, report in reports.items()
            },
            'warnings': warnings,
        }

    def component_scores(
        self,
        *,
        query_title: str,
        query_background: str = '',
        query_problem: str = '',
        documents: list[Document],
        variant: str | None = None,
    ) -> dict:
        """
        Both component cosines of a proposal against every archived study.

        Unlike :meth:`compare`, nothing is ranked or cut to the top k, so the
        score of one particular study is available wherever it would rank. This
        is what the sensitivity analysis needs: ``S_total`` is linear in its
        weights, so the two cosines are computed once per test pair and the
        final score under any ``(alpha, beta)`` is then :func:`hybrid_score`
        applied to them, with no re-scoring.

        Returns:
            ``{'tfidf': ndarray, 'sbert': ndarray}``, one entry per document in
            the order given.

        Raises:
            EmptyCorpusError, EmptyQueryError: As for :meth:`compare`.
            ComponentUnavailableError: SBERT cannot run. There is no degraded
                fallback here: weighting against a missing component would
                make every split score identically.
        """
        cfg = engine_config.resolve(mode=engine_config.MODE_HYBRID, variant=variant)
        if not documents:
            raise EmptyCorpusError(
                'There are no archived studies to compare against yet.'
            )
        _, query_text, query_prep = self._prepare_query(
            cfg, query_title, query_background, query_problem
        )
        sbert_scores, _, _ = self._score_sbert(query_text, documents, cfg)
        tfidf_scores, _, _, _ = self._score_tfidf(query_prep.tokens, documents, cfg)
        return {'tfidf': tfidf_scores, 'sbert': sbert_scores}

    # ── Query preparation ──────────────────────────────────────────────

    def _prepare_query(self, cfg, query_title, query_background, query_problem):
        """
        Sanitise the three fields and preprocess the joined text.

        Returns ``(reports, query_text, query_prep)``.
        """
        reports = {
            'title': sanitizer.sanitize(query_title, cfg.max_input_chars),
            'background': sanitizer.sanitize(query_background, cfg.max_input_chars),
            'problem_statement': sanitizer.sanitize(query_problem, cfg.max_input_chars),
        }
        parts = [r.clean_text for r in reports.values() if r.clean_text]
        query_text = '. '.join(parts).strip()

        if not query_text:
            raise EmptyQueryError(
                'The submitted text was empty after sanitisation. Enter a '
                'research title to analyse.'
            )

        # Only the query gets a step-by-step record; archived documents are
        # preprocessed once at index time, not per request.
        query_prep = preprocessor.preprocess(query_text, return_steps=True)

        if cfg.uses_tfidf and not query_prep.tokens:
            raise EmptyQueryError(
                'No meaningful terms remained after preprocessing. The text may '
                'consist entirely of stop words.'
            )
        return reports, query_text, query_prep

    # ── Component scoring ──────────────────────────────────────────────

    def _score_tfidf(self, query_tokens, documents, cfg):
        """
        Score every document lexically with the configured variant.

        Documents arrive with their tokens already computed and stored. Any
        document missing them is preprocessed here as a fallback -- correct, but
        the reason the reindex command exists.
        """
        variant = get_variant(cfg.variant)

        corpus_tokens = []
        for doc in documents:
            if doc.tokens is None:
                doc.tokens = preprocessor.tokens_for(doc.combined_text)
            corpus_tokens.append(doc.tokens)

        index = variant.fit(corpus_tokens)
        query_vector, query_counts = index.transform(query_tokens)
        return index.cosine_scores(query_vector), index, query_vector, query_counts

    def _score_sbert(self, query_text, documents, cfg):
        """
        Score every document semantically.

        Documents with a stored embedding use it; only the rest are encoded. The
        old code took an all-or-nothing list and re-encoded the entire archive
        whenever a single vector was missing.
        """
        engine = get_sbert_engine()
        long_text = cfg.sbert_long_text
        query_embedding = engine.encode_text(query_text, long_text=long_text)
        dim = query_embedding.shape[0]

        matrix = np.zeros((len(documents), dim), dtype=np.float32)
        missing: list[int] = []
        for i, doc in enumerate(documents):
            if (
                doc.vector is not None
                and doc.vector.shape[0] == dim
                and doc.vector_long_text == long_text
            ):
                matrix[i] = doc.vector
            else:
                missing.append(i)

        if missing:
            texts = [documents[i].combined_text for i in missing]
            encoded = (
                engine.encode_texts(texts, long_text=long_text)
                if long_text == 'chunk' else engine.encode_texts(texts)
            )
            for slot, i in enumerate(missing):
                matrix[i] = encoded[slot]

        return engine.cosine_scores(query_embedding, matrix), query_embedding, matrix

    # ── Result assembly ────────────────────────────────────────────────

    def _build_result(
        self, *, rank, doc, cfg, tfidf_score, sbert_score, total,
        tfidf_index, doc_position, query_tfidf_vector, query_tfidf_counts,
        query_token_count, query_text, query_embedding, doc_embedding,
        explain_terms=10,
    ) -> dict:
        """Assemble one returned result, including its breakdowns."""
        scores = {
            'total_score': round(total, 6),
            'total_percentage': round(total * 100, 2),
            'weighted_formula': cfg.formula(),
            'interpretation': interpret_score(total),
        }

        if cfg.uses_tfidf:
            scores['tfidf_score'] = round(tfidf_score, 6)
            scores['tfidf_percentage'] = round(tfidf_score * 100, 2)
            scores['tfidf_weight_alpha'] = cfg.alpha
        if cfg.uses_sbert:
            scores['sbert_score'] = round(sbert_score, 6)
            scores['sbert_percentage'] = round(sbert_score * 100, 2)
            scores['sbert_weight_beta'] = cfg.beta
        if cfg.is_hybrid:
            scores['computation'] = (
                f'{cfg.alpha} x {round(tfidf_score, 4)} + '
                f'{cfg.beta} x {round(sbert_score, 4)} = {round(total, 4)}'
            )

        result = {
            'rank': rank,
            'research_id': doc.id,
            'title': doc.title,
            'abstract': doc.abstract,
            'scores': scores,
        }

        if cfg.uses_tfidf and tfidf_index is not None:
            result['tfidf_breakdown'] = tfidf_index.explain(
                doc_index=doc_position,
                query_vector=query_tfidf_vector,
                query_counts=query_tfidf_counts,
                query_token_count=query_token_count,
                top_terms=explain_terms,
            )
        if cfg.uses_sbert and doc_embedding is not None:
            result['sbert_breakdown'] = get_sbert_engine().explain(
                query_text=query_text,
                doc_text=doc.combined_text,
                query_vector=query_embedding,
                doc_vector=doc_embedding,
                cosine_score=sbert_score,
            )
        return result


#: Shared stateless instance.
similarity_engine = SimilarityEngine()

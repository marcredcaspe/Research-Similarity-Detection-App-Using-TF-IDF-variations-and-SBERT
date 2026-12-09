"""
Shared TF-IDF machinery.

This module owns everything the three variants have in common: building a
vocabulary, counting terms, computing smoothed inverse document frequency,
L2-normalising the weight vectors, and taking cosine similarities. A concrete
variant supplies only its term-frequency definition.

Three deliberate design decisions
---------------------------------

**scikit-learn does the vectorisation; the variant supplies only TF.** The
pipeline is split at the one point where the variants differ:

1. ``CountVectorizer`` builds the vocabulary and a sparse count matrix.
2. The active variant's :meth:`TFIDFVariant.term_frequency` rewrites the stored
   counts in place, one document at a time.
3. ``TfidfTransformer`` (``smooth_idf=True, norm='l2'``, its defaults) applies
   the smoothed IDF and the L2 normalisation.

``TfidfVectorizer`` alone cannot be used: it offers exactly two term-frequency
schemes (raw counts, and ``sublinear_tf`` for the logarithmic form) and has no
augmented form, so three variants cannot be expressed through it. Splitting it
into its two halves keeps scikit-learn's sparse, compiled counting, IDF and
normalisation while leaving TF to the variant. It also keeps exactly one
definition of TF per variant: the breakdown reads the same arrays the score came
from, so ``TF x IDF`` always equals the reported weight. (The old engine
displayed ``TF = count / total_terms`` while its vectorizer scored with raw
counts, so the numbers a thesis panel would check by hand did not multiply out.)

**Every matrix is sparse.** An abstract uses a few dozen of the archive's tens of
thousands of terms, so a dense document-by-term matrix is almost entirely zeros.
The index is rebuilt on every comparison, and at 3,000 abstracts the dense
version peaked near 900 MB; the sparse one stores only the non-zero weights and
scores the query with one sparse matrix-vector product.

**The fitted index is immutable and reusable.** ``LexicalIndex`` is built once
from a corpus and then queried. The previous engine held a single mutable
``TfidfVectorizer`` on a module-level singleton and refit it -- sometimes on a
single document -- which corrupted the vocabulary of any comparison running
concurrently. Nothing here mutates after construction.

Notation follows the standard IR presentation, with ``f(t,d)`` the raw count of
term ``t`` in document ``d``:

- raw          ``TF = f(t,d)``
- logarithmic  ``TF = 1 + log(f(t,d))``   for ``f > 0``, else 0
- augmented    ``TF = 0.5 + 0.5 * f(t,d) / max_t' f(t',d)``

IDF is the smoothed form, identical to scikit-learn's default and to the
formula documented in the project README::

    IDF(t) = ln((N + 1) / (df(t) + 1)) + 1
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

#: Terms scoring below this weight are omitted from stored sparse rows.
EPSILON = 1e-12


def _tokens_as_given(tokens: list[str]) -> list[str]:
    """CountVectorizer analyzer: the preprocessor has already tokenised."""
    return tokens


@dataclass(frozen=True)
class TermContribution:
    """One term's contribution to a single query/document cosine similarity."""

    term: str
    query_count: int
    doc_count: int
    query_tf: float
    doc_tf: float
    idf: float
    query_weight: float          # normalised, as used in the cosine
    doc_weight: float            # normalised, as used in the cosine
    product: float               # query_weight * doc_weight

    def as_dict(self, places: int = 6) -> dict:
        return {
            'term': self.term,
            'query_raw_count': self.query_count,
            'doc_raw_count': self.doc_count,
            'query_tf': round(self.query_tf, places),
            'doc_tf': round(self.doc_tf, places),
            'idf': round(self.idf, places),
            'query_weight_normalized': round(self.query_weight, places),
            'doc_weight_normalized': round(self.doc_weight, places),
            'contribution': round(self.product, places),
        }


class TFIDFVariant(ABC):
    """
    Base class for a TF-IDF weighting scheme.

    A subclass declares its identity (``name``, ``label``, ``tf_formula``,
    ``rationale``) and implements :meth:`term_frequency`. Everything else --
    fitting, transforming, scoring, explaining -- is inherited, which keeps the
    three variants genuinely comparable: they differ in exactly one function.
    """

    #: Registry key, matching the values accepted by ``SIMILARITY_ENGINE``.
    name: str = ''
    #: Human-readable name for the interface.
    label: str = ''
    #: The term-frequency formula, rendered for display next to the numbers.
    tf_formula: str = ''
    #: Why a researcher would choose this variant. Shown in the UI.
    rationale: str = ''

    #: The IDF formula, shared by every variant.
    idf_formula: str = 'IDF(t) = ln((N + 1) / (df(t) + 1)) + 1'

    # ── The one method that distinguishes the variants ─────────────────

    @abstractmethod
    def term_frequency(
        self, counts: np.ndarray, doc_length: int, max_count: int
    ) -> np.ndarray:
        """
        Map raw term counts to term-frequency weights.

        Args:
            counts: Raw counts ``f(t,d)`` for the terms present in one document.
                Always strictly positive -- absent terms are not passed in.
            doc_length: Total token count of the document, ``sum(counts)``.
            max_count: The largest raw count in the document, ``max(counts)``.

        Returns:
            An array of TF weights, the same shape as ``counts``.
        """

    # ── Identity ───────────────────────────────────────────────────────

    def describe(self) -> dict:
        """Metadata for the API, so the UI can name the active variant."""
        return {
            'name': self.name,
            'label': self.label,
            'tf_formula': self.tf_formula,
            'idf_formula': self.idf_formula,
            'rationale': self.rationale,
        }

    # ── Fitting ────────────────────────────────────────────────────────

    def fit(self, corpus_tokens: list[list[str]]) -> 'LexicalIndex':
        """
        Build an immutable index over a token corpus.

        Args:
            corpus_tokens: One list of preprocessed tokens per archived document.

        Returns:
            A :class:`LexicalIndex` holding the vocabulary, IDF vector, and the
            sparse L2-normalised weight matrix for the corpus.
        """
        n_docs = len(corpus_tokens)
        vectorizer = CountVectorizer(analyzer=_tokens_as_given, dtype=np.float64)
        try:
            counts = vectorizer.fit_transform(corpus_tokens).tocsr()
        except ValueError:
            # An empty corpus, or one whose documents are all empty: scikit-learn
            # refuses an empty vocabulary. Nothing can match, so return an index
            # that scores every document zero rather than failing the request.
            return LexicalIndex(
                variant=self,
                terms=(),
                idf=np.zeros(0, dtype=np.float64),
                doc_frequency=np.zeros(0, dtype=np.float64),
                n_docs=n_docs,
                counts=sparse.csr_matrix((n_docs, 0), dtype=np.float64),
                matrix=sparse.csr_matrix((n_docs, 0), dtype=np.float64),
                transformer=None,
            )

        terms = tuple(vectorizer.get_feature_names_out().tolist())
        doc_frequency = np.bincount(
            counts.indices, minlength=len(terms)
        ).astype(np.float64)

        # Step 2: the variant's TF, applied to each document's non-zero counts.
        # Only present terms are stored, so absent terms stay at zero under every
        # variant, and the augmented maximum is the document's own maximum.
        tf = counts.copy()
        for row in range(n_docs):
            start, end = tf.indptr[row], tf.indptr[row + 1]
            if start == end:
                continue
            raw = counts.data[start:end]
            tf.data[start:end] = self.term_frequency(
                raw, doc_length=int(raw.sum()), max_count=int(raw.max())
            )

        # Step 3: smoothed IDF, ln((N + 1) / (df + 1)) + 1, then L2 per row.
        # TF > 0 for every present term under all three variants, so the
        # document frequencies the transformer counts from ``tf`` are the true
        # ones.
        transformer = TfidfTransformer(norm='l2', use_idf=True, smooth_idf=True)
        matrix = transformer.fit_transform(tf).tocsr()

        return LexicalIndex(
            variant=self,
            terms=terms,
            idf=transformer.idf_,
            doc_frequency=doc_frequency,
            n_docs=n_docs,
            counts=counts,
            matrix=matrix,
            transformer=transformer,
        )


class LexicalIndex:
    """
    A fitted TF-IDF index over a fixed corpus.

    Immutable once constructed. Reusable across requests, which is what makes
    pre-indexing meaningful -- the previous engine refit its vectorizer over the
    whole corpus on every single comparison.
    """

    __slots__ = (
        'variant', 'terms', 'vocabulary', 'idf', 'doc_frequency',
        'n_docs', 'counts', 'matrix', 'transformer',
    )

    def __init__(
        self,
        *,
        variant: TFIDFVariant,
        terms: tuple[str, ...],
        idf: np.ndarray,
        doc_frequency: np.ndarray,
        n_docs: int,
        counts: sparse.csr_matrix,
        matrix: sparse.csr_matrix,
        transformer: TfidfTransformer | None,
    ):
        self.variant = variant
        #: Column ``i`` of every matrix is the term ``terms[i]``.
        self.terms = terms
        #: Term -> column, in column order, so ``list(vocabulary)`` == ``terms``.
        self.vocabulary = {term: i for i, term in enumerate(terms)}
        self.idf = idf
        self.doc_frequency = doc_frequency
        self.n_docs = n_docs
        #: Sparse raw counts ``f(t,d)``, kept for the step-by-step breakdown.
        self.counts = counts
        #: Sparse L2-normalised TF-IDF weights, one row per document.
        self.matrix = matrix
        self.transformer = transformer

    # ── Querying ───────────────────────────────────────────────────────

    def transform(self, tokens: list[str]) -> tuple[np.ndarray, Counter]:
        """
        Project a token list into the fitted vector space.

        Out-of-vocabulary terms are dropped: the IDF of a term the corpus has
        never seen is undefined, and inventing one would let a single unseen
        word dominate the cosine.

        Returns:
            ``(normalised_vector, raw_counts)``. The counts are returned so the
            step-by-step breakdown can display them without recounting.
        """
        counts = Counter(tokens)
        n_terms = len(self.terms)

        known = sorted(
            (self.vocabulary[t], c) for t, c in counts.items() if t in self.vocabulary
        )
        if not known or self.transformer is None:
            return np.zeros(n_terms, dtype=np.float64), counts

        indices = np.fromiter((i for i, _ in known), dtype=np.int64, count=len(known))
        raw = np.fromiter((c for _, c in known), dtype=np.float64, count=len(known))

        # TF is computed over the *full* token list length and maximum, not just
        # the in-vocabulary subset, so a query's TF values do not shift
        # depending on how much of it the corpus happens to know.
        all_raw = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
        tf = self.variant.term_frequency(
            raw,
            doc_length=int(all_raw.sum()),
            max_count=int(all_raw.max()),
        )
        row = sparse.csr_matrix(
            (tf, indices, np.array([0, len(indices)])), shape=(1, n_terms)
        )
        # The transformer fitted on the archive weights the query, so query and
        # documents share one IDF and one normalisation.
        vector = self.transformer.transform(row).toarray().ravel()
        return vector, counts

    def cosine_scores(self, query_vector: np.ndarray) -> np.ndarray:
        """
        Cosine similarity of a query against every indexed document.

        Both the query vector and the matrix rows are already L2-normalised, so
        the cosine reduces to a single sparse matrix-vector product. Scores are
        clipped into [0, 1]: TF-IDF weights are non-negative so the true cosine
        cannot be negative, and clipping removes floating-point overshoot above 1.
        """
        if self.n_docs == 0:
            return np.zeros(0, dtype=np.float64)
        return np.clip(np.asarray(self.matrix @ query_vector).ravel(), 0.0, 1.0)

    def document_vector(self, doc_index: int) -> np.ndarray:
        """One document's normalised weight vector, as a dense array."""
        return self.matrix[doc_index].toarray().ravel()

    def document_counts(self, doc_index: int) -> dict[str, int]:
        """One document's raw term counts, keyed by term."""
        start, end = self.counts.indptr[doc_index], self.counts.indptr[doc_index + 1]
        return {
            self.terms[i]: int(c)
            for i, c in zip(self.counts.indices[start:end], self.counts.data[start:end])
        }

    # ── Explaining ─────────────────────────────────────────────────────

    def explain(
        self,
        doc_index: int,
        query_vector: np.ndarray,
        query_counts: Counter,
        query_token_count: int,
        top_terms: int | None = 10,
    ) -> dict:
        """
        Build a step-by-step breakdown of one query/document score.

        Every number here is read from the same arrays that produced the score,
        so the arithmetic on screen reconciles: ``TF x IDF``, normalised by the
        stated vector magnitude, summed over terms, equals the reported cosine.

        Called only for the documents actually returned to the user. The previous
        engine computed this for all N documents and discarded all but the top 5.
        """
        doc_vector = self.document_vector(doc_index)
        doc_counts = self.document_counts(doc_index)
        doc_token_count = int(sum(doc_counts.values()))

        # Terms that carry the score: present in both, and in the vocabulary.
        shared = [
            term for term in query_counts
            if term in doc_counts and term in self.vocabulary
        ]

        contributions: list[TermContribution] = []
        for term in shared:
            index = self.vocabulary[term]
            product = float(query_vector[index] * doc_vector[index])
            if product <= EPSILON:
                continue
            contributions.append(
                TermContribution(
                    term=term,
                    query_count=query_counts[term],
                    doc_count=doc_counts[term],
                    query_tf=self._tf_of(query_counts, term),
                    doc_tf=self._tf_of(doc_counts, term),
                    idf=float(self.idf[index]),
                    query_weight=float(query_vector[index]),
                    doc_weight=float(doc_vector[index]),
                    product=product,
                )
            )

        contributions.sort(key=lambda c: c.product, reverse=True)
        # None lists every shared term, so the listed products sum to the cosine.
        shown = contributions if top_terms is None else contributions[:top_terms]

        cosine = float(np.clip(np.dot(query_vector, doc_vector), 0.0, 1.0))
        explained = float(sum(c.product for c in shown))

        return {
            'variant': self.variant.describe(),
            'term_frequency': {
                'description': (
                    'Term frequency under the '
                    f'{self.variant.label} scheme.'
                ),
                'formula': self.variant.tf_formula,
                'query_token_count': query_token_count,
                'doc_token_count': doc_token_count,
                'shared_term_count': len(contributions),
            },
            'inverse_document_frequency': {
                'description': (
                    'IDF damps terms that appear across many archived studies, '
                    'so shared common vocabulary contributes less than shared '
                    'distinctive vocabulary.'
                ),
                'formula': self.variant.idf_formula,
                'total_documents': self.n_docs,
                'terms': [
                    {
                        'term': c.term,
                        'document_frequency': int(
                            self.doc_frequency[self.vocabulary[c.term]]
                        ),
                        'idf_value': round(c.idf, 6),
                    }
                    for c in shown
                ],
            },
            'tfidf_weights': {
                'description': (
                    'Weight = TF x IDF, then the vector is L2-normalised so '
                    'document length does not bias the cosine. The values below '
                    'are post-normalisation, exactly as used in the score.'
                ),
                'formula': 'w(t,d) = TF(t,d) x IDF(t), then w / ||w||',
                'terms': [c.as_dict() for c in shown],
            },
            'cosine_similarity': {
                'description': (
                    'Both vectors are unit length, so the cosine is the sum of '
                    'the per-term products above.'
                ),
                'formula': 'cos(theta) = (Q . D) / (||Q|| x ||D||)',
                'query_magnitude': round(float(np.linalg.norm(query_vector)), 6),
                'doc_magnitude': round(float(np.linalg.norm(doc_vector)), 6),
                'dot_product': round(cosine, 6),
                'cosine_score': round(cosine, 6),
                'shown_term_count': len(shown),
                'top_terms_explain': round(explained, 6),
                'remaining_terms_explain': round(cosine - explained, 6),
            },
        }

    def _tf_of(self, counts: Counter, term: str) -> float:
        """Recompute one term's TF for display, via the variant's own formula."""
        raw = np.array([float(counts[term])])
        all_raw = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
        return float(
            self.variant.term_frequency(
                raw, doc_length=int(all_raw.sum()), max_count=int(all_raw.max())
            )[0]
        )


def safe_log(values: np.ndarray) -> np.ndarray:
    """
    ``log`` that tolerates zeros.

    Only relevant defensively: the variants never receive zero counts, because
    absent terms are not passed to :meth:`TFIDFVariant.term_frequency`.
    """
    return np.log(np.maximum(values, math.ulp(1.0)))

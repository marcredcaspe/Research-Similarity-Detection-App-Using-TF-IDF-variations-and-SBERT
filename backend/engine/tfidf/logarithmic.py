"""
Variant 2 of 3 — Logarithmic (sublinear) TF-IDF.

Term frequency is compressed logarithmically::

    TF(t,d) = 1 + log(f(t,d))    for f(t,d) > 0
    TF(t,d) = 0                  for f(t,d) = 0

Natural logarithm, matching the smoothed IDF in :mod:`engine.tfidf.base`.

Behaviour
---------
The premise is that relevance does not grow linearly with repetition: a term
appearing twenty times does not make a document twenty times more about that
term than a single mention does. The logarithm encodes that diminishing return.

Concretely, against :mod:`engine.tfidf.raw`:

=========  ========  ================
``f``      raw TF    logarithmic TF
=========  ========  ================
1          1.0       1.000
2          2.0       1.693
5          5.0       2.609
10         10.0      3.303
20         20.0      3.996
=========  ========  ================

A twentyfold increase in count produces a fourfold increase in weight. The
practical effect on this archive is that a single heavily repeated keyword can no
longer dominate a document's vector, so the cosine is driven by *how many*
distinctive terms two studies share rather than by how insistently either repeats
one of them. For comparing research abstracts -- which are short, and where an
overlap of several distinct technical terms is far stronger evidence of
similarity than one repeated buzzword -- this is usually the best-behaved of the
three variants, and it is the standard choice in information retrieval.

Note that ``f = 1`` maps to ``1.0`` under both this variant and the raw variant.
The two schemes differ only once a term repeats, so on a corpus of short titles
where almost every term appears once, their rankings converge.

Standalone use
--------------
::

    from engine.tfidf.logarithmic import LogarithmicTFIDF

    index = LogarithmicTFIDF().fit(corpus_tokens)
    vector, _ = index.transform(query_tokens)
    scores = index.cosine_scores(vector)
"""

from __future__ import annotations

import numpy as np

from .base import TFIDFVariant


class LogarithmicTFIDF(TFIDFVariant):
    """Sublinear term frequency: ``TF(t,d) = 1 + log(f(t,d))``."""

    name = 'logarithmic'
    label = 'Logarithmic TF-IDF'
    tf_formula = 'TF(t,d) = 1 + log(f(t,d)), for f(t,d) > 0'
    rationale = (
        'Compresses repeated counts logarithmically, so relevance shows '
        'diminishing returns with repetition. Prevents one heavily repeated '
        'keyword from dominating, favouring documents that share many distinct '
        'technical terms.'
    )

    def term_frequency(
        self, counts: np.ndarray, doc_length: int, max_count: int
    ) -> np.ndarray:
        """
        Apply ``1 + ln(f)``.

        ``counts`` is guaranteed strictly positive -- the base class only passes
        in terms that are actually present -- so the logarithm is always defined.
        The ``where`` guard is kept so that calling this method directly with a
        zero, as a test might, yields 0 rather than ``-inf``.
        """
        counts = counts.astype(np.float64, copy=False)
        result = np.zeros_like(counts)
        positive = counts > 0
        result[positive] = 1.0 + np.log(counts[positive])
        return result

"""
Variant 3 of 3 — Augmented (maximum-normalised) TF-IDF.

Term frequency is scaled by the document's own most frequent term, then shifted
so that every present term keeps a guaranteed floor::

    TF(t,d) = 0.5 + 0.5 * f(t,d) / max_t' f(t',d)

Behaviour
---------
Two things happen in that formula, and both matter.

**The division by the document maximum makes TF scale-free.** Every present term
lands in ``[0.5, 1.0]`` regardless of how long the document is, with the most
frequent term always scoring exactly ``1.0``. Where raw TF lets a long abstract
accumulate larger counts than a short title, augmented TF measures each term
*relative to its own document*. This is the classical fix for comparing texts of
very unequal length -- which is precisely this application's situation, where a
one-line proposed title is compared against multi-hundred-word archived
abstracts.

**The ``0.5 +`` floor compresses the dynamic range.** The ratio between the
strongest and weakest present term is capped at 2:1, no matter how lopsided the
underlying counts are. Compare the three variants on a document whose most
frequent term appears 10 times:

=========  ========  ================  =============
``f``      raw TF    logarithmic TF    augmented TF
=========  ========  ================  =============
1          1.0       1.000             0.55
2          2.0       1.693             0.60
5          5.0       2.609             0.75
10         10.0      3.303             1.00
=========  ========  ================  =============

The consequence is that under augmented TF, discrimination between documents
comes overwhelmingly from IDF and from *which* terms are shared, not from how
often they occur. That makes it the most forgiving variant -- it will surface a
conceptual overlap that the other two rank lower -- and also the least able to
distinguish a document genuinely focused on a term from one that mentions it in
passing, since a single mention already earns at least half the maximum weight.

A practical caution for interpreting results: because every shared term
contributes a substantial floor, augmented TF tends to produce **higher absolute
cosine scores** than the other two variants across the board. The scores are not
comparable across variants in absolute terms -- only the rankings and the
relative gaps are. This is worth stating explicitly if the three variants are
presented side by side, because a naive reading of "augmented gives 0.71 where
raw gives 0.48" as "augmented found more similarity" would be wrong.

Standalone use
--------------
::

    from engine.tfidf.augmented import AugmentedTFIDF

    index = AugmentedTFIDF().fit(corpus_tokens)
    vector, _ = index.transform(query_tokens)
    scores = index.cosine_scores(vector)
"""

from __future__ import annotations

import numpy as np

from .base import TFIDFVariant

#: The floor every present term receives, and the share of the weight that the
#: normalised count controls. 0.5 is the standard choice in the IR literature.
SMOOTHING = 0.5


class AugmentedTFIDF(TFIDFVariant):
    """Maximum-normalised term frequency: ``TF = 0.5 + 0.5 * f / max f``."""

    name = 'augmented'
    label = 'Augmented TF-IDF'
    tf_formula = "TF(t,d) = 0.5 + 0.5 x f(t,d) / max f(t',d)"
    rationale = (
        "Scales each count by the document's own most frequent term, so term "
        'frequency is independent of document length and every present term '
        'lands in [0.5, 1.0]. Best suited to comparing very short text against '
        'much longer text; produces higher absolute scores than the other '
        'variants, so compare rankings rather than raw values.'
    )

    def term_frequency(
        self, counts: np.ndarray, doc_length: int, max_count: int
    ) -> np.ndarray:
        """
        Apply ``0.5 + 0.5 * f / max_f``.

        ``max_count`` is the maximum over the *whole* document, supplied by the
        caller rather than taken from ``counts`` -- which matters in
        :meth:`LexicalIndex.transform`, where ``counts`` holds only the
        in-vocabulary subset of a query. Deriving the maximum from that subset
        would make a query's TF values shift according to how much of it the
        corpus happened to recognise.
        """
        counts = counts.astype(np.float64, copy=False)
        if max_count <= 0:
            return np.zeros_like(counts)
        return SMOOTHING + SMOOTHING * (counts / float(max_count))

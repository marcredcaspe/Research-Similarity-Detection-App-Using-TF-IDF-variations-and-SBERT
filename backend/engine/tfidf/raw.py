"""
Variant 1 of 3 — Raw (natural) TF-IDF.

The textbook baseline. Term frequency is the raw count of the term in the
document, with no transformation applied::

    TF(t,d) = f(t,d)

This is the project default (``SIMILARITY_ENGINE['TFIDF_VARIANT'] = 'raw'``).

Behaviour
---------
Because the count enters the weight linearly, a term repeated ten times carries
ten times the weight of a term appearing once. That makes raw TF the most
sensitive of the three variants to *emphasis*: an abstract that hammers
"blockchain" nine times will score strongly against another abstract that does
the same, which is usually the behaviour you want when detecting studies about
the same narrow topic.

The trade-off is that a long abstract has more opportunities to repeat a term
than a short one, so raw TF is the variant most influenced by document length.
The L2 normalisation applied to the finished weight vector removes the bulk of
that bias -- it is why cosine similarity is used rather than a raw dot product --
but it does not remove the relative distortion *within* a document, where one
frequently repeated term can crowd out several distinctive single-mention terms.
:mod:`engine.tfidf.logarithmic` and :mod:`engine.tfidf.augmented` address that
from two different directions.

Standalone use
--------------
Every variant works on its own, with no Django and no other variant loaded::

    from engine.tfidf.raw import RawTFIDF

    variant = RawTFIDF()
    index = variant.fit([['neural', 'network'], ['iot', 'sensor', 'network']])
    vector, counts = index.transform(['neural', 'network'])
    scores = index.cosine_scores(vector)
"""

from __future__ import annotations

import numpy as np

from .base import TFIDFVariant


class RawTFIDF(TFIDFVariant):
    """Raw-count term frequency: ``TF(t,d) = f(t,d)``."""

    name = 'raw'
    label = 'Raw TF-IDF'
    tf_formula = 'TF(t,d) = f(t,d)'
    rationale = (
        'Uses the unmodified term count, so repeated terms scale the weight '
        'linearly. The most sensitive variant to repeated emphasis, and the '
        'most influenced by document length.'
    )

    def term_frequency(
        self, counts: np.ndarray, doc_length: int, max_count: int
    ) -> np.ndarray:
        """
        Return the counts unchanged.

        ``doc_length`` and ``max_count`` are accepted for interface symmetry
        with the other variants and are deliberately unused: dividing by
        ``doc_length`` here would make this a *normalised* rather than a raw
        scheme. The old engine's breakdown displayed exactly that division while
        scoring with raw counts, which is why its arithmetic did not reconcile.
        """
        return counts.astype(np.float64, copy=True)

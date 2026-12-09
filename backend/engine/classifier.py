"""
Research field classification.

Assigns each archived study a **domain** (the problem area it serves) and a
**technique** (the technology it uses), drawn from :mod:`engine.taxonomy`. It
uses the same similarity machinery that powers the comparison engine rather than
a separate keyword table.

How it works
------------
Each taxonomy entry's descriptor is treated as an extra document. The TF-IDF
index is fitted over **the archive plus the descriptors together**, so:

- every vector lives in one shared vocabulary, and
- IDF reflects how terms are actually distributed across the real archive, not
  across a handful of hand-written passages.

A study's affinity for a field is then the cosine between their vectors -- the
identical operation the comparison screen performs between a proposal and an
archived study. When SBERT is available, its descriptor cosine is blended in at
the configured hybrid weights, so the classifier and the comparison engine weigh
lexical against semantic evidence the same way.

Two additions on top of the cosine
----------------------------------
**Anchor bonus.** Short titles often carry too few terms for the cosine alone to
separate neighbouring fields. A bounded bonus for high-signal terminology breaks
those ties without letting keywords override the similarity score.

**An unclassified outcome.** A study whose best field is weak, or which sits
almost equally between several, is left unclassified rather than forced into the
nearest bucket. Trend statistics that quietly absorb every uncertain assignment
would look more authoritative than the evidence supports.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field as dataclass_field

import numpy as np

from . import config as engine_config
from .errors import ComponentUnavailableError
from .preprocessor import preprocessor
from .taxonomy import AXIS_DOMAIN, AXIS_TECHNIQUE, UNCLASSIFIED, entries_for
from .tfidf import get_variant

#: Weight of the anchor bonus relative to the cosine. Deliberately small:
#: anchors break ties, they do not decide the classification.
ANCHOR_WEIGHT = 0.16

#: Anchor hits needed for the full bonus.
ANCHOR_SATURATION = 4

#: Minimum affinity the best field must reach, or the study stays unclassified.
#: Cosines against a descriptor are naturally modest, because a descriptor
#: summarises a whole field rather than a single study.
MIN_AFFINITY = 0.05

#: The best field must also hold this share of the study's total affinity.
#: Scaled per axis by the number of fields: with N fields an even spread gives
#: each 1/N, and a classification is only accepted at a clear multiple of that.
SHARE_MULTIPLIER = 1.45


@dataclass(frozen=True)
class FieldAssignment:
    """The classification outcome for one study on one axis."""

    axis: str
    field_key: str
    confidence: float
    #: Every field's share of the study's total affinity, best first.
    scores: dict[str, float] = dataclass_field(default_factory=dict)
    #: Gap between best and runner-up. A small margin means the study genuinely
    #: straddles two fields.
    margin: float = 0.0
    #: Anchor terms that fired for the assigned field, for explanation.
    matched_anchors: tuple[str, ...] = ()

    @property
    def is_classified(self) -> bool:
        return self.field_key != UNCLASSIFIED

    def as_dict(self) -> dict:
        return {
            'axis': self.axis,
            'field': self.field_key,
            'confidence': round(self.confidence, 4),
            'margin': round(self.margin, 4),
            'scores': {k: round(v, 4) for k, v in self.scores.items()},
            'matched_anchors': list(self.matched_anchors),
        }


@dataclass(frozen=True)
class Classification:
    """Both axes for one study."""

    domain: FieldAssignment
    technique: FieldAssignment

    def as_dict(self) -> dict:
        return {'domain': self.domain.as_dict(), 'technique': self.technique.as_dict()}


class FieldClassifier:
    """
    Classifies studies against the taxonomy.

    Descriptor and anchor preprocessing is cached per axis; it depends only on
    the taxonomy, which does not change at runtime.
    """

    def __init__(self):
        self._lock = threading.Lock()
        #: axis -> (descriptor_tokens, anchor_sets, descriptor_texts)
        self._prepared: dict[str, tuple] = {}

    # ── Taxonomy preparation ───────────────────────────────────────────

    def _prepare(self, axis: str) -> tuple:
        """Preprocess one axis's descriptors and anchors once."""
        cached = self._prepared.get(axis)
        if cached is not None:
            return cached

        with self._lock:
            cached = self._prepared.get(axis)
            if cached is not None:
                return cached

            descriptor_tokens, anchor_sets, descriptor_texts = [], [], []
            for entry in entries_for(axis):
                descriptor_tokens.append(preprocessor.tokens_for(entry.descriptor))
                descriptor_texts.append(entry.descriptor)

                # Anchors go through the same pipeline as the documents they
                # will be compared against. Without this, an anchor written as
                # "farming" would never match a token lemmatised to "farm".
                anchors: set[str] = set()
                for term in entry.anchors:
                    anchors.update(preprocessor.tokens_for(term))
                anchor_sets.append(frozenset(anchors))

            cached = (descriptor_tokens, anchor_sets, descriptor_texts)
            self._prepared[axis] = cached
            return cached

    # ── Public API ─────────────────────────────────────────────────────

    def classify(
        self,
        documents: list,
        *,
        variant: str | None = None,
        mode: str | None = None,
        use_semantic: bool = True,
    ) -> list[Classification]:
        """
        Classify a batch of studies on both axes.

        Args:
            documents: Objects exposing ``tokens`` and, optionally, ``vector``
                and ``combined_text``. :class:`engine.similarity.Document`
                satisfies this.
            variant: TF-IDF variant. Defaults to the configured one, so
                classification and comparison agree on the weighting scheme.
            mode: Scoring mode (``hybrid``, ``tfidf`` or ``sbert``). Defaults to
                the configured one. Together with ``variant`` this is how the
                archive screen previews the fields under another preset.
            use_semantic: Blend in SBERT descriptor similarity when available.

        Returns:
            One :class:`Classification` per document, in the same order.
        """
        if not documents:
            return []

        cfg = engine_config.resolve(mode=mode, variant=variant)
        corpus_tokens = [self._tokens_of(doc) for doc in documents]
        domains = self._classify_axis(
            AXIS_DOMAIN, documents, corpus_tokens, cfg, use_semantic
        )
        techniques = self._classify_axis(
            AXIS_TECHNIQUE, documents, corpus_tokens, cfg, use_semantic
        )
        return [Classification(d, t) for d, t in zip(domains, techniques)]

    def classify_one(
        self,
        document,
        corpus_documents: list,
        *,
        variant: str | None = None,
        mode: str | None = None,
        use_semantic: bool = True,
    ) -> Classification:
        """
        Classify a single study against a corpus.

        The corpus is needed because IDF is corpus-relative: classifying one
        document in isolation would give every term the same weight. The
        document itself is appended to the corpus if it is not already in it.
        """
        batch = list(corpus_documents)
        if not any(getattr(d, 'id', None) == getattr(document, 'id', object())
                   for d in batch):
            batch.append(document)
            target = len(batch) - 1
        else:
            target = next(
                i for i, d in enumerate(batch)
                if getattr(d, 'id', None) == getattr(document, 'id', None)
            )

        return self.classify(
            batch, variant=variant, mode=mode, use_semantic=use_semantic
        )[target]

    # ── Per-axis scoring ───────────────────────────────────────────────

    def _classify_axis(
        self, axis, documents, corpus_tokens, cfg, use_semantic
    ) -> list[FieldAssignment]:
        descriptor_tokens, anchor_sets, descriptor_texts = self._prepare(axis)

        semantic = None
        if use_semantic and cfg.uses_sbert:
            semantic = self._semantic_affinity(documents, descriptor_texts)

        if semantic is not None and not cfg.uses_tfidf:
            # SBERT only: the lexical cosine would carry a weight of zero, so it
            # is not computed at all.
            affinity = semantic
        else:
            lexical = self._lexical_affinity(
                corpus_tokens, descriptor_tokens, cfg.variant
            )
            if semantic is not None:
                affinity = (cfg.alpha * lexical) + (cfg.beta * semantic)
            else:
                # TF-IDF only, or a mode needing SBERT on a machine without it:
                # classification falls back to the lexical signal rather than
                # leaving the archive unclassified.
                affinity = lexical

        affinity = affinity + self._anchor_bonus(corpus_tokens, anchor_sets)

        entries = entries_for(axis)
        min_share = SHARE_MULTIPLIER / len(entries)
        return [
            self._assign(
                axis, entries, affinity[i], corpus_tokens[i], anchor_sets, min_share
            )
            for i in range(len(documents))
        ]

    def _lexical_affinity(
        self, corpus_tokens, descriptor_tokens, variant_name
    ) -> np.ndarray:
        """
        Cosine between every study and every descriptor.

        Fitting over the corpus *and* the descriptors together is what puts both
        in one vocabulary with corpus-derived IDF.
        """
        variant = get_variant(variant_name)
        index = variant.fit(corpus_tokens + descriptor_tokens)

        n_docs = len(corpus_tokens)
        # Rows are already L2-normalised, so the product is the cosine. The
        # matrices are sparse; the studies-by-descriptors result is small, so it
        # is densified for the arithmetic that follows.
        return np.clip(
            (index.matrix[:n_docs] @ index.matrix[n_docs:].T).toarray(), 0.0, 1.0
        )

    def _semantic_affinity(self, documents, descriptor_texts) -> np.ndarray | None:
        """Cosine between every study's embedding and every descriptor's."""
        from .sbert_engine import get_sbert_engine  # noqa: PLC0415

        try:
            engine = get_sbert_engine()
            field_matrix = engine.encode_texts(list(descriptor_texts))
        except ComponentUnavailableError:
            # Expected on a lexical-only deployment: classification proceeds
            # without the semantic signal rather than failing.
            return None
        except Exception:
            return None

        dim = field_matrix.shape[1]
        doc_matrix = np.zeros((len(documents), dim), dtype=np.float32)
        missing = []
        for i, doc in enumerate(documents):
            vector = getattr(doc, 'vector', None)
            if vector is not None and vector.shape[0] == dim:
                doc_matrix[i] = vector
            else:
                missing.append(i)

        if missing:
            try:
                encoded = engine.encode_texts(
                    [documents[i].combined_text for i in missing]
                )
            except Exception:
                return None
            for slot, i in enumerate(missing):
                doc_matrix[i] = encoded[slot]

        return np.clip(doc_matrix @ field_matrix.T, 0.0, 1.0).astype(np.float64)

    @staticmethod
    def _anchor_bonus(corpus_tokens, anchor_sets) -> np.ndarray:
        """Bounded bonus for high-signal terminology."""
        bonus = np.zeros((len(corpus_tokens), len(anchor_sets)))
        for i, tokens in enumerate(corpus_tokens):
            present = set(tokens)
            for j, anchors in enumerate(anchor_sets):
                hits = len(present & anchors)
                if hits:
                    bonus[i, j] = ANCHOR_WEIGHT * min(hits / ANCHOR_SATURATION, 1.0)
        return bonus

    @staticmethod
    def _assign(
        axis, entries, affinities, tokens, anchor_sets, min_share
    ) -> FieldAssignment:
        """Turn one study's affinity row into an assignment."""
        total = float(affinities.sum())
        if total <= 0:
            return FieldAssignment(
                axis=axis, field_key=UNCLASSIFIED, confidence=0.0,
                scores={e.key: 0.0 for e in entries},
            )

        shares = affinities / total
        order = np.argsort(-shares)
        best, second = int(order[0]), int(order[1])

        scores = {entries[int(j)].key: float(shares[int(j)]) for j in order}
        margin = float(shares[best] - shares[second])

        strong_enough = (
            float(affinities[best]) >= MIN_AFFINITY
            and float(shares[best]) >= min_share
        )
        if not strong_enough:
            return FieldAssignment(
                axis=axis, field_key=UNCLASSIFIED,
                confidence=float(shares[best]), scores=scores, margin=margin,
            )

        matched = tuple(sorted(set(tokens) & anchor_sets[best]))
        return FieldAssignment(
            axis=axis,
            field_key=entries[best].key,
            confidence=float(shares[best]),
            scores=scores,
            margin=margin,
            matched_anchors=matched[:12],
        )

    @staticmethod
    def _tokens_of(doc) -> list[str]:
        """Stored tokens, or preprocess on demand for an unindexed record."""
        tokens = getattr(doc, 'tokens', None)
        if tokens:
            return list(tokens)
        return preprocessor.tokens_for(doc.combined_text)


#: Shared instance. The only state is the cached taxonomy preprocessing, built
#: once under a lock and never mutated afterwards.
field_classifier = FieldClassifier()

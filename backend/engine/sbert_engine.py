"""
SBERT (Sentence-BERT) semantic similarity engine.

Encodes text into dense sentence embeddings with ``sentence-transformers`` and
scores documents by cosine similarity of those embeddings. Where TF-IDF matches
vocabulary, SBERT matches meaning: "student dropout forecasting" and "predicting
learner attrition" share almost no terms but sit close together in embedding
space.

What changed and why
--------------------
**Embeddings are no longer pickled.** Vectors were stored as
``pickle.dumps(numpy_array)`` in a ``BinaryField`` and read back with
``pickle.loads``. Unpickling database content is arbitrary code execution if a
row is ever tampered with, and pickled numpy arrays are not portable across
numpy versions -- a ``pip install -U numpy`` could silently break every stored
vector. Vectors are now stored as plain little-endian float32 bytes with the
dimension and model name recorded alongside, which is safe to load, portable,
and half the size.

**Unavailability is a typed error, not an import crash.** ``sentence-transformers``
pulls in PyTorch -- a multi-gigabyte install that a lexical-only deployment has no
use for. The import happens lazily inside a guard, so ``mode='tfidf'`` runs on a
machine where the package was never installed. Anything that goes wrong loading
the model raises :class:`ComponentUnavailableError`, which hybrid mode catches to
degrade to lexical-only and which an explicit ``mode='sbert'`` request surfaces as
a clean 503.

**Breakdowns are computed on demand.** The old engine built a full breakdown --
including WordPiece token lists and vector samples -- for every document in the
archive, then returned five. :meth:`explain` is now called only for the documents
actually shown.
"""

from __future__ import annotations

import re
import threading

import numpy as np

from .errors import ComponentUnavailableError

#: Storage dtype. float32 is what the models emit; float64 would double the size
#: for no gain, and the cosine is unaffected at this precision.
VECTOR_DTYPE = np.dtype('<f4')   # little-endian float32, explicit for portability

#: Component name used in error payloads.
COMPONENT = 'sbert'

#: Sentence boundary used to split long text into chunks.
_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+')


class SBERTEngine:
    """
    Sentence embedding and semantic similarity.

    One model instance is shared process-wide, loaded under a lock on first use.
    The model is read-only after loading, so concurrent encoding is safe.
    """

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name
        self._model = None
        self._load_error: str | None = None
        #: Cached answer to "is the package installed?", so the filesystem is
        #: probed once rather than on every configuration request.
        self._importable: bool | None = None
        self._lock = threading.Lock()

    # ── Availability ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        """
        Whether SBERT can run, without raising and without loading the model.

        Deliberately cheap. The obvious implementation forces a load attempt,
        and loading the transformer takes roughly twenty-five seconds on a cold
        process -- so the configuration endpoint, which every screen requests on
        arrival, would stall the entire interface behind a model nobody had
        asked to use yet.

        Instead this reports whether the dependency is importable and whether a
        previous load has already failed. A model that imports but fails to load
        later still degrades correctly, because every actual use goes through
        :meth:`_get_model` and raises :class:`ComponentUnavailableError`.
        """
        if self._model is not None:
            return True
        if self._load_error is not None:
            return False
        if self._importable is not None:
            return self._importable

        # find_spec locates the package without executing it. Importing
        # sentence-transformers pulls in torch and transformers, which takes
        # roughly thirty seconds on a cold process -- so even an import, never
        # mind a model load, is far too expensive for a probe that answers a
        # yes/no question on every page load.
        #
        # A present package that then fails to import is still handled: every
        # actual use goes through _get_model, which raises
        # ComponentUnavailableError and lets the caller degrade.
        from importlib.util import find_spec  # noqa: PLC0415

        try:
            self._importable = find_spec('sentence_transformers') is not None
        except (ImportError, ValueError):
            self._importable = False

        if not self._importable:
            # Plain wording: this reaches the interface. The package name
            # and the import error belong in the log, not in front of a user.
            self._load_error = (
                'Semantic scoring is not installed on this server.'
            )
        return self._importable

    @property
    def is_loaded(self) -> bool:
        """Whether the model is resident, i.e. a comparison will not wait."""
        return self._model is not None

    def availability(self) -> dict:
        """Availability plus the reason, for the configuration endpoint."""
        available = self.is_available()
        return {
            'component': COMPONENT,
            'available': available,
            'loaded': self.is_loaded,
            'model_name': self.model_name,
            'reason': None if available else self._load_error,
        }

    def _get_model(self):
        """
        Load the sentence-transformers model, or raise a typed error.

        Raises:
            ComponentUnavailableError: If the package is missing, the model
                weights cannot be found or downloaded, or loading fails for any
                other reason. Never propagates ``ImportError`` or ``OSError``.
        """
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            raise ComponentUnavailableError(
                COMPONENT,
                f'SBERT semantic scoring is unavailable: {self._load_error}',
                detail={'model_name': self.model_name},
            )

        with self._lock:
            if self._model is not None:
                return self._model
            if self._load_error is None:
                try:
                    from sentence_transformers import (  # noqa: PLC0415
                        SentenceTransformer,
                    )
                except ImportError as exc:
                    self._load_error = (
                        'the sentence-transformers package is not installed '
                        f'({exc}). Install it, or run the engine in '
                        "mode='tfidf'."
                    )
                else:
                    try:
                        self._model = SentenceTransformer(self.model_name)
                    except Exception as exc:
                        # Typically a missing model cache with no network
                        # available on first run.
                        self._load_error = (
                            f'the model {self.model_name!r} could not be '
                            f'loaded ({type(exc).__name__}: {exc}). It is '
                            'downloaded on first use and needs network access '
                            'once.'
                        )

        if self._model is None:
            raise ComponentUnavailableError(
                COMPONENT,
                f'SBERT semantic scoring is unavailable: {self._load_error}',
                detail={'model_name': self.model_name},
            )
        return self._model

    def warm_up(self) -> dict:
        """
        Force the import and model load now, and report the outcome.

        Unlike :meth:`availability`, this deliberately pays the full cost, so
        that a background warm-up at startup absorbs it instead of the first
        person to run a comparison.
        """
        try:
            self._get_model()
        except ComponentUnavailableError:
            pass
        return self.availability()

    @property
    def dimension(self) -> int | None:
        """
        Embedding dimension, or ``None`` if the model is unavailable.

        sentence-transformers 6.x renamed ``get_sentence_embedding_dimension``
        to ``get_embedding_dimension`` and warns on the old name, so the new one
        is preferred and the old kept as a fallback for 3.x and 4.x installs.
        """
        try:
            model = self._get_model()
        except ComponentUnavailableError:
            return None

        for attribute in ('get_embedding_dimension',
                          'get_sentence_embedding_dimension'):
            getter = getattr(model, attribute, None)
            if callable(getter):
                return int(getter())
        return None

    # ── Encoding ───────────────────────────────────────────────────────

    def encode_text(self, text: str, long_text: str = 'truncate') -> np.ndarray:
        """Encode a single text into a unit-normalised embedding."""
        if long_text == 'chunk':
            return self.encode_texts([text], long_text=long_text)[0]
        return self.encode_texts([text])[0]

    def encode_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        long_text: str = 'truncate',
    ) -> np.ndarray:
        """
        Encode texts into unit-normalised embeddings.

        Normalising at encode time means every later cosine is a plain dot
        product, and stored vectors are directly comparable without renormalising
        on load.

        Returns:
            Array of shape ``(len(texts), dim)``, dtype float32.
        """
        if not texts:
            return np.zeros((0, 0), dtype=VECTOR_DTYPE)

        model = self._get_model()
        if long_text == 'chunk':
            return self._encode_chunked(model, texts, batch_size)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=VECTOR_DTYPE)

    # ── Long text ──────────────────────────────────────────────────────

    def input_limit(self) -> int | None:
        """
        Word pieces the model reads per text, excluding the two special tokens.

        ``None`` if the model is unavailable. For all-MiniLM-L6-v2 the model
        reads 256 tokens, so 254 word pieces of the text itself.
        """
        try:
            model = self._get_model()
        except ComponentUnavailableError:
            return None
        return int(model.max_seq_length) - 2

    def word_piece_count(self, text: str) -> int:
        """How many word pieces the model's own tokenizer makes of ``text``."""
        model = self._get_model()
        return len(model.tokenizer(text, add_special_tokens=False)['input_ids'])

    def split_into_chunks(self, text: str) -> list[str]:
        """
        Split ``text`` into pieces that each fit within the input limit.

        Sentences are kept whole and packed in order; a single sentence longer
        than the limit is cut between words. A text that already fits is
        returned as one piece, unchanged, so its embedding is exactly the one
        truncation would give.
        """
        model = self._get_model()
        limit = int(model.max_seq_length) - 2
        tokenizer = model.tokenizer

        def size(piece: str) -> int:
            return len(tokenizer(piece, add_special_tokens=False)['input_ids'])

        text = (text or '').strip()
        if not text or size(text) <= limit:
            return [text]

        sentences = [s for s in _SENTENCE_SPLIT.split(text) if s.strip()]
        units: list[str] = []
        for sentence in sentences:
            if size(sentence) <= limit:
                units.append(sentence)
                continue
            words, current = sentence.split(), []
            for word in words:
                if current and size(' '.join(current + [word])) > limit:
                    units.append(' '.join(current))
                    current = []
                current.append(word)
            if current:
                units.append(' '.join(current))

        chunks, current = [], ''
        for unit in units:
            candidate = f'{current} {unit}'.strip()
            if current and size(candidate) > limit:
                chunks.append(current)
                current = unit
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    def _encode_chunked(self, model, texts: list[str], batch_size: int) -> np.ndarray:
        """
        Encode each text as the length-weighted mean of its chunk embeddings.

        Each chunk is encoded and normalised as usual; the chunk vectors of one
        text are averaged with weights proportional to their word-piece counts,
        so a short closing chunk does not count as much as a full one, and the
        mean is normalised again so later cosines stay plain dot products.
        """
        tokenizer = model.tokenizer
        pieces: list[str] = []
        owners: list[int] = []
        weights: list[int] = []
        for index, text in enumerate(texts):
            for chunk in self.split_into_chunks(text):
                pieces.append(chunk)
                owners.append(index)
                weights.append(max(
                    1, len(tokenizer(chunk, add_special_tokens=False)['input_ids'])
                ))

        embeddings = np.asarray(model.encode(
            pieces,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ), dtype=np.float64)

        out = np.zeros((len(texts), embeddings.shape[1]), dtype=np.float64)
        for row, owner, weight in zip(embeddings, owners, weights):
            out[owner] += weight * row
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return np.asarray(out / norms, dtype=VECTOR_DTYPE)

    def storage_tag(self, long_text: str = 'truncate') -> str:
        """
        The ``model_name`` stored with a vector.

        Vectors encoded in chunks are tagged ``<model>+chunk`` so the index
        knows how each one was produced: a chunked vector is never compared as
        if it were a truncated one, and changing SBERT_LONG_TEXT makes the
        stored vectors stale so ``reindex`` re-encodes them.
        """
        return self.model_name if long_text != 'chunk' else f'{self.model_name}+chunk'

    # ── Storage ────────────────────────────────────────────────────────

    @staticmethod
    def serialize_vector(vector: np.ndarray) -> bytes:
        """
        Serialise an embedding to raw little-endian float32 bytes.

        No pickle: the output is a plain buffer with no executable content.
        """
        return np.ascontiguousarray(vector, dtype=VECTOR_DTYPE).tobytes()

    @staticmethod
    def deserialize_vector(blob: bytes | memoryview | bytearray) -> np.ndarray:
        """
        Read an embedding back from raw bytes.

        Raises:
            ValueError: If the buffer length is not a whole number of float32
                values, which would mean a truncated or corrupted row.
        """
        buffer = bytes(blob)
        if len(buffer) % VECTOR_DTYPE.itemsize != 0:
            raise ValueError(
                f'Stored vector is {len(buffer)} bytes, not a multiple of '
                f'{VECTOR_DTYPE.itemsize}; the row is corrupt.'
            )
        return np.frombuffer(buffer, dtype=VECTOR_DTYPE)

    # ── Scoring ────────────────────────────────────────────────────────

    def cosine_scores(
        self, query_vector: np.ndarray, doc_matrix: np.ndarray
    ) -> np.ndarray:
        """
        Cosine similarity of one query against a matrix of document embeddings.

        Both sides are re-normalised defensively -- stored vectors should already
        be unit length, but a vector written by an older build of this code may
        not be, and silently returning an out-of-range "cosine" would be worse
        than the cost of a norm.

        Scores are clipped to ``[0, 1]``. Sentence embeddings can legitimately be
        negatively correlated, but a negative similarity has no meaning in a
        "how alike are these studies" report and would make the hybrid score
        non-monotonic.
        """
        if doc_matrix.size == 0:
            return np.zeros(0, dtype=np.float64)

        query = _unit(np.asarray(query_vector, dtype=np.float64))
        docs = np.asarray(doc_matrix, dtype=np.float64)
        norms = np.linalg.norm(docs, axis=1, keepdims=True)
        np.divide(docs, norms, out=docs, where=norms > 1e-12)

        return np.clip(docs @ query, 0.0, 1.0)

    def explain(
        self,
        query_text: str,
        doc_text: str,
        query_vector: np.ndarray,
        doc_vector: np.ndarray,
        cosine_score: float,
    ) -> dict:
        """
        Build a step-by-step breakdown for one query/document pair.

        Called only for documents actually returned to the user.
        """
        query = np.asarray(query_vector, dtype=np.float64)
        doc = np.asarray(doc_vector, dtype=np.float64)

        query_norm = float(np.linalg.norm(query))
        doc_norm = float(np.linalg.norm(doc))
        dot = float(np.dot(query, doc))

        # Angular distance is the true metric form of cosine similarity: unlike
        # the cosine itself it satisfies the triangle inequality, so differences
        # between scores are meaningful to compare.
        clamped = max(-1.0, min(1.0, cosine_score))
        angular_distance = float(np.arccos(clamped))
        angular_similarity = 1.0 - (angular_distance / np.pi)

        tokenization = self._tokenization_sample(query_text, doc_text)

        return {
            'wordpiece_tokenization': tokenization,
            'embedding_generation': {
                'description': (
                    'The transformer encodes the text into a single dense '
                    'vector. Position in this space reflects meaning, so two '
                    'studies can score highly while sharing few words.'
                ),
                'model_name': self.model_name,
                'embedding_dimension': int(query.shape[0]),
                'query_vector_sample': [round(float(x), 4) for x in query[:8]],
                'doc_vector_sample': [round(float(x), 4) for x in doc[:8]],
                'query_vector_norm': round(query_norm, 6),
                'doc_vector_norm': round(doc_norm, 6),
            },
            'cosine_similarity': {
                'description': (
                    'Cosine similarity of the two embeddings. Both vectors are '
                    'unit length, so this is their dot product.'
                ),
                'formula': 'cos(theta) = (Q . D) / (||Q|| x ||D||)',
                'dot_product': round(dot, 6),
                'query_magnitude': round(query_norm, 6),
                'doc_magnitude': round(doc_norm, 6),
                'cosine_score': round(float(cosine_score), 6),
            },
            'angular_distance': {
                'description': (
                    'The angle between the embeddings. Unlike cosine '
                    'similarity this is a true distance metric, so gaps '
                    'between scores can be compared directly.'
                ),
                'formula': 'angular_distance = arccos(cosine_similarity)',
                'angular_distance_radians': round(angular_distance, 6),
                'angular_distance_degrees': round(np.degrees(angular_distance), 4),
                'angular_similarity': round(angular_similarity, 6),
            },
        }

    def _tokenization_sample(self, query_text: str, doc_text: str) -> dict:
        """
        WordPiece token samples for display.

        Tokenisation is best-effort: if the tokeniser is not reachable the rest
        of the breakdown is still valuable, so a failure here degrades to a note
        instead of losing the whole explanation.
        """
        payload: dict = {
            'description': (
                'SBERT splits text into subword units, so unseen technical '
                'terms are represented by familiar fragments rather than '
                'discarded as unknown words.'
            ),
            'model_name': self.model_name,
        }
        try:
            tokenizer = self._get_model().tokenizer
            query_tokens = tokenizer.tokenize(query_text[:1000])
            doc_tokens = tokenizer.tokenize(doc_text[:1000])
        except Exception:
            payload['available'] = False
            payload['note'] = 'Tokeniser details are unavailable in this deployment.'
            return payload

        payload.update({
            'available': True,
            'query_wordpiece_tokens': query_tokens[:30],
            'query_token_count': len(query_tokens),
            'doc_wordpiece_tokens': doc_tokens[:30],
            'doc_token_count': len(doc_tokens),
            'note': (
                'Samples are truncated to the first 1000 characters and 30 '
                'tokens for display.'
            ),
        })
        return payload


def _unit(vector: np.ndarray) -> np.ndarray:
    """L2-normalise a vector, leaving an all-zero vector unchanged."""
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return vector
    return vector / norm


def get_sbert_engine() -> SBERTEngine:
    """
    Return the shared engine, configured from settings.

    Looked up lazily rather than instantiated at import so that importing this
    module never requires Django settings to be configured -- which is what lets
    the TF-IDF variants be used standalone.
    """
    global _engine
    from django.conf import settings  # noqa: PLC0415 - deferred on purpose

    configured = (getattr(settings, 'SIMILARITY_ENGINE', None) or {}).get(
        'SBERT_MODEL', 'all-MiniLM-L6-v2'
    )
    if _engine is None or _engine.model_name != configured:
        _engine = SBERTEngine(model_name=configured)
    return _engine


_engine: SBERTEngine | None = None

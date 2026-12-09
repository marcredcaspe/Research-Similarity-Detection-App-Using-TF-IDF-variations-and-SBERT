"""
Tests for SBERT_LONG_TEXT: truncation (the evaluated default) and chunking.

A small fake model stands in for all-MiniLM-L6-v2 so the tests need no PyTorch:
its tokenizer counts one word piece per word and it reads 12 tokens (10 word
pieces once the two special tokens are subtracted).
"""

from __future__ import annotations

import numpy as np
from django.test import SimpleTestCase, override_settings

from engine import config as engine_config
from engine.errors import EngineConfigurationError
from engine.sbert_engine import SBERTEngine


class _FakeTokenizer:
    def __call__(self, text, add_special_tokens=True):
        ids = list(range(len(text.split())))
        return {'input_ids': ids}


class _FakeModel:
    max_seq_length = 12

    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.seen: list[str] = []

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        vectors = []
        for text in texts:
            vector = np.zeros(26)
            # Mimic truncation: only the first 10 words are read.
            for char in ' '.join(text.split()[:10]).lower():
                if 'a' <= char <= 'z':
                    vector[ord(char) - 97] += 1.0
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return np.asarray(vectors, dtype=np.float32)


class _FakeEngine(SBERTEngine):
    def __init__(self):
        super().__init__(model_name='fake-model')
        self._model = _FakeModel()

    def _get_model(self):
        return self._model


SHORT = 'Rice leaf disease detection on a phone.'
LONG = ('Rice leaf disease detection on a phone. Farmers inspect fields by eye. '
        'Deep learning models classify leaf images offline. '
        'The study compares lightweight models for speed and accuracy.')


class LongTextTests(SimpleTestCase):

    def test_default_is_truncate(self):
        self.assertEqual(engine_config.resolve().sbert_long_text, 'truncate')

    @override_settings(SIMILARITY_ENGINE={'SBERT_LONG_TEXT': 'sideways'})
    def test_unknown_value_is_rejected(self):
        with self.assertRaises(EngineConfigurationError):
            engine_config.resolve()

    def test_short_text_gives_identical_vector(self):
        engine = _FakeEngine()
        truncated = engine.encode_texts([SHORT])
        chunked = engine.encode_texts([SHORT], long_text='chunk')
        np.testing.assert_allclose(truncated, chunked, atol=1e-6)

    def test_long_text_is_split_into_pieces_that_fit(self):
        engine = _FakeEngine()
        chunks = engine.split_into_chunks(LONG)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c.split()) <= 10 for c in chunks))
        self.assertEqual(' '.join(chunks).split(), LONG.split())

    def test_chunked_vector_reads_the_whole_text(self):
        engine = _FakeEngine()
        truncated = engine.encode_texts([LONG])[0]
        chunked = engine.encode_texts([LONG], long_text='chunk')[0]
        self.assertAlmostEqual(float(np.linalg.norm(chunked)), 1.0, places=5)
        self.assertLess(float(np.dot(truncated, chunked)), 0.9999)

    def test_storage_tag_marks_chunked_vectors(self):
        engine = _FakeEngine()
        self.assertEqual(engine.storage_tag('truncate'), 'fake-model')
        self.assertEqual(engine.storage_tag('chunk'), 'fake-model+chunk')

    def test_input_limit_excludes_special_tokens(self):
        self.assertEqual(_FakeEngine().input_limit(), 10)

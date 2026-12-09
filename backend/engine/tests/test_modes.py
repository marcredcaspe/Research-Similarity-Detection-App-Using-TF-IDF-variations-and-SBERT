"""
Tests for mode isolation, configuration resolution, and score interpretation.

The central guarantee under test: TF-IDF and SBERT can each run alone, and an
unavailable component degrades or errors cleanly instead of crashing.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
from django.test import SimpleTestCase, override_settings

from engine import config as engine_config
from engine.errors import (
    ComponentUnavailableError,
    EmptyCorpusError,
    EmptyQueryError,
    EngineConfigurationError,
    UnknownModeError,
    UnknownVariantError,
)
from engine.sbert_engine import SBERTEngine
from engine.similarity import Document, interpret_score, similarity_engine

BASE_CONFIG = {
    'MODE': 'hybrid',
    'TFIDF_VARIANT': 'raw',
    'WEIGHTS': {'tfidf': 0.4, 'sbert': 0.6},
    'TOP_K': 3,
    'SBERT_MODEL': 'all-MiniLM-L6-v2',
    'ALLOW_DEGRADED': True,
    'MAX_INPUT_CHARS': 10000,
}


def make_documents():
    """A fresh document set. Never share these between runs: the engine fills
    in ``tokens`` on them, so reuse would leak state across variants."""
    return [
        Document(
            1, 'Real-Time Face Mask Detection Using Convolutional Neural Networks',
            'A CNN detects masks on campus from live camera feeds using '
            'MobileNetV2 transfer learning and alerts security staff.',
        ),
        Document(
            2, 'Predictive Analytics for Student Academic Performance',
            'Forecasting academic performance from prerequisite grades and '
            'attendance with gradient boosting, generating early warnings for '
            'academic advisers.',
        ),
        Document(
            3, 'Smart Campus Parking Management Using IoT Sensors',
            'Ultrasonic sensors and Arduino microcontrollers report parking slot '
            'occupancy to a Firebase database shown in a mobile application.',
        ),
    ]


QUERY = {
    'query_title': 'A Web-Based Student Risk Prediction System Using Machine Learning',
    'query_background': (
        'Institutions need an early warning system identifying students at risk '
        'of failing based on engagement, attendance and assessment records.'
    ),
    'query_problem': (
        'How can a secure web application predict academic risk so faculty can '
        'intervene in time?'
    ),
}


class FakeSBERT(SBERTEngine):
    """
    A deterministic stand-in for the real model.

    Lets mode behaviour be tested without installing PyTorch. Embeds text as a
    normalised bag-of-characters vector -- meaningless semantically, but stable and
    genuinely varying between texts, which is all the orchestration needs.
    """

    def __init__(self):
        super().__init__(model_name='fake-test-model')
        self._model = object()      # non-None, so availability checks pass

    def _get_model(self):
        return self._model

    def encode_texts(self, texts, batch_size=32):
        vectors = []
        for text in texts:
            vector = np.zeros(26, dtype=np.float32)
            for char in text.lower():
                if 'a' <= char <= 'z':
                    vector[ord(char) - 97] += 1.0
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return np.asarray(vectors, dtype=np.float32)

    def explain(self, **kwargs):
        return {'stub': True}


@override_settings(SIMILARITY_ENGINE=BASE_CONFIG)
class ModeIsolationTests(SimpleTestCase):
    """Each mode must run on its own."""

    def test_tfidf_mode_needs_no_sbert(self):
        """
        Lexical-only scoring must work with sentence-transformers absent.

        Simulated by making the loader raise the same typed error a missing
        install produces. Reaching SBERT at all in this mode would fail the test.
        """
        def explode():
            raise ComponentUnavailableError('sbert', 'not installed in this test')

        with mock.patch(
            'engine.similarity.get_sbert_engine', side_effect=explode
        ):
            result = similarity_engine.compare(
                documents=make_documents(), mode='tfidf', **QUERY
            )

        self.assertEqual(result['engine']['mode'], 'tfidf')
        self.assertFalse(result['engine']['degraded'])
        self.assertEqual(len(result['results']), 3)
        for item in result['results']:
            self.assertIn('tfidf_score', item['scores'])
            self.assertNotIn('sbert_score', item['scores'])
            self.assertIn('tfidf_breakdown', item)
            self.assertNotIn('sbert_breakdown', item)

    def test_tfidf_mode_weights_the_score_fully(self):
        """
        In lexical-only mode the score must not be scaled by alpha=0.4.

        Otherwise an identical document would report 40%.
        """
        docs = make_documents()
        identical = Document(99, docs[1].title, docs[1].abstract)
        result = similarity_engine.compare(
            documents=[identical],
            mode='tfidf',
            query_title=docs[1].title,
            query_background=docs[1].abstract,
            query_problem='',
        )
        self.assertAlmostEqual(
            result['results'][0]['scores']['total_score'], 1.0, places=6
        )

    def test_sbert_mode_needs_no_tfidf(self):
        with mock.patch('engine.similarity.get_sbert_engine', return_value=FakeSBERT()):
            result = similarity_engine.compare(
                documents=make_documents(), mode='sbert', **QUERY
            )

        self.assertEqual(result['engine']['mode'], 'sbert')
        for item in result['results']:
            self.assertIn('sbert_score', item['scores'])
            self.assertNotIn('tfidf_score', item['scores'])
            self.assertNotIn('tfidf_breakdown', item)

    def test_sbert_mode_raises_cleanly_when_unavailable(self):
        """
        Semantic-only cannot degrade: there is nothing to fall back to.

        It must raise a typed 503, not an ImportError or an OSError.
        """
        def explode():
            raise ComponentUnavailableError('sbert', 'not installed in this test')

        with mock.patch(
            'engine.similarity.get_sbert_engine', side_effect=explode
        ):
            with self.assertRaises(ComponentUnavailableError) as caught:
                similarity_engine.compare(
                    documents=make_documents(), mode='sbert', **QUERY
                )
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(caught.exception.component, 'sbert')

    def test_hybrid_mode_combines_both_components(self):
        with mock.patch('engine.similarity.get_sbert_engine', return_value=FakeSBERT()):
            result = similarity_engine.compare(
                documents=make_documents(), mode='hybrid', **QUERY
            )

        self.assertEqual(result['engine']['mode'], 'hybrid')
        self.assertFalse(result['engine']['degraded'])
        for item in result['results']:
            scores = item['scores']
            expected = 0.4 * scores['tfidf_score'] + 0.6 * scores['sbert_score']
            self.assertAlmostEqual(scores['total_score'], expected, places=5)
            self.assertIn('tfidf_breakdown', item)
            self.assertIn('sbert_breakdown', item)

    def test_hybrid_degrades_to_lexical_when_sbert_is_unavailable(self):
        """
        Guards the "without crashing the system" requirement.

        Hybrid is the default, so an install without sentence-transformers must
        still return usable results -- and say that it did so.
        """
        def explode():
            raise ComponentUnavailableError('sbert', 'not installed in this test')

        with mock.patch(
            'engine.similarity.get_sbert_engine', side_effect=explode
        ):
            result = similarity_engine.compare(
                documents=make_documents(), mode='hybrid', **QUERY
            )

        engine_meta = result['engine']
        self.assertEqual(engine_meta['requested_mode'], 'hybrid')
        self.assertEqual(engine_meta['mode'], 'tfidf')
        self.assertTrue(engine_meta['degraded'])
        self.assertTrue(result['warnings'])
        self.assertTrue(result['results'])

    @override_settings(SIMILARITY_ENGINE={**BASE_CONFIG, 'ALLOW_DEGRADED': False})
    def test_hybrid_raises_when_degradation_is_disabled(self):
        def explode():
            raise ComponentUnavailableError('sbert', 'not installed in this test')

        with mock.patch(
            'engine.similarity.get_sbert_engine', side_effect=explode
        ):
            with self.assertRaises(ComponentUnavailableError):
                similarity_engine.compare(
                    documents=make_documents(), mode='hybrid', **QUERY
                )


@override_settings(SIMILARITY_ENGINE=BASE_CONFIG)
class VariantSelectionTests(SimpleTestCase):
    """Every variant must be selectable through the orchestrator."""

    def test_each_variant_runs_and_is_reported(self):
        for variant in ('raw', 'logarithmic', 'augmented'):
            result = similarity_engine.compare(
                documents=make_documents(), mode='tfidf', variant=variant, **QUERY
            )
            self.assertEqual(result['engine']['tfidf_variant'], variant)
            self.assertEqual(
                result['results'][0]['tfidf_breakdown']['variant']['name'], variant
            )

    def test_settings_variant_is_honoured_without_an_override(self):
        with override_settings(
            SIMILARITY_ENGINE={**BASE_CONFIG, 'TFIDF_VARIANT': 'augmented'}
        ):
            result = similarity_engine.compare(
                documents=make_documents(), mode='tfidf', **QUERY
            )
        self.assertEqual(result['engine']['tfidf_variant'], 'augmented')

    def test_settings_are_reread_per_call(self):
        """
        Guards audit finding A8.

        The old engine captured its configuration in ``__init__`` on a
        module-level singleton, so a settings change had no effect.
        """
        with override_settings(
            SIMILARITY_ENGINE={**BASE_CONFIG, 'TFIDF_VARIANT': 'raw'}
        ):
            first = similarity_engine.compare(
                documents=make_documents(), mode='tfidf', **QUERY
            )
        with override_settings(
            SIMILARITY_ENGINE={**BASE_CONFIG, 'TFIDF_VARIANT': 'logarithmic'}
        ):
            second = similarity_engine.compare(
                documents=make_documents(), mode='tfidf', **QUERY
            )
        self.assertEqual(first['engine']['tfidf_variant'], 'raw')
        self.assertEqual(second['engine']['tfidf_variant'], 'logarithmic')

    def test_top_k_is_respected(self):
        result = similarity_engine.compare(
            documents=make_documents(), mode='tfidf', top_k=2, **QUERY
        )
        self.assertEqual(len(result['results']), 2)

    def test_top_k_larger_than_the_corpus_is_safe(self):
        result = similarity_engine.compare(
            documents=make_documents(), mode='tfidf', top_k=50, **QUERY
        )
        self.assertEqual(len(result['results']), 3)

    def test_results_are_ranked_in_descending_order(self):
        result = similarity_engine.compare(
            documents=make_documents(), mode='tfidf', top_k=3, **QUERY
        )
        scores = [item['scores']['total_score'] for item in result['results']]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(
            [item['rank'] for item in result['results']], [1, 2, 3]
        )


@override_settings(SIMILARITY_ENGINE=BASE_CONFIG)
class ErrorHandlingTests(SimpleTestCase):
    """Bad input and bad configuration produce typed errors."""

    def test_empty_corpus_raises_a_400_error(self):
        with self.assertRaises(EmptyCorpusError) as caught:
            similarity_engine.compare(documents=[], **QUERY)
        self.assertEqual(caught.exception.status_code, 400)

    def test_query_of_only_stop_words_raises(self):
        with self.assertRaises(EmptyQueryError):
            similarity_engine.compare(
                documents=make_documents(), mode='tfidf',
                query_title='the and of a in on at', query_background='',
                query_problem='',
            )

    def test_blank_query_raises(self):
        with self.assertRaises(EmptyQueryError):
            similarity_engine.compare(
                documents=make_documents(), mode='tfidf',
                query_title='   ', query_background='', query_problem='',
            )

    def test_unknown_mode_raises_typed_error(self):
        with self.assertRaises(UnknownModeError):
            similarity_engine.compare(
                documents=make_documents(), mode='quantum', **QUERY
            )

    def test_unknown_variant_raises_typed_error(self):
        with self.assertRaises(UnknownVariantError):
            similarity_engine.compare(
                documents=make_documents(), variant='logarthmic', **QUERY
            )

    def test_documents_missing_tokens_are_preprocessed_on_demand(self):
        """A record that was never indexed must still be scored, not skipped."""
        documents = make_documents()
        self.assertIsNone(documents[0].tokens)
        result = similarity_engine.compare(
            documents=documents, mode='tfidf', **QUERY
        )
        self.assertEqual(result['total_documents_compared'], 3)
        self.assertIsNotNone(documents[0].tokens)


class ConfigurationTests(SimpleTestCase):
    """Configuration resolution and validation."""

    def test_defaults_are_hybrid_and_raw(self):
        with override_settings(SIMILARITY_ENGINE={}):
            cfg = engine_config.resolve()
        self.assertEqual(cfg.mode, 'hybrid')
        self.assertEqual(cfg.variant, 'raw')
        self.assertEqual((cfg.alpha, cfg.beta), (0.4, 0.6))

    def test_weights_must_sum_to_one(self):
        with override_settings(
            SIMILARITY_ENGINE={'WEIGHTS': {'tfidf': 0.5, 'sbert': 0.6}}
        ):
            with self.assertRaises(EngineConfigurationError):
                engine_config.resolve()

    def test_negative_weights_are_rejected(self):
        with override_settings(
            SIMILARITY_ENGINE={'WEIGHTS': {'tfidf': -0.2, 'sbert': 1.2}}
        ):
            with self.assertRaises(EngineConfigurationError):
                engine_config.resolve()

    def test_single_component_modes_force_their_weights(self):
        """A lexical-only score must not be scaled by the hybrid alpha."""
        with override_settings(SIMILARITY_ENGINE={**BASE_CONFIG, 'MODE': 'tfidf'}):
            cfg = engine_config.resolve()
            self.assertEqual((cfg.alpha, cfg.beta), (1.0, 0.0))
        with override_settings(SIMILARITY_ENGINE={**BASE_CONFIG, 'MODE': 'sbert'}):
            cfg = engine_config.resolve()
            self.assertEqual((cfg.alpha, cfg.beta), (0.0, 1.0))

    def test_top_k_must_be_positive(self):
        with override_settings(SIMILARITY_ENGINE={'TOP_K': 0}):
            with self.assertRaises(EngineConfigurationError):
                engine_config.resolve()

    def test_system_check_reports_invalid_configuration(self):
        with override_settings(SIMILARITY_ENGINE={'MODE': 'hybird'}):
            errors = engine_config.check_engine_settings(None)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].id, 'engine.E001')
        self.assertIn('hybrid', errors[0].hint)

    def test_system_check_passes_for_valid_configuration(self):
        with override_settings(SIMILARITY_ENGINE=BASE_CONFIG):
            self.assertEqual(engine_config.check_engine_settings(None), [])

    def test_formula_reflects_the_mode(self):
        with override_settings(SIMILARITY_ENGINE={**BASE_CONFIG, 'MODE': 'tfidf'}):
            self.assertEqual(
                engine_config.resolve().formula(), 'S(total) = TF-IDF_cosine'
            )
        with override_settings(SIMILARITY_ENGINE=BASE_CONFIG):
            self.assertIn('0.4', engine_config.resolve().formula())

    def test_describe_exposes_the_available_options(self):
        with override_settings(SIMILARITY_ENGINE=BASE_CONFIG):
            described = engine_config.resolve().describe()
        self.assertEqual(
            set(described['available_modes']), {'hybrid', 'tfidf', 'sbert'}
        )
        self.assertEqual(
            set(described['available_variants']),
            {'raw', 'logarithmic', 'augmented'},
        )


class VectorSerialisationTests(SimpleTestCase):
    """Embedding storage must be safe and lossless."""

    def test_round_trip_preserves_values(self):
        original = np.array([0.1, -0.25, 0.5, 0.75], dtype=np.float32)
        restored = SBERTEngine.deserialize_vector(
            SBERTEngine.serialize_vector(original)
        )
        np.testing.assert_allclose(original, restored, rtol=1e-6)

    def test_serialisation_contains_no_pickle_markers(self):
        """
        Guards audit finding C1.

        Stored embeddings must be inert bytes, so loading a row can never execute
        code.
        """
        blob = SBERTEngine.serialize_vector(
            np.array([1.0, 2.0, 3.0], dtype=np.float32)
        )
        self.assertNotIn(b'numpy', blob)
        self.assertNotIn(b'__reduce__', blob)
        self.assertEqual(len(blob), 3 * 4)

    def test_corrupt_buffer_raises_value_error(self):
        with self.assertRaises(ValueError):
            SBERTEngine.deserialize_vector(b'\x00\x01\x02')

    def test_cosine_scores_are_clipped_to_unit_range(self):
        engine = FakeSBERT()
        query = np.array([1.0] + [0.0] * 25, dtype=np.float32)
        docs = np.array([
            [1.0] + [0.0] * 25,
            [-1.0] + [0.0] * 25,
        ], dtype=np.float32)
        scores = engine.cosine_scores(query, docs)
        self.assertAlmostEqual(float(scores[0]), 1.0, places=6)
        self.assertAlmostEqual(float(scores[1]), 0.0, places=6)

    def test_empty_document_matrix_is_handled(self):
        engine = FakeSBERT()
        scores = engine.cosine_scores(
            np.zeros(26, dtype=np.float32), np.zeros((0, 26), dtype=np.float32)
        )
        self.assertEqual(scores.shape, (0,))


class AvailabilityProbeTests(SimpleTestCase):
    """
    Reporting whether SBERT is available must stay cheap.

    Every screen requests the engine-configuration endpoint on arrival, and the
    obvious implementation of the probe -- attempt a load and see whether it
    works -- took roughly thirty seconds on a cold process, because importing
    sentence-transformers pulls in PyTorch. That stalled the entire interface
    behind a model nobody had asked to use.
    """

    def test_probe_does_not_import_sentence_transformers(self):
        """
        The probe must locate the package, not execute it.

        Asserted by watching the import machinery: a call to __import__ for
        sentence_transformers would mean the expensive path is back.
        """
        import builtins

        engine = SBERTEngine(model_name='test-model')
        imported = []
        real_import = builtins.__import__

        def watched(name, *args, **kwargs):
            if name.split('.')[0] in ('sentence_transformers', 'torch', 'transformers'):
                imported.append(name)
            return real_import(name, *args, **kwargs)

        with mock.patch.object(builtins, '__import__', watched):
            engine.availability()

        self.assertEqual(
            imported, [],
            f'the availability probe imported {imported}; it must only locate '
            'the package, because importing it costs tens of seconds',
        )

    def test_probe_does_not_load_the_model(self):
        engine = SBERTEngine(model_name='test-model')
        with mock.patch.object(
            engine, '_get_model', side_effect=AssertionError('model was loaded')
        ):
            result = engine.availability()
        self.assertIn('available', result)
        self.assertFalse(result['loaded'])

    def test_probe_reports_a_missing_package_without_raising(self):
        engine = SBERTEngine(model_name='test-model')
        with mock.patch('importlib.util.find_spec', return_value=None):
            result = engine.availability()
        self.assertFalse(result['available'])
        self.assertIn('not installed', result['reason'])

    def test_probe_result_is_cached(self):
        """The filesystem is checked once, not on every configuration request."""
        engine = SBERTEngine(model_name='test-model')
        with mock.patch('importlib.util.find_spec', return_value=object()) as spec:
            engine.availability()
            engine.availability()
            engine.availability()
        self.assertEqual(spec.call_count, 1)

    def test_a_loaded_model_reports_itself_as_loaded(self):
        engine = SBERTEngine(model_name='test-model')
        engine._model = object()
        result = engine.availability()
        self.assertTrue(result['available'])
        self.assertTrue(result['loaded'])


class ScoreInterpretationTests(SimpleTestCase):
    """
    Score bands give the percentage a bounded meaning.

    Without them the number invites the worst misreading of this system: that
    62% means "62% plagiarised".
    """

    def test_bands_map_to_the_documented_thresholds(self):
        self.assertEqual(interpret_score(0.95)['band'], 'very-high')
        self.assertEqual(interpret_score(0.80)['band'], 'very-high')
        self.assertEqual(interpret_score(0.70)['band'], 'high')
        self.assertEqual(interpret_score(0.50)['band'], 'moderate')
        self.assertEqual(interpret_score(0.30)['band'], 'low')
        self.assertEqual(interpret_score(0.10)['band'], 'minimal')
        self.assertEqual(interpret_score(0.0)['band'], 'minimal')

    def test_every_band_carries_guidance(self):
        for score in (0.9, 0.7, 0.5, 0.3, 0.05):
            interpretation = interpret_score(score)
            self.assertTrue(interpretation['label'])
            self.assertTrue(interpretation['guidance'])

    def test_results_include_an_interpretation(self):
        with override_settings(SIMILARITY_ENGINE=BASE_CONFIG):
            result = similarity_engine.compare(
                documents=make_documents(), mode='tfidf', **QUERY
            )
        for item in result['results']:
            self.assertIn('interpretation', item['scores'])


@override_settings(SIMILARITY_ENGINE=BASE_CONFIG)
class WeightingTests(SimpleTestCase):
    """``S_total = alpha x TF-IDF + beta x SBERT`` with weights supplied at run time."""

    def test_hybrid_score_is_the_weighted_sum(self):
        from engine.similarity import hybrid_score  # noqa: PLC0415

        self.assertAlmostEqual(hybrid_score(0.5, 0.8, 0.4, 0.6), 0.4 * 0.5 + 0.6 * 0.8)
        np.testing.assert_allclose(
            hybrid_score(np.array([0.2, 1.0]), np.array([0.6, 0.0]), 0.5, 0.5),
            [0.4, 0.5],
        )

    def test_single_component_modes_are_the_corner_cases(self):
        from engine.similarity import hybrid_score  # noqa: PLC0415

        self.assertEqual(hybrid_score(0.3, 0.9, 1.0, 0.0), 0.3)
        self.assertEqual(hybrid_score(0.3, 0.9, 0.0, 1.0), 0.9)

    def test_invalid_weights_are_refused(self):
        from engine.errors import EngineConfigurationError  # noqa: PLC0415
        from engine.similarity import hybrid_score  # noqa: PLC0415

        for alpha, beta in ((0.5, 0.6), (-0.1, 1.1), (0.0, 0.0)):
            with self.subTest(alpha=alpha, beta=beta):
                with self.assertRaises(EngineConfigurationError):
                    hybrid_score(0.5, 0.5, alpha, beta)

    def test_resolve_accepts_a_weight_override_in_hybrid_mode(self):
        cfg = engine_config.resolve(mode='hybrid', weights=(0.6, 0.4))
        self.assertEqual((cfg.alpha, cfg.beta), (0.6, 0.4))

    def test_single_component_modes_ignore_a_weight_override(self):
        cfg = engine_config.resolve(mode='tfidf', weights=(0.6, 0.4))
        self.assertEqual((cfg.alpha, cfg.beta), (1.0, 0.0))

    def test_compare_scores_with_the_weights_it_is_given(self):
        with mock.patch('engine.similarity.get_sbert_engine', return_value=FakeSBERT()):
            result = similarity_engine.compare(
                documents=make_documents(), mode='hybrid', weights=(0.6, 0.4), **QUERY
            )
        self.assertEqual(result['engine']['weights'], {'tfidf': 0.6, 'sbert': 0.4})
        for item in result['results']:
            scores = item['scores']
            self.assertAlmostEqual(
                scores['total_score'],
                round(0.6 * scores['tfidf_score'] + 0.4 * scores['sbert_score'], 6),
                places=5,
            )

    def test_component_scores_cover_every_document(self):
        documents = make_documents()
        with mock.patch('engine.similarity.get_sbert_engine', return_value=FakeSBERT()):
            components = similarity_engine.component_scores(documents=documents, **QUERY)
        self.assertEqual(components['tfidf'].shape, (len(documents),))
        self.assertEqual(components['sbert'].shape, (len(documents),))

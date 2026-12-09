"""Tests for the preprocessing pipeline."""

from __future__ import annotations

from django.test import SimpleTestCase

from engine.preprocessor import TextPreprocessor, preprocessor
from engine.stopwords import (
    PROTECTED_CANONICAL,
    PROTECTED_TERMS,
    canonical_protected,
)


class TokenisationTests(SimpleTestCase):
    """Token extraction and normalisation."""

    def test_output_is_lowercased(self):
        tokens = preprocessor.tokens_for('Neural Networks And DEEP Learning')
        self.assertEqual(tokens, [t.lower() for t in tokens])

    def test_bare_numerals_are_discarded(self):
        """A figure such as 96.8% says nothing about what a study is about."""
        tokens = preprocessor.tokens_for(
            'The model achieved 96.8% accuracy across 2340 samples in 2024.'
        )
        self.assertFalse(
            any(any(ch.isdigit() for ch in token) for token in tokens),
            f'numerals survived: {tokens}',
        )
        self.assertIn('accuracy', tokens)

    def test_punctuation_is_discarded(self):
        tokens = preprocessor.tokens_for('Detection, recognition; and prediction.')
        self.assertNotIn(',', tokens)
        self.assertNotIn(';', tokens)
        self.assertNotIn('.', tokens)

    def test_stop_words_are_removed(self):
        tokens = preprocessor.tokens_for(
            'This is the study of a neural network in the college'
        )
        for stop in ('this', 'is', 'the', 'of', 'a', 'in'):
            self.assertNotIn(stop, tokens)

    def test_academic_register_is_removed(self):
        """Vocabulary present in every abstract carries no signal."""
        tokens = preprocessor.tokens_for(
            'This paper proposes a method and presents results using an approach'
        )
        for word in ('paper', 'propose', 'method', 'result', 'approach'):
            self.assertNotIn(word, tokens)

    def test_empty_input_is_handled(self):
        for value in ('', '   ', '\n'):
            result = preprocessor.preprocess(value)
            self.assertEqual(result.tokens, [])
            self.assertEqual(result.processed_text, '')


class ProtectedTermTests(SimpleTestCase):
    """Domain terminology must survive, and still match across inflections."""

    def test_hyphenated_domain_term_survives_as_one_token(self):
        """
        Guards audit finding A5.

        ``tf-idf`` is in the protected set, but the old pipeline re-ran spaCy over
        a rejoined string, which split it into ``tf``, ``-``, ``idf`` -- so the
        protection could never fire.
        """
        tokens = preprocessor.tokens_for('Comparing TF-IDF against SBERT embeddings')
        self.assertIn('tf-idf', tokens)
        self.assertNotIn('idf', tokens)

    def test_domain_terms_are_not_removed_as_stop_words(self):
        """``data`` and ``system`` are on spaCy's stop list but matter here."""
        tokens = preprocessor.tokens_for('A data system for image processing')
        self.assertIn('data', tokens)
        self.assertIn('system', tokens)

    def test_plural_and_singular_protected_terms_match(self):
        """
        Protection must not block the plural fold.

        Otherwise a proposal saying "neural networks" would share no lexical
        token with an archived study saying "neural network".
        """
        plural = set(preprocessor.tokens_for(
            'Convolutional neural networks detect systems and sensors via queries'
        ))
        singular = set(preprocessor.tokens_for(
            'A convolutional neural network detects a system and a sensor via a query'
        ))
        for term in ('network', 'system', 'sensor', 'query'):
            self.assertIn(term, plural)
            self.assertIn(term, singular)

    def test_canonical_fold_only_targets_known_terms(self):
        """The fold can never invent a word outside the protected set."""
        for inflected, canonical in PROTECTED_CANONICAL.items():
            self.assertIn(inflected, PROTECTED_TERMS)
            self.assertIn(canonical, PROTECTED_TERMS)

    def test_unprotected_terms_pass_through_unchanged(self):
        self.assertEqual(canonical_protected('photosynthesis'), 'photosynthesis')


class LemmatisationTests(SimpleTestCase):
    """Lemmatisation and its reported change log."""

    def test_inflected_forms_are_reduced(self):
        tokens = preprocessor.tokens_for('detecting detected detects')
        self.assertEqual(set(tokens), {'detect'})

    def test_change_log_pairs_are_aligned(self):
        """
        Guards audit finding A5.

        The old code zipped two separately-derived lists whose lengths could
        differ, producing nonsense pairs such as ``{'neural' -> '-'}``.
        """
        result = preprocessor.preprocess(
            'The networks detected masks and classified images', return_steps=True
        )
        step = next(s for s in result.steps if s['name'] == 'Lemmatisation')
        for change in step['changes']:
            self.assertNotEqual(change['original'], change['lemmatized'])
            self.assertTrue(change['original'])
            self.assertTrue(change['lemmatized'])
            # A lemma is a word, never stray punctuation.
            self.assertTrue(
                any(ch.isalnum() for ch in change['lemmatized']),
                f'implausible lemma: {change}',
            )

    def test_every_step_is_reported_in_order(self):
        result = preprocessor.preprocess(
            'This study detects neural networks.', return_steps=True
        )
        names = [step['name'] for step in result.steps]
        self.assertEqual(names, [
            'Text segmentation',
            'Tokenisation and normalisation',
            'Stop-word removal',
            'Lemmatisation',
        ])

    def test_steps_are_omitted_unless_requested(self):
        """Archived documents must not pay for a display record."""
        self.assertEqual(preprocessor.preprocess('A neural network study').steps, [])


class SegmentationTests(SimpleTestCase):
    def test_sentences_are_split(self):
        segments = preprocessor.segment(
            'First sentence here. Second sentence follows! Third one?'
        )
        self.assertEqual(len(segments), 3)

    def test_decimal_points_do_not_split(self):
        segments = preprocessor.segment('Accuracy reached 96.8 percent overall.')
        self.assertEqual(len(segments), 1)


class FallbackBackendTests(SimpleTestCase):
    """
    The pipeline must work without spaCy.

    A missing language model degrades lemmatisation quality; it must not take the
    application down.
    """

    def _forced_fallback(self):
        instance = TextPreprocessor(model_name='definitely-not-a-real-model')
        instance.warm_up()
        return instance

    def test_fallback_backend_is_selected_when_the_model_is_missing(self):
        instance = self._forced_fallback()
        self.assertEqual(instance.backend, TextPreprocessor.BACKEND_FALLBACK)

    def test_fallback_still_produces_usable_tokens(self):
        instance = self._forced_fallback()
        tokens = instance.tokens_for(
            'Convolutional neural networks for detecting masks on campus'
        )
        self.assertIn('neural', tokens)
        self.assertIn('network', tokens)
        self.assertNotIn('for', tokens)
        self.assertNotIn('on', tokens)

    def test_fallback_reports_itself_in_the_result(self):
        instance = self._forced_fallback()
        result = instance.preprocess('A neural network study', return_steps=True)
        self.assertEqual(result.backend, TextPreprocessor.BACKEND_FALLBACK)
        step = next(s for s in result.steps if s['name'] == 'Lemmatisation')
        self.assertIn('fallback', step['tool'])

    def test_fallback_preserves_hyphenated_domain_terms(self):
        instance = self._forced_fallback()
        self.assertIn('tf-idf', instance.tokens_for('Using TF-IDF for retrieval'))

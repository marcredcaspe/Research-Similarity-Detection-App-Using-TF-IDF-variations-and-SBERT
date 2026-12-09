"""
Tests for the three TF-IDF variants.

The term-frequency formulas are checked against values computed by hand, not
against the implementation's own output, so a change in the weighting is caught
rather than absorbed.
"""

from __future__ import annotations

import math

import numpy as np
from django.test import SimpleTestCase

from engine.errors import UnknownVariantError
from engine.tfidf import VARIANT_REGISTRY, available_variants, get_variant
from engine.tfidf.augmented import AugmentedTFIDF
from engine.tfidf.logarithmic import LogarithmicTFIDF
from engine.tfidf.raw import RawTFIDF

#: A small corpus with deliberate term repetition, so the variants diverge.
CORPUS = [
    ['neural', 'network', 'network', 'network', 'image', 'classification'],
    ['iot', 'sensor', 'arduino', 'network'],
    ['neural', 'network', 'text', 'classification', 'sentiment'],
    ['blockchain', 'ledger', 'smart', 'contract'],
]


class TermFrequencyFormulaTests(SimpleTestCase):
    """Each variant's TF against hand-computed values."""

    COUNTS = np.array([1.0, 2.0, 5.0, 10.0])
    DOC_LENGTH = 18
    MAX_COUNT = 10

    def _tf(self, variant):
        return variant.term_frequency(
            self.COUNTS.copy(), doc_length=self.DOC_LENGTH, max_count=self.MAX_COUNT
        )

    def test_raw_returns_counts_unchanged(self):
        """TF = f(t,d)."""
        np.testing.assert_allclose(self._tf(RawTFIDF()), [1.0, 2.0, 5.0, 10.0])

    def test_raw_does_not_divide_by_document_length(self):
        """
        Guards audit finding A3.

        The old breakdown displayed TF = count/total while the vectorizer scored
        with raw counts, so the numbers on screen did not multiply out. If raw TF
        ever starts normalising by length, this fails.
        """
        tf = self._tf(RawTFIDF())
        self.assertEqual(tf[0], 1.0)
        self.assertNotAlmostEqual(tf[0], 1.0 / self.DOC_LENGTH)

    def test_logarithmic_is_one_plus_natural_log(self):
        """TF = 1 + ln(f)."""
        np.testing.assert_allclose(
            self._tf(LogarithmicTFIDF()),
            [1.0, 1 + math.log(2), 1 + math.log(5), 1 + math.log(10)],
        )

    def test_logarithmic_maps_single_occurrence_to_one(self):
        """ln(1) = 0, so a term appearing once weighs exactly 1."""
        tf = LogarithmicTFIDF().term_frequency(
            np.array([1.0]), doc_length=1, max_count=1
        )
        self.assertAlmostEqual(float(tf[0]), 1.0)

    def test_logarithmic_tolerates_zero(self):
        """A zero count yields 0, not -inf, if called directly."""
        tf = LogarithmicTFIDF().term_frequency(
            np.array([0.0, 4.0]), doc_length=4, max_count=4
        )
        self.assertEqual(float(tf[0]), 0.0)
        self.assertTrue(np.isfinite(tf).all())

    def test_augmented_is_half_plus_half_normalised(self):
        """TF = 0.5 + 0.5 * f / max_f."""
        np.testing.assert_allclose(
            self._tf(AugmentedTFIDF()), [0.55, 0.60, 0.75, 1.00]
        )

    def test_augmented_bounds_every_present_term(self):
        """Every present term lands in [0.5, 1.0], the most frequent at 1.0."""
        tf = self._tf(AugmentedTFIDF())
        self.assertTrue(np.all(tf >= 0.5))
        self.assertTrue(np.all(tf <= 1.0))
        self.assertAlmostEqual(float(tf.max()), 1.0)

    def test_augmented_is_independent_of_document_length(self):
        """
        Doubling every count leaves augmented TF unchanged.

        This is the property that makes augmented TF suited to comparing a short
        title against a long abstract.
        """
        single = AugmentedTFIDF().term_frequency(
            np.array([1.0, 2.0]), doc_length=3, max_count=2
        )
        doubled = AugmentedTFIDF().term_frequency(
            np.array([2.0, 4.0]), doc_length=6, max_count=4
        )
        np.testing.assert_allclose(single, doubled)

    def test_variants_disagree_on_repeated_terms(self):
        """The three schemes are genuinely different, not aliases."""
        raw = self._tf(RawTFIDF())
        log = self._tf(LogarithmicTFIDF())
        aug = self._tf(AugmentedTFIDF())
        self.assertFalse(np.allclose(raw, log))
        self.assertFalse(np.allclose(raw, aug))
        self.assertFalse(np.allclose(log, aug))


class IdfTests(SimpleTestCase):
    """The smoothed IDF shared by every variant."""

    def test_smoothed_idf_matches_the_documented_formula(self):
        """IDF(t) = ln((N + 1) / (df(t) + 1)) + 1."""
        index = RawTFIDF().fit(CORPUS)
        n = len(CORPUS)

        # 'network' appears in 3 of the 4 documents.
        idf_network = index.idf[index.vocabulary['network']]
        self.assertAlmostEqual(
            float(idf_network), math.log((n + 1) / (3 + 1)) + 1, places=10
        )

        # 'ledger' appears in exactly 1.
        idf_ledger = index.idf[index.vocabulary['ledger']]
        self.assertAlmostEqual(
            float(idf_ledger), math.log((n + 1) / (1 + 1)) + 1, places=10
        )

    def test_rarer_terms_receive_higher_idf(self):
        index = RawTFIDF().fit(CORPUS)
        common = index.idf[index.vocabulary['network']]
        rare = index.idf[index.vocabulary['ledger']]
        self.assertGreater(rare, common)

    def test_idf_is_shared_across_variants(self):
        """Only TF differs; IDF must be identical."""
        indexes = [get_variant(name).fit(CORPUS) for name in VARIANT_REGISTRY]
        reference = indexes[0]
        for index in indexes[1:]:
            self.assertEqual(index.vocabulary, reference.vocabulary)
            np.testing.assert_allclose(index.idf, reference.idf)


class CosineSimilarityTests(SimpleTestCase):
    """Properties the cosine must satisfy under every variant."""

    def test_self_similarity_is_exactly_one(self):
        """A document compared against itself must score 1.0."""
        for name in VARIANT_REGISTRY:
            index = get_variant(name).fit(CORPUS)
            for position, tokens in enumerate(CORPUS):
                vector, _ = index.transform(tokens)
                score = index.cosine_scores(vector)[position]
                self.assertAlmostEqual(
                    float(score), 1.0, places=9,
                    msg=f'{name} scored {score} for document {position} '
                        'against itself',
                )

    def test_scores_stay_within_zero_and_one(self):
        for name in VARIANT_REGISTRY:
            index = get_variant(name).fit(CORPUS)
            vector, _ = index.transform(['neural', 'network', 'classification'])
            scores = index.cosine_scores(vector)
            self.assertTrue(np.all(scores >= 0.0))
            self.assertTrue(np.all(scores <= 1.0))

    def test_disjoint_document_scores_zero(self):
        """No shared vocabulary means no similarity."""
        for name in VARIANT_REGISTRY:
            index = get_variant(name).fit(CORPUS)
            vector, _ = index.transform(['blockchain', 'ledger'])
            # Document 1 is the IoT study; it shares nothing with blockchain.
            self.assertAlmostEqual(float(index.cosine_scores(vector)[1]), 0.0)

    def test_out_of_vocabulary_query_scores_zero_without_raising(self):
        """
        A query of entirely unseen terms yields zeros.

        An unseen term has no defined IDF, so it is dropped rather than assigned
        one -- inventing a value would let a single unknown word dominate.
        """
        for name in VARIANT_REGISTRY:
            index = get_variant(name).fit(CORPUS)
            vector, _ = index.transform(['quantum', 'annealing', 'qubit'])
            np.testing.assert_allclose(index.cosine_scores(vector), 0.0)

    def test_empty_query_scores_zero_without_raising(self):
        for name in VARIANT_REGISTRY:
            index = get_variant(name).fit(CORPUS)
            vector, _ = index.transform([])
            np.testing.assert_allclose(index.cosine_scores(vector), 0.0)

    def test_empty_corpus_is_handled(self):
        index = RawTFIDF().fit([])
        vector, _ = index.transform(['neural'])
        self.assertEqual(index.cosine_scores(vector).shape, (0,))

    def test_document_of_only_unique_terms_is_normalised(self):
        """A single-document corpus still yields a unit vector."""
        index = RawTFIDF().fit([['alpha', 'beta']])
        vector, _ = index.transform(['alpha', 'beta'])
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=9)


class ScikitLearnAgreementTests(SimpleTestCase):
    """
    The engine's weights against scikit-learn's own TfidfVectorizer.

    Two of the three variants have a direct TfidfVectorizer equivalent, so the
    shared IDF and L2 stages are checked against an independent implementation
    rather than only against hand-computed values.
    """

    def _reference(self, **options):
        from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: PLC0415
        vectorizer = TfidfVectorizer(analyzer=lambda tokens: tokens, **options)
        return vectorizer.fit_transform(CORPUS).toarray(), vectorizer

    def test_raw_matches_tfidfvectorizer_defaults(self):
        expected, vectorizer = self._reference()
        index = RawTFIDF().fit(CORPUS)
        self.assertEqual(list(index.terms), list(vectorizer.get_feature_names_out()))
        np.testing.assert_allclose(index.matrix.toarray(), expected, atol=1e-12)

    def test_logarithmic_matches_sublinear_tf(self):
        expected, _ = self._reference(sublinear_tf=True)
        index = LogarithmicTFIDF().fit(CORPUS)
        np.testing.assert_allclose(index.matrix.toarray(), expected, atol=1e-12)

    def test_weight_matrix_is_sparse(self):
        """Only present terms are stored; the index is never densified."""
        from scipy import sparse  # noqa: PLC0415
        index = AugmentedTFIDF().fit(CORPUS)
        self.assertTrue(sparse.issparse(index.matrix))
        self.assertEqual(index.matrix.nnz, sum(len(set(doc)) for doc in CORPUS))


class BreakdownReconciliationTests(SimpleTestCase):
    """
    The step-by-step breakdown must reconcile with the reported score.

    This is the direct regression test for audit finding A3: the previous engine
    displayed a TF definition that did not match the one it scored with, so the
    arithmetic on screen could not be verified by hand.
    """

    def test_term_contributions_sum_to_the_cosine(self):
        for name in VARIANT_REGISTRY:
            index = get_variant(name).fit(CORPUS)
            query = ['neural', 'network', 'classification']
            vector, counts = index.transform(query)
            explanation = index.explain(0, vector, counts, len(query), top_terms=50)

            reported = explanation['cosine_similarity']['cosine_score']
            summed = sum(
                term['query_weight_normalized'] * term['doc_weight_normalized']
                for term in explanation['tfidf_weights']['terms']
            )
            self.assertAlmostEqual(
                summed, reported, places=5,
                msg=f'{name}: shown terms sum to {summed}, '
                    f'reported cosine is {reported}',
            )

    def test_displayed_tf_times_idf_is_consistent(self):
        """
        The displayed TF must be the variant's own TF.

        Checked by recomputing TF x IDF from the displayed values and confirming
        the *ratio* to the displayed normalised weight is the same for every
        term -- that constant is the L2 norm, so a single shared factor proves the
        displayed TF and IDF are the ones that produced the weights.
        """
        for name in VARIANT_REGISTRY:
            index = get_variant(name).fit(CORPUS)
            query = ['neural', 'network', 'network', 'classification']
            vector, counts = index.transform(query)
            explanation = index.explain(0, vector, counts, len(query), top_terms=50)

            ratios = [
                (term['query_tf'] * term['idf']) / term['query_weight_normalized']
                for term in explanation['tfidf_weights']['terms']
                if term['query_weight_normalized'] > 0
            ]
            self.assertGreater(len(ratios), 1, f'{name}: too few terms to check')
            for ratio in ratios[1:]:
                # Compared relatively, not absolutely. The displayed values are
                # rounded to 6 decimal places for presentation, so dividing by
                # one carries up to ~5e-7 of relative error -- which an absolute
                # tolerance would flag as a mismatch in the mathematics when it
                # is only the rounding used to print it.
                self.assertAlmostEqual(
                    ratio / ratios[0], 1.0, places=4,
                    msg=f'{name}: TF x IDF is inconsistent with the reported '
                        'weight across terms',
                )

    def test_breakdown_reports_the_variant_that_produced_it(self):
        for name, cls in VARIANT_REGISTRY.items():
            index = get_variant(name).fit(CORPUS)
            vector, counts = index.transform(['neural', 'network'])
            explanation = index.explain(0, vector, counts, 2)
            self.assertEqual(explanation['variant']['name'], name)
            self.assertEqual(explanation['variant']['tf_formula'], cls.tf_formula)

    def test_document_frequency_in_breakdown_is_accurate(self):
        index = RawTFIDF().fit(CORPUS)
        vector, counts = index.transform(['neural', 'network'])
        explanation = index.explain(0, vector, counts, 2)
        frequencies = {
            term['term']: term['document_frequency']
            for term in explanation['inverse_document_frequency']['terms']
        }
        self.assertEqual(frequencies['network'], 3)
        self.assertEqual(frequencies['neural'], 2)


class RegistryTests(SimpleTestCase):
    """Variant lookup must fail loudly and usefully."""

    def test_all_three_variants_are_registered(self):
        self.assertEqual(
            set(VARIANT_REGISTRY), {'raw', 'logarithmic', 'augmented'}
        )

    def test_lookup_returns_the_right_class(self):
        self.assertIsInstance(get_variant('raw'), RawTFIDF)
        self.assertIsInstance(get_variant('logarithmic'), LogarithmicTFIDF)
        self.assertIsInstance(get_variant('augmented'), AugmentedTFIDF)

    def test_aliases_and_casing_resolve(self):
        self.assertIsInstance(get_variant('LOG'), LogarithmicTFIDF)
        self.assertIsInstance(get_variant('  Sublinear  '), LogarithmicTFIDF)
        self.assertIsInstance(get_variant('natural'), RawTFIDF)
        self.assertIsInstance(get_variant('logarithmic-tf'), LogarithmicTFIDF)

    def test_unknown_variant_raises_typed_error_listing_valid_names(self):
        with self.assertRaises(UnknownVariantError) as caught:
            get_variant('logarthmic')
        message = str(caught.exception)
        self.assertIn('logarthmic', message)
        for name in ('raw', 'logarithmic', 'augmented'):
            self.assertIn(name, message)

    def test_variants_are_stateless_and_reusable(self):
        """
        The same instance must serve repeated fits without carrying state.

        The old engine held one mutable fitted TfidfVectorizer on a module-level
        singleton and refit it -- sometimes on a single document -- corrupting any
        concurrent comparison (audit A2).
        """
        variant = get_variant('raw')
        first = variant.fit(CORPUS)
        variant.fit([['completely', 'different', 'corpus']])
        # The first index must be unaffected by the later fit.
        vector, _ = first.transform(CORPUS[0])
        self.assertAlmostEqual(float(first.cosine_scores(vector)[0]), 1.0, places=9)

    def test_metadata_is_complete_for_every_variant(self):
        for described in available_variants():
            for field in ('name', 'label', 'tf_formula', 'idf_formula', 'rationale'):
                self.assertTrue(
                    described.get(field), f'{described.get("name")}: {field} is empty'
                )

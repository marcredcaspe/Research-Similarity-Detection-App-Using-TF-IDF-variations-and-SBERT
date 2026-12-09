"""
Tests for research field classification.

The classifier drives the trend statistics, so what matters is that it separates
subject matter reliably, keeps its two axes independent, and refuses to guess
when the evidence is weak.
"""

from __future__ import annotations

from django.test import SimpleTestCase, override_settings

from engine.classifier import FieldClassifier, field_classifier
from engine.similarity import Document
from engine.taxonomy import (
    AXIS_DOMAIN,
    AXIS_TECHNIQUE,
    DOMAIN_FIELDS,
    TECHNIQUE_FIELDS,
    UNCLASSIFIED,
    accent_for,
    describe_taxonomy,
    entries_for,
    label_for,
)

ENGINE = {
    'MODE': 'tfidf',
    'TFIDF_VARIANT': 'raw',
    'WEIGHTS': {'tfidf': 0.4, 'sbert': 0.6},
    'TOP_K': 5,
    'SBERT_MODEL': 'test-model',
    'ALLOW_DEGRADED': True,
    'MAX_INPUT_CHARS': 10000,
}

#: A corpus spanning several domains and techniques. Classification is
#: corpus-relative, so a realistic spread is needed for IDF to mean anything.
CORPUS = [
    (1, 'Rice Leaf Disease Classification Using Convolutional Neural Networks',
     'A convolutional neural network classifies rice leaf disease from field '
     'images captured by farmers, supporting crop protection decisions on '
     'smallholder farms during the planting season.'),
    (2, 'Smart Irrigation Scheduling Using IoT Soil Moisture Sensors',
     'Arduino microcontrollers read soil moisture sensors across vegetable '
     'plots and schedule irrigation, sending alerts to farmers through a '
     'mobile dashboard.'),
    (3, 'Crop Yield Forecasting for Corn Farms Using Gradient Boosting',
     'Gradient boosting regression forecasts corn crop yield from soil '
     'nutrient records, rainfall and fertilizer application history collected '
     'from cooperating farms.'),
    (4, 'Diabetic Retinopathy Screening Using Deep Learning Fundus Images',
     'A deep learning model screens fundus images for diabetic retinopathy so '
     'physicians in rural clinics can refer patients for treatment earlier.'),
    (5, 'Telemedicine Appointment and Patient Triage System for Rural Clinics',
     'A web based platform lets rural health clinics register patients, book '
     'consultation appointments and triage cases for referral to a hospital '
     'physician.'),
    (6, 'Predicting Hospital Readmission Risk from Patient Discharge Records',
     'Logistic regression and random forest models predict hospital '
     'readmission risk for patients using discharge diagnosis records and '
     'medication history.'),
    (7, 'Learning Management System with Adaptive Content Recommendation',
     'A learning management system recommends course modules to students '
     'using collaborative filtering over quiz performance and lecture '
     'material access by enrolled learners.'),
    (8, 'Predictive Analytics for Student Academic Performance',
     'Decision tree models forecast student academic performance from '
     'prerequisite grades and classroom attendance, producing early warnings '
     'for faculty advisers at the university.'),
    (9, 'Phishing Website Detection Using Ensemble Machine Learning',
     'An ensemble of random forest classifiers detects phishing websites from '
     'url structure, certificate features and page content, protecting users '
     'from credential fraud and attack.'),
    (10, 'Network Intrusion Detection Using Recurrent Neural Networks',
     'A recurrent neural network analyses network traffic flow to detect '
     'intrusion attempts and suspicious packet behaviour on the campus '
     'network gateway.'),
    (11, 'Public Transport Arrival Prediction Using GPS Trajectory Data',
     'Bus and jeepney arrival times are predicted from gps trajectory data so '
     'commuters and passengers can plan travel along congested road routes.'),
    (12, 'Sentiment Analysis of Student Course Evaluation Comments',
     'Natural language processing with tokenization, lemmatization and tf-idf '
     'vectorization classifies sentiment in student course evaluation '
     'comments written in filipino and english text.'),
]


def make_documents(rows=None):
    """Build engine documents from the corpus rows."""
    return [
        Document(id=i, title=title, abstract=abstract)
        for i, title, abstract in (rows or CORPUS)
    ]


@override_settings(SIMILARITY_ENGINE=ENGINE)
class TaxonomyTests(SimpleTestCase):
    """Structural guarantees the rest of the system relies on."""

    def test_both_axes_are_populated(self):
        self.assertGreaterEqual(len(DOMAIN_FIELDS), 6)
        self.assertGreaterEqual(len(TECHNIQUE_FIELDS), 6)

    def test_keys_are_unique_within_each_axis(self):
        for axis in (AXIS_DOMAIN, AXIS_TECHNIQUE):
            keys = [entry.key for entry in entries_for(axis)]
            self.assertEqual(len(keys), len(set(keys)), f'{axis} has duplicate keys')

    def test_every_entry_is_fully_described(self):
        for axis in (AXIS_DOMAIN, AXIS_TECHNIQUE):
            for entry in entries_for(axis):
                self.assertTrue(entry.label, f'{entry.key}: no label')
                self.assertTrue(entry.summary, f'{entry.key}: no summary')
                self.assertGreater(
                    len(entry.descriptor.split()), 40,
                    f'{entry.key}: descriptor too short to discriminate',
                )
                self.assertTrue(entry.anchors, f'{entry.key}: no anchors')
                self.assertTrue(entry.accent.startswith('#'))

    def test_unknown_axis_raises(self):
        with self.assertRaises(ValueError):
            entries_for('nonsense')

    def test_labels_and_accents_tolerate_unknown_keys(self):
        self.assertEqual(label_for('', AXIS_DOMAIN), 'Unclassified')
        self.assertEqual(label_for(UNCLASSIFIED, AXIS_DOMAIN), 'Unclassified')
        self.assertTrue(accent_for('does-not-exist', AXIS_DOMAIN).startswith('#'))

    def test_describe_taxonomy_covers_both_axes(self):
        described = describe_taxonomy()
        self.assertIn(AXIS_DOMAIN, described)
        self.assertIn(AXIS_TECHNIQUE, described)
        self.assertEqual(len(described[AXIS_DOMAIN]['fields']), len(DOMAIN_FIELDS))


@override_settings(SIMILARITY_ENGINE=ENGINE)
class ClassificationTests(SimpleTestCase):
    """Subject matter must land in the right field."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # One classification pass shared by the whole class: it is the
        # expensive part, and every test reads the same corpus.
        with override_settings(SIMILARITY_ENGINE=ENGINE):
            cls.documents = make_documents()
            cls.results = field_classifier.classify(
                cls.documents, use_semantic=False
            )
        cls.by_id = {
            doc.id: result for doc, result in zip(cls.documents, cls.results)
        }

    def test_agriculture_studies_are_placed_in_agriculture(self):
        for research_id in (1, 2, 3):
            self.assertEqual(
                self.by_id[research_id].domain.field_key, 'agriculture',
                f'record {research_id} was placed in '
                f'{self.by_id[research_id].domain.field_key}',
            )

    def test_health_studies_are_placed_in_health(self):
        for research_id in (4, 5, 6):
            self.assertEqual(
                self.by_id[research_id].domain.field_key, 'health',
                f'record {research_id} was placed in '
                f'{self.by_id[research_id].domain.field_key}',
            )

    def test_education_studies_are_placed_in_education(self):
        for research_id in (7, 8):
            self.assertEqual(
                self.by_id[research_id].domain.field_key, 'education',
            )

    def test_security_studies_are_placed_in_safety(self):
        for research_id in (9, 10):
            self.assertEqual(self.by_id[research_id].domain.field_key, 'safety')

    def test_transport_study_is_placed_in_transport(self):
        self.assertEqual(self.by_id[11].domain.field_key, 'transport')

    def test_axes_are_independent(self):
        """
        The two axes must classify different things.

        A study can be agriculture-by-domain and vision-by-technique at the same
        time; that separation is the reason the taxonomy has two axes at all. A
        single combined axis loses whichever one it does not pick.
        """
        rice = self.by_id[1]
        self.assertEqual(rice.domain.field_key, 'agriculture')
        self.assertEqual(rice.technique.field_key, 'vision')

    def test_technique_is_detected_independently_of_domain(self):
        # Two different domains, same technique.
        self.assertEqual(self.by_id[2].technique.field_key, 'iot')
        self.assertEqual(self.by_id[12].technique.field_key, 'nlp')

    def test_every_result_carries_a_full_score_distribution(self):
        for result in self.results:
            self.assertEqual(
                len(result.domain.scores), len(DOMAIN_FIELDS),
                'a field is missing from the distribution',
            )
            self.assertAlmostEqual(
                sum(result.domain.scores.values()), 1.0, places=5,
                msg='affinity shares should form a distribution',
            )

    def test_confidence_matches_the_assigned_field(self):
        for result in self.results:
            if result.domain.is_classified:
                self.assertAlmostEqual(
                    result.domain.confidence,
                    result.domain.scores[result.domain.field_key],
                    places=6,
                )

    def test_margin_is_never_negative(self):
        for result in self.results:
            self.assertGreaterEqual(result.domain.margin, 0.0)
            self.assertGreaterEqual(result.technique.margin, 0.0)

    def test_anchors_are_reported_for_an_assignment(self):
        assignment = self.by_id[1].domain
        self.assertTrue(assignment.matched_anchors)
        self.assertIn('rice', assignment.matched_anchors)

    def test_serialisation_is_json_safe(self):
        import json

        json.dumps(self.results[0].as_dict())


@override_settings(SIMILARITY_ENGINE=ENGINE)
class UncertaintyTests(SimpleTestCase):
    """The classifier must decline to guess rather than invent a field."""

    def test_text_with_no_field_vocabulary_is_left_unclassified(self):
        """
        Forcing every study into the nearest bucket would make the trend
        statistics look more authoritative than the evidence supports.

        The text below carries no vocabulary from any descriptor, so it has zero
        affinity everywhere and must come back unclassified rather than landing
        in whichever field happened to score a rounding error highest.
        """
        documents = make_documents() + [
            Document(
                id=99,
                title='Curtains Bottles Ribbons and Pebbles',
                abstract='Curtains bottles ribbons pebbles umbrellas saucers '
                         'and teaspoons arranged upon shelves.',
            )
        ]
        results = field_classifier.classify(documents, use_semantic=False)
        self.assertEqual(results[-1].domain.field_key, UNCLASSIFIED)

    def test_empty_document_list_returns_nothing(self):
        self.assertEqual(field_classifier.classify([]), [])

    def test_document_without_tokens_is_preprocessed_on_demand(self):
        documents = make_documents()
        self.assertTrue(all(doc.tokens is None for doc in documents))
        results = field_classifier.classify(documents, use_semantic=False)
        self.assertEqual(len(results), len(documents))

    def test_classify_one_places_a_new_document_against_a_corpus(self):
        corpus = make_documents()
        query = Document(
            id=-1,
            title='Mobile Application for Monitoring Soil Nutrients on Vegetable Farms',
            abstract='Farmers record soil nutrient readings and fertilizer '
                     'application for each crop plot during the planting season.',
        )
        result = field_classifier.classify_one(query, corpus, use_semantic=False)
        self.assertEqual(result.domain.field_key, 'agriculture')

    def test_classify_one_does_not_duplicate_an_existing_document(self):
        corpus = make_documents()
        result = field_classifier.classify_one(
            corpus[0], corpus, use_semantic=False
        )
        self.assertEqual(result.domain.field_key, 'agriculture')

    def test_semantic_signal_is_skipped_when_sbert_is_unavailable(self):
        """
        Classification is lexical-only on a machine with no PyTorch.

        The configured mode here is 'tfidf', so SBERT is never consulted; this
        asserts the request completes and produces real assignments anyway.
        """
        results = field_classifier.classify(make_documents(), use_semantic=True)
        self.assertTrue(any(r.domain.is_classified for r in results))


@override_settings(SIMILARITY_ENGINE=ENGINE)
class ClassifierStateTests(SimpleTestCase):
    """The shared classifier must be safe to reuse."""

    def test_repeated_classification_is_deterministic(self):
        classifier = FieldClassifier()
        first = classifier.classify(make_documents(), use_semantic=False)
        second = classifier.classify(make_documents(), use_semantic=False)
        self.assertEqual(
            [r.domain.field_key for r in first],
            [r.domain.field_key for r in second],
        )

    def test_a_fresh_instance_agrees_with_the_shared_one(self):
        fresh = FieldClassifier().classify(make_documents(), use_semantic=False)
        shared = field_classifier.classify(make_documents(), use_semantic=False)
        self.assertEqual(
            [r.domain.field_key for r in fresh],
            [r.domain.field_key for r in shared],
        )

    @override_settings(
        SIMILARITY_ENGINE={**ENGINE, 'TFIDF_VARIANT': 'logarithmic'}
    )
    def test_the_configured_variant_is_used(self):
        """Classification follows the same TF-IDF variant as comparison."""
        results = field_classifier.classify(make_documents(), use_semantic=False)
        self.assertEqual(results[0].domain.field_key, 'agriculture')

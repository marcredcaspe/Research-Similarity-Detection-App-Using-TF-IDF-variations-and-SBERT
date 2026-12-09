"""
Tests for the research app: indexing, the comparison API, and the archive.

The highest-value test here is
:meth:`ArchiveTruncationRegressionTests.test_archive_is_not_truncated_when_vectors_are_missing`,
which covers audit finding A1 -- the bug that silently reduced the comparison
corpus from 115 documents to a handful in every deployment that used the raw SQL
seed.
"""

from __future__ import annotations

from collections import Counter
from unittest import mock

import numpy as np
from django.test import TestCase, override_settings
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from accounts.models import User
from config.test_utils import no_throttling
from engine.errors import ComponentUnavailableError
from engine.sbert_engine import SBERTEngine
from research import views
from research.indexing import index_health, index_research, load_documents
from research.models import (
    LexicalIndex,
    ResearchArchive,
    SemanticVector,
    SimilarityLog,
)

ENGINE_TFIDF = {
    'MODE': 'tfidf',
    'TFIDF_VARIANT': 'raw',
    'WEIGHTS': {'tfidf': 0.4, 'sbert': 0.6},
    'TOP_K': 5,
    'SBERT_MODEL': 'test-model',
    'ALLOW_DEGRADED': True,
    'MAX_INPUT_CHARS': 10000,
}

ABSTRACTS = [
    ('Real-Time Face Mask Detection Using Convolutional Neural Networks',
     'A convolutional neural network detects masks on campus from live camera '
     'feeds using MobileNetV2 transfer learning and alerts security staff when '
     'a violation occurs.'),
    ('Predictive Analytics for Student Academic Performance',
     'Forecasting academic performance from prerequisite grades and attendance '
     'records with gradient boosting, producing early warnings for academic '
     'advisers so they can intervene.'),
    ('Smart Campus Parking Management Using IoT Sensors',
     'Ultrasonic sensors and Arduino microcontrollers report parking slot '
     'occupancy to a Firebase database, displayed in a Flutter mobile '
     'application for drivers.'),
    ('Phishing Website Detection Using Ensemble Machine Learning',
     'An ensemble of random forest and gradient boosting classifiers detects '
     'phishing websites from URL structure and page content features, deployed '
     'as a browser extension.'),
    ('Blockchain-Based Digital Certificate Verification',
     'Ethereum smart contracts store immutable academic credential records, '
     'verified through a web portal using cryptographic hashing to prevent '
     'credential fraud.'),
]


def create_archive(count=None, index=True):
    """Create archive records, optionally indexing them lexically."""
    records = []
    for title, abstract in ABSTRACTS[:count or len(ABSTRACTS)]:
        record = ResearchArchive.objects.create(title=title, abstract=abstract)
        if index:
            index_research(record, include_semantic=False)
        records.append(record)
    return records


class ArchiveTruncationRegressionTests(TestCase):
    """
    Regression tests for audit finding A1.

    The previous comparison view built its document list and its vector list in
    the same loop, and on the first record without a ``SemanticVector`` it did
    ``doc_vectors = None; break`` -- abandoning the loop with ``documents`` already
    partially filled. The comparison then ran against only the records preceding
    the gap, and reported that count as the total.

    This mattered because the 100 records in
    ``database/ccis_research_seed_100.sql`` are inserted as raw SQL and have no
    vectors at all.
    """

    def test_archive_is_not_truncated_when_vectors_are_missing(self):
        records = create_archive()
        # Give only the last record an embedding, so a truncating loop would
        # stop at the first one.
        SemanticVector.objects.create(
            research=records[-1],
            vector_blob=SBERTEngine.serialize_vector(
                np.ones(8, dtype=np.float32) / np.sqrt(8)
            ),
            dimension=8,
            model_name='test-model',
        )

        documents = load_documents()
        self.assertEqual(
            len(documents), len(records),
            'load_documents dropped records that had no embedding',
        )

    def test_documents_without_vectors_are_loaded_with_none(self):
        create_archive()
        documents = load_documents()
        self.assertTrue(all(doc.vector is None for doc in documents))
        self.assertTrue(all(doc.tokens for doc in documents))

    @override_settings(SIMILARITY_ENGINE=ENGINE_TFIDF)
    def test_comparison_reports_the_full_corpus_size(self):
        from engine.similarity import similarity_engine

        create_archive()
        result = similarity_engine.compare(
            documents=load_documents(),
            query_title='A Student Risk Prediction System Using Machine Learning',
        )
        self.assertEqual(result['total_documents_compared'], len(ABSTRACTS))

    def test_corrupt_vector_row_does_not_drop_the_document(self):
        """A bad row means live encoding for that document, not exclusion."""
        records = create_archive(count=3)
        SemanticVector.objects.create(
            research=records[1],
            vector_blob=b'\x00\x01\x02',      # not a whole number of float32s
            dimension=8,
            model_name='test-model',
        )
        documents = load_documents()
        self.assertEqual(len(documents), 3)
        self.assertIsNone(documents[1].vector)

    def test_dimension_mismatch_is_rejected(self):
        records = create_archive(count=1)
        SemanticVector.objects.create(
            research=records[0],
            vector_blob=SBERTEngine.serialize_vector(
                np.ones(4, dtype=np.float32)
            ),
            dimension=384,      # claims 384, holds 4
            model_name='test-model',
        )
        self.assertIsNone(load_documents()[0].vector)

    def test_load_documents_avoids_the_n_plus_one_query(self):
        """
        Guards audit finding B5.

        The old code touched ``paper.semantic_vector`` per row, issuing one extra
        query each. A constant query count regardless of archive size proves the
        relations are joined.
        """
        create_archive()
        with self.assertNumQueries(1):
            load_documents()


class IndexingTests(TestCase):
    """The indexing service."""

    def test_lexical_indexing_stores_tokens(self):
        record = ResearchArchive.objects.create(
            title=ABSTRACTS[0][0], abstract=ABSTRACTS[0][1]
        )
        outcome = index_research(record, include_semantic=False)
        self.assertEqual(outcome.lexical, 'created')
        self.assertGreater(outcome.token_count, 0)

        index = LexicalIndex.objects.get(research=record)
        self.assertEqual(len(index.tokens), index.token_count)
        self.assertIn('neural', index.tokens)

    def test_reindexing_unchanged_text_is_a_no_op(self):
        record = ResearchArchive.objects.create(
            title=ABSTRACTS[0][0], abstract=ABSTRACTS[0][1]
        )
        index_research(record, include_semantic=False)
        record.refresh_from_db()
        second = index_research(record, include_semantic=False)
        self.assertEqual(second.lexical, 'unchanged')

    def test_force_rebuilds_an_unchanged_index(self):
        record = ResearchArchive.objects.create(
            title=ABSTRACTS[0][0], abstract=ABSTRACTS[0][1]
        )
        index_research(record, include_semantic=False)
        record.refresh_from_db()
        self.assertEqual(
            index_research(record, include_semantic=False, force=True).lexical,
            'updated',
        )

    def test_changed_text_triggers_a_rebuild(self):
        record = ResearchArchive.objects.create(
            title=ABSTRACTS[0][0], abstract=ABSTRACTS[0][1]
        )
        index_research(record, include_semantic=False)
        record.abstract = 'A completely different abstract about blockchain ledgers.'
        record.save()
        record.refresh_from_db()
        outcome = index_research(record, include_semantic=False)
        self.assertEqual(outcome.lexical, 'updated')
        self.assertIn('blockchain', LexicalIndex.objects.get(research=record).tokens)

    def test_unavailable_sbert_is_reported_as_skipped_not_failed(self):
        """
        Indexing must succeed lexically on a machine with no PyTorch.

        This is what makes ``mode='tfidf'`` a genuinely independent deployment
        option rather than a partial one.
        """
        record = ResearchArchive.objects.create(
            title=ABSTRACTS[0][0], abstract=ABSTRACTS[0][1]
        )

        def explode():
            raise ComponentUnavailableError('sbert', 'not installed in this test')

        with mock.patch(
            'engine.sbert_engine.get_sbert_engine', side_effect=explode
        ):
            outcome = index_research(record, include_semantic=True)

        self.assertTrue(outcome.lexical_ok)
        self.assertEqual(outcome.semantic, 'skipped')
        self.assertFalse(SemanticVector.objects.filter(research=record).exists())

    def test_index_health_counts_coverage(self):
        create_archive(count=3)
        health = index_health()
        self.assertEqual(health['total_records'], 3)
        self.assertEqual(health['lexically_indexed'], 3)
        self.assertEqual(health['missing_semantic'], 3)
        self.assertFalse(health['fully_indexed'])
        self.assertIsNotNone(health['hint'])


class ArchiveModelTests(TestCase):
    """Model behaviour."""

    def test_title_hash_is_set_on_save(self):
        record = ResearchArchive.objects.create(
            title='  Neural   Networks   In  Education ', abstract='x' * 60
        )
        self.assertTrue(record.title_hash)
        self.assertEqual(
            record.title_hash,
            ResearchArchive.hash_title('neural networks in education'),
        )

    def test_title_hash_normalises_case_and_whitespace(self):
        self.assertEqual(
            ResearchArchive.hash_title('Neural  Networks'),
            ResearchArchive.hash_title('neural networks'),
        )

    def test_similarity_log_summary_drops_breakdowns(self):
        """
        Guards audit finding B9.

        The old log stored the entire response, including WordPiece token lists
        and embedding samples, at hundreds of kilobytes per row.
        """
        summary = SimilarityLog.summarize([{
            'rank': 1,
            'research_id': 7,
            'title': 'A study',
            'scores': {
                'total_score': 0.5, 'total_percentage': 50.0,
                'tfidf_score': 0.4, 'interpretation': {'band': 'moderate'},
            },
            'tfidf_breakdown': {'enormous': 'x' * 10000},
            'sbert_breakdown': {'also enormous': 'y' * 10000},
        }])
        self.assertEqual(len(summary), 1)
        self.assertNotIn('tfidf_breakdown', summary[0])
        self.assertNotIn('sbert_breakdown', summary[0])
        self.assertEqual(summary[0]['band'], 'moderate')


@override_settings(
    SIMILARITY_ENGINE=ENGINE_TFIDF,
    REST_FRAMEWORK={
        'DEFAULT_AUTHENTICATION_CLASSES': (
            'rest_framework_simplejwt.authentication.JWTAuthentication',
        ),
        'DEFAULT_PERMISSION_CLASSES': (
            'rest_framework.permissions.IsAuthenticated',
        ),
        'DEFAULT_PAGINATION_CLASS': 'config.pagination.StandardPagination',
        'PAGE_SIZE': 20,
        'EXCEPTION_HANDLER': 'config.exception_handler.api_exception_handler',
        # Throttling off: the suite issues far more requests than a human would.
    },
)
class ComparisonAPITests(APITestCase):
    """The comparison endpoint."""

    def setUp(self):
        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)
        self.student = User.objects.create_user(
            username='student', email='student@ccis.edu', password='StudentPass!234',
            role=User.Role.STUDENT,
        )
        self.admin = User.objects.create_user(
            username='admin', email='admin@ccis.edu', password='AdminPass!234',
            role=User.Role.ADMIN,
        )
        self.faculty = User.objects.create_user(
            username='staff', email='staff@ccis.edu', password='StaffPass!2345',
            role=User.Role.FACULTY,
        )
        self.client.force_authenticate(self.student)
        create_archive()

    def _post(self, **overrides):
        payload = {
            'title': 'A Web-Based Student Risk Prediction System Using Machine Learning',
            'background': (
                'Institutions need an early warning system to identify students '
                'at risk of failing from attendance and assessment records.'
            ),
            'problem_statement': (
                'How can a web application predict academic risk so faculty can '
                'intervene in time?'
            ),
        }
        payload.update(overrides)
        return self.client.post(reverse('similarity-compare'), payload, format='json')

    def test_comparison_returns_ranked_results(self):
        response = self._post()
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        results = response.data['results']
        self.assertTrue(results)
        scores = [item['scores']['total_score'] for item in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_response_reports_the_active_configuration(self):
        """Results must be self-describing: the mode and variant that made them."""
        self.client.force_authenticate(self.faculty)
        data = self._post().data
        self.assertEqual(data['engine']['mode'], 'tfidf')
        self.assertEqual(data['engine']['tfidf_variant'], 'raw')
        self.assertIn('formula', data['engine'])

    def test_raw_mode_and_variant_fields_are_ignored(self):
        """
        Only a validated preset key selects the combination.

        Accepting free-form mode and variant fields would let a client ask for
        pairings the engine does not offer, so those names are not part of the
        request contract.
        """
        data = self._post(mode='sbert', tfidf_variant='augmented').data
        self.assertEqual(data['engine']['mode'], 'tfidf')
        self.assertEqual(data['engine']['tfidf_variant'], 'raw')

    def test_every_lexical_preset_can_be_selected(self):
        """
        Each offered lexical combination runs and reports itself.

        The hybrid and semantic presets need SBERT, which this suite runs
        without, so they are exercised in ModeIsolationTests against a stub
        rather than here.
        """
        self.client.force_authenticate(self.admin)
        expected = {
            'tfidf-raw': 'raw',
            'tfidf-logarithmic': 'logarithmic',
            'tfidf-augmented': 'augmented',
        }
        for preset, variant in expected.items():
            with self.subTest(preset=preset):
                data = self._post(preset=preset).data
                self.assertEqual(data['engine']['mode'], 'tfidf')
                self.assertEqual(data['engine']['tfidf_variant'], variant)
                self.assertEqual(data['engine']['preset'], preset)

    def test_presets_produce_different_scores(self):
        """The variants must actually differ, not merely be labelled so."""
        self.client.force_authenticate(self.admin)
        scores = {}
        for preset in ('tfidf-raw', 'tfidf-logarithmic', 'tfidf-augmented'):
            results = self._post(preset=preset).data['results']
            scores[preset] = [r['scores']['total_score'] for r in results]
        self.assertNotEqual(scores['tfidf-raw'], scores['tfidf-logarithmic'])
        self.assertNotEqual(scores['tfidf-raw'], scores['tfidf-augmented'])

    def test_unknown_preset_is_rejected_with_400(self):
        response = self._post(preset='hybrid-quantum')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('preset', response.data)
        # The message must name the valid options to be actionable.
        self.assertIn('tfidf-raw', str(response.data['preset']))

    def test_only_an_admin_may_choose_a_non_default_preset(self):
        """Students and faculty are scored by the configured default."""
        faculty = User.objects.create_user(
            username='faculty', email='faculty@ccis.edu', password='FacultyPass!234',
            role=User.Role.FACULTY,
        )
        for user in (self.student, faculty):
            with self.subTest(role=user.role):
                self.client.force_authenticate(user)
                response = self._post(preset='tfidf-augmented')
                self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
                self.assertEqual(response.data['code'], 'admin_only')

    def test_naming_the_default_preset_is_allowed_for_everyone(self):
        response = self._post(preset='tfidf-raw')
        self.assertEqual(response.status_code, status.HTTP_200_OK)

    def test_omitting_the_preset_uses_the_configured_default(self):
        data = self._post().data
        self.assertEqual(data['engine']['mode'], 'tfidf')
        self.assertEqual(data['engine']['tfidf_variant'], 'raw')

    def test_the_selected_preset_is_recorded_on_the_log(self):
        """
        Stored history stays interpretable now that the choice varies.

        A score without the combination that produced it cannot be compared
        with any other score.
        """
        self.client.force_authenticate(self.admin)
        self._post(preset='tfidf-augmented')
        log = SimilarityLog.objects.latest('created_at')
        self.assertEqual(log.mode, 'tfidf')
        self.assertEqual(log.tfidf_variant, 'augmented')

    def test_engine_endpoint_lists_every_offered_preset(self):
        response = self.client.get(reverse('engine-config'))
        keys = {p['key'] for p in response.data['presets']}
        self.assertEqual(keys, {
            'hybrid-raw', 'hybrid-logarithmic', 'hybrid-augmented',
            'tfidf-raw', 'tfidf-logarithmic', 'tfidf-augmented', 'sbert',
        })
        for preset in response.data['presets']:
            self.assertTrue(preset['label'])
            self.assertTrue(preset['description'])
            self.assertIn(preset['mode'], ('hybrid', 'tfidf', 'sbert'))

    def test_comparison_is_logged_without_breakdowns(self):
        self._post()
        log = SimilarityLog.objects.get()
        self.assertEqual(log.user, self.student)
        self.assertEqual(log.mode, 'tfidf')
        self.assertEqual(log.tfidf_variant, 'raw')
        self.assertEqual(log.documents_compared, len(ABSTRACTS))
        self.assertGreater(log.top_score, 0)
        for entry in log.results_json:
            self.assertNotIn('tfidf_breakdown', entry)

    def test_empty_archive_returns_400_not_500(self):
        ResearchArchive.objects.all().delete()
        response = self._post()
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(response.data['code'], 'empty_corpus')

    def test_short_title_is_rejected(self):
        response = self._post(title='AI')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_blank_payload_is_rejected(self):
        response = self.client.post(
            reverse('similarity-compare'), {'title': '   '}, format='json'
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_authentication_is_required(self):
        self.client.force_authenticate(None)
        self.assertEqual(self._post().status_code, status.HTTP_401_UNAUTHORIZED)

    def test_sql_keywords_in_prose_do_not_reduce_the_score(self):
        """
        End-to-end guard for audit finding A4.

        Two phrasings of the same proposal -- one using "create" and "update" as
        ordinary verbs -- must score alike. Under the old sanitiser those verbs
        were deleted before scoring.
        """
        plain = self._post(
            title='A System for Student Academic Performance Prediction',
            background='The tool records attendance and produces early warnings.',
            problem_statement='How can faculty receive timely academic warnings?',
        ).data['results'][0]['scores']['total_score']

        with_keywords = self._post(
            title='A System to Create and Update Student Academic Performance Records',
            background=(
                'The tool will create attendance records; faculty can update and '
                'select entries, and delete stale warnings.'
            ),
            problem_statement='How can faculty receive timely academic warnings?',
        ).data['results'][0]['scores']['total_score']

        self.assertGreater(with_keywords, 0.0)
        self.assertGreater(
            with_keywords, plain * 0.5,
            'SQL-keyword prose scored far lower, suggesting words were stripped',
        )

    def test_sanitization_report_separates_threats_from_normalisation(self):
        self.client.force_authenticate(self.faculty)
        data = self._post().data
        for field_report in data['sanitization'].values():
            self.assertIn('threats_neutralized', field_report)
            self.assertIn('normalizations', field_report)
            self.assertTrue(field_report['is_safe'])

    def test_breakdown_is_present_for_every_returned_result(self):
        self.client.force_authenticate(self.faculty)
        for item in self._post().data['results']:
            self.assertIn('tfidf_breakdown', item)
            self.assertIn('cosine_similarity', item['tfidf_breakdown'])

    # ── What each role is shown ────────────────────────────────────────

    def test_a_student_gets_the_verdict_without_the_workings(self):
        data = self._post().data
        for key in ('preprocessing', 'sanitization', 'sanitization_report'):
            self.assertNotIn(key, data)
        self.assertNotIn('formula', data['engine'])
        self.assertNotIn('weights', data['engine'])
        for item in data['results']:
            self.assertNotIn('tfidf_breakdown', item)
            self.assertNotIn('sbert_breakdown', item)
            self.assertEqual(
                set(item['scores']), {'total_score', 'total_percentage', 'interpretation'}
            )
            self.assertIn('guidance', item['scores']['interpretation'])

    def test_a_student_is_told_which_words_the_studies_share(self):
        self.client.force_authenticate(self.faculty)
        staff_top = self._post().data['results'][0]
        self.client.force_authenticate(self.student)
        student_top = self._post().data['results'][0]
        expected = [t['term'] for t in staff_top['tfidf_breakdown']['tfidf_weights']['terms']][:8]
        self.assertTrue(expected)
        self.assertEqual(student_top['common_terms'], expected)

    def test_a_student_comparison_is_still_logged_in_full(self):
        self._post()
        entry = SimilarityLog.objects.get().results_json[0]
        self.assertIsNotNone(entry['tfidf_score'])

    def test_faculty_see_the_ten_largest_shared_terms(self):
        self.client.force_authenticate(self.faculty)
        for item in self._post().data['results']:
            breakdown = item['tfidf_breakdown']
            self.assertLessEqual(len(breakdown['tfidf_weights']['terms']), 10)

    def test_an_admin_sees_every_shared_term(self):
        """With every term listed, the contributions sum to the cosine exactly."""
        self.client.force_authenticate(self.admin)
        for item in self._post().data['results']:
            breakdown = item['tfidf_breakdown']
            terms = breakdown['tfidf_weights']['terms']
            cosine = breakdown['cosine_similarity']
            self.assertEqual(len(terms), breakdown['term_frequency']['shared_term_count'])
            self.assertEqual(cosine['shown_term_count'], len(terms))
            self.assertAlmostEqual(cosine['remaining_terms_explain'], 0.0, places=5)
            for row in terms:
                self.assertAlmostEqual(
                    row['contribution'],
                    row['query_weight_normalized'] * row['doc_weight_normalized'],
                    places=5,
                )

    def test_an_admin_can_change_the_number_of_results(self):
        self.client.force_authenticate(self.admin)
        response = self._post(top_k=2)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(len(response.data['results']), 2)

    def test_only_an_admin_can_change_the_number_of_results(self):
        for user in (self.student, self.faculty):
            with self.subTest(role=user.role):
                self.client.force_authenticate(user)
                response = self._post(top_k=2)
                self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
                self.assertEqual(response.data['code'], 'admin_only')

    def test_engine_config_endpoint_describes_the_setup(self):
        response = self.client.get(reverse('engine-config'))
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['active']['mode'], 'tfidf')
        self.assertEqual(len(response.data['variants']), 3)
        self.assertIn('score_bands', response.data)
        # Index coverage is operational detail, for staff only.
        self.assertNotIn('index_health', response.data)

    def test_engine_config_includes_index_health_for_admins(self):
        admin = User.objects.create_user(
            username='admin2', email='admin2@ccis.edu', password='AdminPass!234',
            role=User.Role.ADMIN,
        )
        self.client.force_authenticate(admin)
        response = self.client.get(reverse('engine-config'))
        self.assertIn('index_health', response.data)


@override_settings(SIMILARITY_ENGINE=ENGINE_TFIDF)
class ArchiveAPITests(APITestCase):
    """Archive CRUD and permissions."""

    def setUp(self):
        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)
        self.student = User.objects.create_user(
            username='student', email='student@ccis.edu', password='StudentPass!234',
            role=User.Role.STUDENT,
        )
        self.faculty = User.objects.create_user(
            username='faculty', email='faculty@ccis.edu', password='FacultyPass!234',
            role=User.Role.FACULTY,
        )
        self.admin = User.objects.create_user(
            username='admin', email='admin@ccis.edu', password='AdminPass!234',
            role=User.Role.ADMIN,
        )

    def test_students_cannot_add_to_the_archive(self):
        self.client.force_authenticate(self.student)
        response = self.client.post(reverse('research-create'), {
            'title': ABSTRACTS[0][0], 'abstract': ABSTRACTS[0][1],
        }, format='json')
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_faculty_can_add_and_the_record_is_indexed(self):
        self.client.force_authenticate(self.faculty)
        response = self.client.post(reverse('research-create'), {
            'title': ABSTRACTS[0][0], 'abstract': ABSTRACTS[0][1],
        }, format='json')
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertIn('indexing', response.data)

        record = ResearchArchive.objects.get(pk=response.data['id'])
        self.assertTrue(record.is_indexed)

    # ── Bulk import ─────────────────────────────────────────────────

    def test_students_cannot_bulk_import(self):
        self.client.force_authenticate(self.student)
        response = self.client.post(reverse('research-bulk-create'), {
            'records': [{'title': ABSTRACTS[0][0], 'abstract': ABSTRACTS[0][1]}],
        }, format='json')
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(ResearchArchive.objects.count(), 0)

    def test_bulk_import_creates_and_indexes_every_valid_row(self):
        self.client.force_authenticate(self.faculty)
        rows = [{'title': t, 'abstract': a} for t, a in ABSTRACTS[:3]]
        response = self.client.post(
            reverse('research-bulk-create'), {'records': rows}, format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data['created'], 3)
        self.assertEqual(ResearchArchive.objects.count(), 3)
        for record in ResearchArchive.objects.all():
            self.assertTrue(record.is_indexed)

    def test_a_bad_row_is_reported_without_losing_the_good_ones(self):
        """
        The point of an import: one unusable row must not discard the rest.
        Failing the whole batch would leave the person hunting for the bad row
        in a list of sixty with no indication of which it was.
        """
        self.client.force_authenticate(self.faculty)
        response = self.client.post(reverse('research-bulk-create'), {
            'records': [
                {'title': ABSTRACTS[0][0], 'abstract': ABSTRACTS[0][1]},
                {'title': 'Too short', 'abstract': 'Also far too short.'},
                {'title': ABSTRACTS[1][0], 'abstract': ABSTRACTS[1][1]},
            ],
        }, format='json')
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data['created'], 2)
        self.assertEqual(response.data['invalid'], 1)
        self.assertEqual(ResearchArchive.objects.count(), 2)

        rejected = [r for r in response.data['results'] if r['status'] == 'invalid']
        self.assertEqual(rejected[0]['row'], 2)
        self.assertIn('title', rejected[0]['errors'])

    def test_duplicates_are_detected_within_one_batch(self):
        """The serializer checks the database, which cannot see row 1 yet."""
        self.client.force_authenticate(self.faculty)
        row = {'title': ABSTRACTS[0][0], 'abstract': ABSTRACTS[0][1]}
        response = self.client.post(
            reverse('research-bulk-create'), {'records': [row, dict(row)]},
            format='json',
        )
        self.assertEqual(response.data['created'], 1)
        self.assertEqual(response.data['duplicate'], 1)
        self.assertEqual(ResearchArchive.objects.count(), 1)
        self.assertIn('row 1', response.data['results'][1]['detail'])

    def test_a_title_already_archived_is_reported_as_duplicate(self):
        ResearchArchive.objects.create(
            title=ABSTRACTS[0][0], abstract=ABSTRACTS[0][1],
        )
        self.client.force_authenticate(self.faculty)
        response = self.client.post(reverse('research-bulk-create'), {
            'records': [{'title': ABSTRACTS[0][0], 'abstract': ABSTRACTS[0][1]}],
        }, format='json')
        self.assertEqual(response.data['duplicate'], 1)
        self.assertEqual(response.data['created'], 0)
        self.assertEqual(ResearchArchive.objects.count(), 1)

    def test_an_oversized_batch_is_refused_before_anything_is_written(self):
        self.client.force_authenticate(self.faculty)
        rows = [
            {'title': f'A Study of Something Numbered {n} In Detail',
             'abstract': ABSTRACTS[0][1]}
            for n in range(views.MAX_BULK_ROWS + 1)
        ]
        response = self.client.post(
            reverse('research-bulk-create'), {'records': rows}, format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(ResearchArchive.objects.count(), 0)

    def test_an_empty_batch_is_refused(self):
        self.client.force_authenticate(self.faculty)
        response = self.client.post(
            reverse('research-bulk-create'), {'records': []}, format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_duplicate_title_is_rejected_with_400(self):
        """A duplicate must be a validation error, not an IntegrityError 500."""
        self.client.force_authenticate(self.faculty)
        payload = {'title': ABSTRACTS[0][0], 'abstract': ABSTRACTS[0][1]}
        self.client.post(reverse('research-create'), payload, format='json')
        response = self.client.post(reverse('research-create'), payload, format='json')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('title', response.data)

    def test_short_abstract_is_rejected(self):
        self.client.force_authenticate(self.faculty)
        response = self.client.post(reverse('research-create'), {
            'title': 'A Sufficiently Long Research Title Here', 'abstract': 'Too short.',
        }, format='json')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_updating_reindexes_the_record(self):
        self.client.force_authenticate(self.faculty)
        record = ResearchArchive.objects.create(
            title=ABSTRACTS[0][0], abstract=ABSTRACTS[0][1]
        )
        index_research(record, include_semantic=False)

        response = self.client.patch(
            reverse('research-update', args=[record.pk]),
            {'abstract': 'A revised abstract about blockchain ledger verification '
                         'using smart contracts on a distributed network.'},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn('blockchain', LexicalIndex.objects.get(research=record).tokens)

    def test_edit_form_save_keeps_own_title_and_rejects_another_studys_title(self):
        """What the Edit page sends: all three fields, usually with the title unchanged."""
        first, second = create_archive(count=2)
        self.client.force_authenticate(self.faculty)
        url = reverse('research-update', args=[first.pk])

        # Saving with the study's own title is not a duplicate of itself.
        response = self.client.patch(url, {
            'title': first.title,
            'abstract': first.abstract + ' The evaluation was extended to two campuses.',
            'publication_year': 2025,
        }, format='json')
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        first.refresh_from_db()
        self.assertEqual(first.publication_year, 2025)
        self.assertIn('two campuses', first.abstract)

        # Taking another study's title is refused, and nothing changes.
        response = self.client.patch(url, {'title': second.title}, format='json')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('title', response.data)
        first.refresh_from_db()
        self.assertNotEqual(first.title, second.title)

    def test_faculty_and_admins_can_delete_students_cannot(self):
        """
        Deleting follows the same rule as adding and editing.

        A role trusted to replace a record's entire contents through the update
        endpoint is trusted to withdraw it; restricting deletion alone was a
        distinction without a difference.
        """
        for user, expected in (
            (self.student, status.HTTP_403_FORBIDDEN),
            (self.faculty, status.HTTP_204_NO_CONTENT),
            (self.admin, status.HTTP_204_NO_CONTENT),
        ):
            with self.subTest(role=user.role):
                record = ResearchArchive.objects.create(
                    title=f'Deletable Study For {user.role.title()} Role Testing',
                    abstract=ABSTRACTS[0][1],
                )
                self.client.force_authenticate(user)
                response = self.client.delete(
                    reverse('research-delete', args=[record.pk])
                )
                self.assertEqual(response.status_code, expected)


    def test_archive_list_is_paginated_with_a_usable_envelope(self):
        """
        Guards audit finding D2.

        The frontend needs the total and the page count to render pagination; DRF's
        default envelope omits both.
        """
        create_archive()
        self.client.force_authenticate(self.student)
        response = self.client.get(reverse('research-list'))
        for key in ('count', 'num_pages', 'current_page', 'page_size', 'results'):
            self.assertIn(key, response.data)
        self.assertEqual(response.data['count'], len(ABSTRACTS))

    def test_archive_list_supports_search(self):
        create_archive()
        self.client.force_authenticate(self.student)
        response = self.client.get(reverse('research-list'), {'search': 'phishing'})
        self.assertEqual(response.data['count'], 1)

    def test_archive_search_matches_every_word_in_any_order(self):
        """Each typed word must appear; order, case and punctuation do not matter."""
        create_archive()
        self.client.force_authenticate(self.student)

        def count(term):
            return self.client.get(reverse('research-list'), {'search': term}).data['count']

        # Words out of order and separated differently from the title still match.
        self.assertEqual(count('detection phishing website'), 1)
        self.assertEqual(count('Blockchain, Certificate'), 1)
        # A word that is not in any title rules the record out.
        self.assertEqual(count('phishing blockchain'), 0)
        # Words shared by two titles return both.
        self.assertEqual(count('detection using'), 2)

    def test_system_attribution_for_records_without_an_owner(self):
        """Raw-SQL rows have a null owner and must not break serialisation."""
        create_archive(count=1)
        self.client.force_authenticate(self.student)
        response = self.client.get(reverse('research-list'))
        self.assertEqual(response.data['results'][0]['added_by_email'], 'System')


@override_settings(SIMILARITY_ENGINE=ENGINE_TFIDF)
class RolePermissionMatrixTests(APITestCase):
    """
    The full role matrix, asserted in one place.

    Written as a table because permission rules are the kind of thing that drift
    quietly: a view gets a different class during a refactor and nothing fails
    until someone exercises that exact combination in production.

    Students read. Faculty manage the archive. Administrators also manage
    accounts.
    """

    def setUp(self):
        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)

        self.users = {
            'student': User.objects.create_user(
                username='s', email='s@ccis.edu', password='Str0ng!Passphrase',
                role=User.Role.STUDENT,
            ),
            'faculty': User.objects.create_user(
                username='f', email='f@ccis.edu', password='Str0ng!Passphrase',
                role=User.Role.FACULTY,
            ),
            'admin': User.objects.create_user(
                username='a', email='a@ccis.edu', password='Str0ng!Passphrase',
                role=User.Role.ADMIN,
            ),
        }
        create_archive(count=2)
        self.record = ResearchArchive.objects.first()

    def _allowed(self, response):
        """Whether a response represents permission, not merely success."""
        return response.status_code not in (
            status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN,
        )

    def assert_matrix(self, request, expectations, label):
        for role, should_allow in expectations.items():
            with self.subTest(action=label, role=role):
                self.client.force_authenticate(self.users[role])
                allowed = self._allowed(request())
                self.assertEqual(
                    allowed, should_allow,
                    f'{role} should {"be allowed" if should_allow else "be denied"} '
                    f'to {label}',
                )

    # ── Reading is open to every signed-in role ────────────────────────

    def test_every_role_may_browse_the_archive(self):
        self.assert_matrix(
            lambda: self.client.get(reverse('research-list')),
            {'student': True, 'faculty': True, 'admin': True},
            'browse the archive',
        )

    def test_every_role_may_run_a_comparison(self):
        self.assert_matrix(
            lambda: self.client.post(reverse('similarity-compare'), {
                'title': 'A Student Proposal About Academic Performance Prediction',
            }, format='json'),
            {'student': True, 'faculty': True, 'admin': True},
            'run a comparison',
        )

    # ── Archive management is faculty and above ────────────────────────

    def test_only_faculty_and_admins_may_add(self):
        counter = iter(range(100))
        self.assert_matrix(
            lambda: self.client.post(reverse('research-create'), {
                'title': f'A Distinct Archive Title Number {next(counter)}',
                'abstract': ABSTRACTS[1][1],
            }, format='json'),
            {'student': False, 'faculty': True, 'admin': True},
            'add a study',
        )

    def test_only_faculty_and_admins_may_update(self):
        self.assert_matrix(
            lambda: self.client.patch(
                reverse('research-update', args=[self.record.pk]),
                {'abstract': ABSTRACTS[1][1]}, format='json',
            ),
            {'student': False, 'faculty': True, 'admin': True},
            'edit a study',
        )

    def test_only_faculty_and_admins_may_delete(self):
        def delete():
            record = ResearchArchive.objects.create(
                title=f'Throwaway Study {ResearchArchive.objects.count()}',
                abstract=ABSTRACTS[1][1],
            )
            return self.client.delete(reverse('research-delete', args=[record.pk]))

        self.assert_matrix(
            delete,
            {'student': False, 'faculty': True, 'admin': True},
            'delete a study',
        )

    # ── Account administration is admin only ───────────────────────────

    def test_only_admins_may_list_accounts(self):
        self.assert_matrix(
            lambda: self.client.get(reverse('user-list')),
            {'student': False, 'faculty': False, 'admin': True},
            'list accounts',
        )

    def test_only_admins_may_change_a_role(self):
        """
        The promotion path itself: a student becomes faculty only by admin
        action. Faculty must not be able to promote anyone, including
        themselves.
        """
        target = self.users['student']
        self.assert_matrix(
            lambda: self.client.patch(
                reverse('user-detail', args=[target.pk]),
                {'role': User.Role.FACULTY}, format='json',
            ),
            {'student': False, 'faculty': False, 'admin': True},
            'change an account role',
        )

    def test_only_admins_may_create_accounts(self):
        counter = iter(range(100))
        self.assert_matrix(
            lambda: self.client.post(reverse('user-create'), {
                'email': f'created{next(counter)}@ccis.edu',
                'username': 'Created Account',
                'password': 'Str0ng!Passphrase',
                'password_confirm': 'Str0ng!Passphrase',
                'role': User.Role.FACULTY,
            }, format='json'),
            {'student': False, 'faculty': False, 'admin': True},
            'create an account',
        )

    def test_only_admins_may_view_login_monitoring(self):
        self.assert_matrix(
            lambda: self.client.get(reverse('login-logs')),
            {'student': False, 'faculty': False, 'admin': True},
            'view login monitoring',
        )

    # ── Promotion actually takes effect ────────────────────────────────

    def test_promotion_grants_archive_management_immediately(self):
        """
        An admin promoting a student to faculty must change what that account
        can do on its very next request, with no re-login.
        """
        student = self.users['student']
        self.client.force_authenticate(student)
        denied = self.client.post(reverse('research-create'), {
            'title': 'A Study Added Before Any Promotion Happened',
            'abstract': ABSTRACTS[1][1],
        }, format='json')
        self.assertEqual(denied.status_code, status.HTTP_403_FORBIDDEN)

        self.client.force_authenticate(self.users['admin'])
        promoted = self.client.patch(
            reverse('user-detail', args=[student.pk]),
            {'role': User.Role.FACULTY}, format='json',
        )
        self.assertEqual(promoted.status_code, status.HTTP_200_OK)

        # force_authenticate pins this Python object, so the role change made
        # above is invisible until it is re-read. JWT authentication re-fetches
        # the user from the database on every request, so refreshing here is
        # what makes the test model the real request path.
        student.refresh_from_db()
        self.client.force_authenticate(student)
        allowed = self.client.post(reverse('research-create'), {
            'title': 'A Study Added After The Promotion Took Effect',
            'abstract': ABSTRACTS[1][1],
        }, format='json')
        self.assertEqual(allowed.status_code, status.HTTP_201_CREATED)

    def test_demotion_revokes_archive_management_immediately(self):
        faculty = self.users['faculty']
        self.client.force_authenticate(self.users['admin'])
        self.client.patch(
            reverse('user-detail', args=[faculty.pk]),
            {'role': User.Role.STUDENT}, format='json',
        )

        faculty.refresh_from_db()
        self.client.force_authenticate(faculty)
        response = self.client.post(reverse('research-create'), {
            'title': 'A Study Attempted After Being Demoted To Student',
            'abstract': ABSTRACTS[1][1],
        }, format='json')
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_self_registration_always_produces_a_student(self):
        """No self-service path may grant faculty access."""
        self.client.force_authenticate(None)
        for attempt in ({'role': User.Role.FACULTY}, {'role': User.Role.ADMIN}, {}):
            with self.subTest(attempt=attempt):
                email = f'selfreg{abs(hash(str(attempt))) % 10000}@ccis.edu'
                response = self.client.post(reverse('register'), {
                    'email': email, 'username': 'Self Registered',
                    'password': 'Str0ng!Passphrase',
                    'password_confirm': 'Str0ng!Passphrase',
                    **attempt,
                }, format='json')
                self.assertEqual(response.status_code, status.HTTP_201_CREATED)
                self.assertEqual(
                    User.objects.get(email=email).role, User.Role.STUDENT,
                )

    def test_the_profile_endpoint_reports_the_current_role(self):
        """
        The interface reconciles its cached role against this endpoint, so it
        must reflect a change made by an administrator.
        """
        student = self.users['student']
        self.client.force_authenticate(student)
        self.assertEqual(
            self.client.get(reverse('profile')).data['role'], User.Role.STUDENT,
        )

        self.client.force_authenticate(self.users['admin'])
        self.client.patch(
            reverse('user-detail', args=[student.pk]),
            {'role': User.Role.FACULTY}, format='json',
        )

        student.refresh_from_db()
        self.client.force_authenticate(student)
        self.assertEqual(
            self.client.get(reverse('profile')).data['role'], User.Role.FACULTY,
        )

@override_settings(SIMILARITY_ENGINE=ENGINE_TFIDF)
class HistoryAPITests(APITestCase):
    """Comparison history visibility."""

    def setUp(self):
        self.student = User.objects.create_user(
            username='s1', email='s1@ccis.edu', password='StudentPass!234',
            role=User.Role.STUDENT,
        )
        self.other = User.objects.create_user(
            username='s2', email='s2@ccis.edu', password='StudentPass!234',
            role=User.Role.STUDENT,
        )
        self.admin = User.objects.create_user(
            username='a1', email='a1@ccis.edu', password='AdminPass!234',
            role=User.Role.ADMIN,
        )
        # The administrator gets a log of their own, so the test can tell
        # "sees only mine" apart from "sees nothing".
        for user in (self.student, self.other, self.admin):
            SimilarityLog.objects.create(
                user=user, query_title=f'Query by {user.email}',
                results_json=[], mode='tfidf', tfidf_variant='raw',
            )

    def test_students_see_only_their_own_history(self):
        self.client.force_authenticate(self.student)
        response = self.client.get(reverse('similarity-logs'))
        self.assertEqual(response.data['count'], 1)
        self.assertEqual(
            response.data['results'][0]['user_email'], self.student.email
        )

    def test_admins_see_only_their_own_history_too(self):
        """
        "My history" means mine for every role.

        An administrator used to receive every account's comparisons from this
        endpoint, which contradicted the name of the screen it feeds and
        disclosed other people's unsubmitted research ideas.
        """
        self.client.force_authenticate(self.admin)
        response = self.client.get(reverse('similarity-logs'))
        self.assertEqual(response.data['count'], 1)
        self.assertEqual(
            response.data['results'][0]['user_email'], self.admin.email
        )

    def test_another_accounts_comparison_is_not_returned(self):
        """Scoped in the queryset, so the rows never reach the client at all."""
        self.client.force_authenticate(self.admin)
        response = self.client.get(reverse('similarity-logs'))
        emails = {row['user_email'] for row in response.data['results']}
        self.assertNotIn(self.student.email, emails)


@override_settings(SIMILARITY_ENGINE=ENGINE_TFIDF)
class ClassificationMethodTests(APITestCase):
    """
    Switching the classification method on the archive screen.

    A preset other than the default previews the fields for the requester only:
    the statistics and the archive filter follow it, the stored labels do not.
    """

    #: Needs no SBERT, so the preview runs the real classifier in tests.
    PREVIEW = 'tfidf-augmented'

    def setUp(self):
        from django.core.cache import cache  # noqa: PLC0415

        cache.clear()
        self.addCleanup(cache.clear)
        self.admin = User.objects.create_user(
            username='reader', email='reader@ccis.edu', password='AdminPass!234',
            role=User.Role.ADMIN,
        )
        self.client.force_authenticate(self.admin)
        self.records = create_archive()
        # Stored labels that no classifier would produce, so a response built
        # from them is distinguishable from a computed preview.
        ResearchArchive.objects.update(
            research_domain='health', research_technique='data',
        )

    def _expected(self):
        """The preview's labels, from the classifier directly."""
        from engine.classifier import field_classifier  # noqa: PLC0415

        documents = load_documents()
        results = field_classifier.classify(
            documents, mode='tfidf', variant='augmented'
        )
        return {doc.id: r.domain.field_key for doc, r in zip(documents, results)}

    def _counts(self, response):
        return {d['key']: d['count'] for d in response.data['domains'] if d['count']}

    def test_default_method_counts_the_stored_labels(self):
        response = self.client.get(reverse('research-trends'), {'terms': 'false'})
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data['method']['stored'])
        self.assertEqual(response.data['method']['preset'], 'tfidf-raw')
        self.assertEqual(self._counts(response), {'health': len(self.records)})

    def test_preview_counts_the_fields_that_method_assigns(self):
        response = self.client.get(
            reverse('research-trends'), {'terms': 'false', 'preset': self.PREVIEW}
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertFalse(response.data['method']['stored'])
        self.assertEqual(response.data['method']['preset'], self.PREVIEW)

        expected = Counter(self._expected().values())
        expected.pop('unclassified', None)
        self.assertEqual(self._counts(response), dict(expected))

    def test_preview_does_not_change_the_stored_labels(self):
        self.client.get(reverse('research-trends'), {'preset': self.PREVIEW})
        self.client.get(reverse('research-list'), {'preset': self.PREVIEW})
        self.assertEqual(
            set(ResearchArchive.objects.values_list('research_domain', flat=True)),
            {'health'},
        )

    def test_archive_filter_follows_the_previewed_domain(self):
        expected = self._expected()
        domain = next(d for d in expected.values() if d != 'unclassified')
        wanted = {i for i, d in expected.items() if d == domain}

        response = self.client.get(
            reverse('research-list'), {'preset': self.PREVIEW, 'domain': domain}
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual({row['id'] for row in response.data['results']}, wanted)
        for row in response.data['results']:
            self.assertEqual(row['research_domain'], domain)

    def test_default_method_filters_on_the_stored_labels(self):
        response = self.client.get(reverse('research-list'), {'domain': 'health'})
        self.assertEqual(response.data['count'], len(self.records))

    def test_unknown_method_is_rejected(self):
        for name in ('research-trends', 'research-list'):
            response = self.client.get(reverse(name), {'preset': 'bogus'})
            self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
            self.assertIn('tfidf-raw', response.data['valid'])

    def test_sbert_only_without_sbert_is_refused_not_faked(self):
        offline = {'available': False, 'loaded': False, 'model_name': 'x',
                   'reason': 'not installed'}
        with mock.patch.object(SBERTEngine, 'availability', return_value=offline):
            response = self.client.get(reverse('research-trends'), {'preset': 'sbert'})
        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)

    def test_hybrid_without_sbert_degrades_and_says_so(self):
        offline = {'available': False, 'loaded': False, 'model_name': 'x',
                   'reason': 'not installed'}
        with mock.patch.object(SBERTEngine, 'availability', return_value=offline):
            response = self.client.get(
                reverse('research-trends'), {'preset': 'hybrid-raw'}
            )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data['method']['warnings'])

    def test_lexical_mode_matches_classification_without_semantics(self):
        """``mode='tfidf'`` is the lexical signal alone, under any default."""
        from engine.classifier import field_classifier  # noqa: PLC0415

        documents = load_documents()
        by_mode = field_classifier.classify(documents, mode='tfidf')
        by_flag = field_classifier.classify(
            documents, mode='hybrid', use_semantic=False
        )
        self.assertEqual(
            [r.as_dict() for r in by_mode], [r.as_dict() for r in by_flag]
        )

    def test_students_and_faculty_cannot_switch_the_method(self):
        for role in (User.Role.STUDENT, User.Role.FACULTY):
            user = User.objects.create_user(
                username=f'{role}-x', email=f'{role}-x@ccis.edu',
                password='SomePass!2345', role=role,
            )
            self.client.force_authenticate(user)
            for name in ('research-trends', 'research-list'):
                with self.subTest(role=role, endpoint=name):
                    response = self.client.get(reverse(name), {'preset': self.PREVIEW})
                    self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
                    self.assertEqual(response.data['code'], 'admin_only')

    def test_students_still_see_the_default_fields(self):
        student = User.objects.create_user(
            username='plain', email='plain@ccis.edu', password='StudentPass!234',
            role=User.Role.STUDENT,
        )
        self.client.force_authenticate(student)
        response = self.client.get(reverse('research-trends'), {'terms': 'false'})
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(self._counts(response), {'health': len(self.records)})


@override_settings(SIMILARITY_ENGINE=ENGINE_TFIDF)
class SensitivityAnalysisTests(APITestCase):
    """
    The weighting sensitivity analysis and its administrator-only endpoint.

    SBERT is replaced by the deterministic stand-in from the engine tests, so
    the arithmetic is checked without a model download.
    """

    def setUp(self):
        from engine.tests.test_modes import FakeSBERT  # noqa: PLC0415

        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)
        patcher = mock.patch('engine.similarity.get_sbert_engine', return_value=FakeSBERT())
        patcher.start()
        self.addCleanup(patcher.stop)

        self.records = create_archive()
        mask, grades, parking = self.records[0], self.records[1], self.records[2]
        self.pairs = [
            {'pair_id': 'L1', 'scenario': 'lexical', 'anchor_id': mask.id,
             'title': 'Face Mask Detection Using Convolutional Neural Networks'},
            {'pair_id': 'P1', 'scenario': 'paraphrase', 'anchor_id': grades.id,
             'title': 'Forecasting Learner Outcomes From Earlier Marks',
             'background': 'Advisers want early warning of students likely to struggle.'},
            {'pair_id': 'C1', 'scenario': 'control', 'anchor_id': parking.id,
             'title': 'Sensor Network for Greenhouse Humidity Monitoring',
             'background': 'Arduino microcontrollers and ultrasonic sensors in farms.'},
        ]
        self.admin = User.objects.create_user(
            username='admin', email='admin@ccis.edu', password='AdminPass!234',
            role=User.Role.ADMIN,
        )

    def _run(self, splits=None):
        from research.sensitivity import DEFAULT_SPLITS, TestPair, run_sensitivity  # noqa: PLC0415

        return run_sensitivity(
            [TestPair(**p) for p in self.pairs], splits or DEFAULT_SPLITS
        )

    def test_each_split_recombines_the_same_component_scores(self):
        result = self._run()
        for row in result['pairs']:
            for split in result['splits']:
                self.assertAlmostEqual(
                    row['by_split'][split['label']]['score'],
                    split['alpha'] * row['tfidf'] + split['beta'] * row['sbert'],
                    places=12,
                )

    def test_separation_gap_is_paraphrase_mean_minus_control_mean(self):
        result = self._run()
        for split in result['splits']:
            means = split['mean_score']
            self.assertAlmostEqual(
                split['separation_gap'], means['paraphrase'] - means['control'], places=12
            )
        gaps = {s['label']: s['separation_gap'] for s in result['splits']}
        self.assertIn(max(gaps, key=gaps.get), result['widest_gap'])

    def test_worst_case_gap_is_the_weaker_of_the_two_separations(self):
        result = self._run()
        for split in result['splits']:
            means = split['mean_score']
            self.assertAlmostEqual(
                split['worst_case_gap'],
                min(means['paraphrase'] - means['control'],
                    means['lexical'] - means['control']),
                places=12,
            )

    def test_the_paraphrase_gap_is_linear_in_the_weights(self):
        """Why it alone cannot pick a blend: the middle split is the average."""
        gaps = [s['separation_gap'] for s in self._run(
            [(0.6, 0.4), (0.5, 0.5), (0.4, 0.6)])['splits']]
        self.assertAlmostEqual(gaps[1], (gaps[0] + gaps[2]) / 2, places=12)

    def test_the_configured_split_is_marked_as_the_default(self):
        flags = {s['label']: s['is_default'] for s in self._run()['splits']}
        self.assertEqual(flags, {'0.6 / 0.4': False, '0.5 / 0.5': False, '0.4 / 0.6': True})

    def test_the_anchor_is_scored_wherever_it_ranks(self):
        for row in self._run()['pairs']:
            for cell in row['by_split'].values():
                self.assertGreaterEqual(cell['rank'], 1)
                self.assertLessEqual(cell['rank'], len(self.records))

    def test_gap_is_withheld_without_both_scenarios(self):
        self.pairs = [p for p in self.pairs if p['scenario'] != 'control']
        result = self._run()
        self.assertTrue(all(s['separation_gap'] is None for s in result['splits']))
        self.assertEqual(result['widest_gap'], [])

    def test_an_anchor_outside_the_archive_is_refused(self):
        self.pairs[0]['anchor_id'] = 99999
        with self.assertRaises(ValueError):
            self._run()

    # ── Endpoint ───────────────────────────────────────────────────────

    def _post(self, **overrides):
        payload = {'pairs': self.pairs, **overrides}
        return self.client.post(reverse('sensitivity-analysis'), payload, format='json')

    def test_an_admin_can_run_the_analysis(self):
        self.client.force_authenticate(self.admin)
        response = self._post(splits=[[0.6, 0.4], [0.4, 0.6]])
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(
            [s['label'] for s in response.data['splits']], ['0.6 / 0.4', '0.4 / 0.6']
        )

    def test_students_and_faculty_are_refused(self):
        for role in (User.Role.STUDENT, User.Role.FACULTY):
            user = User.objects.create_user(
                username=f'{role}-s', email=f'{role}-s@ccis.edu',
                password='SomePass!2345', role=role,
            )
            self.client.force_authenticate(user)
            with self.subTest(role=role):
                self.assertEqual(self._post().status_code, status.HTTP_403_FORBIDDEN)

    def test_anonymous_requests_are_refused(self):
        self.assertIn(
            self._post().status_code,
            (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN),
        )

    def test_a_split_that_does_not_sum_to_one_is_a_400(self):
        self.client.force_authenticate(self.admin)
        response = self._post(splits=[[0.5, 0.6]])
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(response.data['code'], 'invalid_split')

    def test_an_unknown_anchor_is_a_400(self):
        self.client.force_authenticate(self.admin)
        self.pairs[0]['anchor_id'] = 99999
        response = self._post()
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('99999', response.data['detail'])

    def test_without_sbert_the_analysis_is_unavailable(self):
        self.client.force_authenticate(self.admin)

        def explode():
            raise ComponentUnavailableError('sbert', 'not installed in this test')

        with mock.patch('engine.similarity.get_sbert_engine', side_effect=explode):
            response = self._post()
        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)

    # ── All seven configurations (Table 4-6) ───────────────────────────

    def _run_configurations(self):
        from research.sensitivity import TestPair, run_configurations  # noqa: PLC0415

        return run_configurations([TestPair(**p) for p in self.pairs])

    def test_every_configuration_is_reported_in_preset_order(self):
        from engine import config as engine_config  # noqa: PLC0415

        result = self._run_configurations()
        self.assertEqual(
            [row['key'] for row in result['configurations']],
            [preset.key for preset in engine_config.PRESETS],
        )
        # The configured mode and variant mark the default: TF-IDF only in this
        # class's settings, hybrid raw in the shipped ones.
        cfg = engine_config.resolve()
        expected = engine_config.preset_for(cfg.mode, cfg.variant).key
        flags = {row['key']: row['is_default'] for row in result['configurations']}
        self.assertEqual([k for k, is_default in flags.items() if is_default], [expected])

    def test_configuration_scores_match_the_comparison_endpoint(self):
        """The same proposal, anchor and preset give the score the Analyse page shows."""
        from engine import config as engine_config  # noqa: PLC0415
        from engine.similarity import similarity_engine  # noqa: PLC0415

        result = self._run_configurations()
        documents = load_documents()
        for pair, row in zip(self.pairs, result['pairs']):
            for preset in engine_config.PRESETS:
                tracked = similarity_engine.compare(
                    query_title=pair['title'],
                    query_background=pair.get('background', ''),
                    documents=documents,
                    mode=preset.mode,
                    variant=preset.variant,
                    track_ids=[pair['anchor_id']],
                )['tracked'][0]
                with self.subTest(pair=pair['pair_id'], preset=preset.key):
                    cell = row['by_config'][preset.key]
                    self.assertAlmostEqual(
                        cell['score'], tracked['scores']['total_score'], places=5
                    )
                    self.assertEqual(cell['rank'], tracked['rank'])

    def test_single_model_configurations_are_their_component_cosines(self):
        for row in self._run_configurations()['pairs']:
            self.assertAlmostEqual(row['by_config']['sbert']['score'], row['sbert'], places=12)
            for variant in ('raw', 'logarithmic', 'augmented'):
                self.assertAlmostEqual(
                    row['by_config'][f'tfidf-{variant}']['score'],
                    row['tfidf'][variant], places=12,
                )

    def test_configuration_gaps_follow_the_scenario_means(self):
        result = self._run_configurations()
        for row in result['configurations']:
            means = row['mean_score']
            self.assertAlmostEqual(
                row['separation_gap'], means['paraphrase'] - means['control'], places=12
            )
            self.assertAlmostEqual(
                row['worst_case_gap'],
                min(means['paraphrase'] - means['control'],
                    means['lexical'] - means['control']),
                places=12,
            )

    def test_configuration_command_writes_one_row_per_pair(self):
        import csv  # noqa: PLC0415
        import io  # noqa: PLC0415
        import tempfile  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        from django.core.management import call_command  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'pairs.csv'
            with open(source, 'w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    'pair_id', 'scenario', 'anchor_id', 'title', 'background',
                    'problem_statement',
                ])
                writer.writeheader()
                for pair in self.pairs:
                    writer.writerow({'background': '', 'problem_statement': '', **pair})
            target = Path(folder) / 'out.csv'
            out = io.StringIO()
            call_command('configuration_analysis', str(source), csv=str(target), stdout=out)

            with open(target, newline='', encoding='utf-8-sig') as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual([r['pair_id'] for r in rows], ['L1', 'P1', 'C1'])
        self.assertIn('hybrid-raw_score', rows[0])
        self.assertIn('sbert_band', rows[0])
        self.assertIn('Widest separation gap', out.getvalue())

    # ── Fourth scenario: same topic, different technique ───────────────

    def _add_technique_pair(self):
        mask = self.records[0]
        self.pairs.append({
            'pair_id': 'T1', 'scenario': 'technique', 'anchor_id': mask.id,
            'title': 'Face Mask Compliance Monitoring Using Thermal Sensors',
            'background': 'Infrared sensors at building entrances.',
        })

    def test_technique_gap_is_lexical_mean_minus_technique_mean(self):
        self._add_technique_pair()
        result = self._run()
        self.assertEqual(result['counts']['technique'], 1)
        for split in result['splits']:
            means = split['mean_score']
            self.assertAlmostEqual(
                split['technique_gap'], means['lexical'] - means['technique'], places=12
            )
            # L - C is still reported alongside.
            self.assertAlmostEqual(
                split['lexical_gap'], means['lexical'] - means['control'], places=12
            )
        gaps = {s['label']: s['technique_gap'] for s in result['splits']}
        self.assertIn(max(gaps, key=gaps.get), result['widest_technique_gap'])

    def test_with_technique_pairs_worst_case_is_min_of_p_minus_c_and_l_minus_t(self):
        self._add_technique_pair()
        for rows in (self._run()['splits'], self._run_configurations()['configurations']):
            for row in rows:
                means = row['mean_score']
                self.assertAlmostEqual(
                    row['worst_case_gap'],
                    min(means['paraphrase'] - means['control'],
                        means['lexical'] - means['technique']),
                    places=12,
                )

    def test_technique_gap_is_withheld_without_technique_pairs(self):
        result = self._run()
        self.assertTrue(all(s['technique_gap'] is None for s in result['splits']))
        self.assertEqual(result['widest_technique_gap'], [])
        self.assertIsNone(result['crossing_weight']['maximising_alpha'])

    def test_crossing_weight_equalises_the_two_gaps(self):
        from research.sensitivity import _crossing_weight  # noqa: PLC0415

        # P - C is 0.4 under SBERT and -0.2 under TF-IDF; L - T is 0.0 under
        # SBERT and 0.6 under TF-IDF. The lines cross at alpha* = 0.4 / 1.2.
        rows = [
            {'scenario': 'lexical', 'tfidf': 0.9, 'sbert': 0.9},
            {'scenario': 'technique', 'tfidf': 0.3, 'sbert': 0.9},
            {'scenario': 'paraphrase', 'tfidf': 0.1, 'sbert': 0.8},
            {'scenario': 'control', 'tfidf': 0.3, 'sbert': 0.4},
        ]
        crossing = _crossing_weight(rows)
        self.assertAlmostEqual(crossing['alpha'], 1 / 3, places=12)
        self.assertAlmostEqual(crossing['beta'], 2 / 3, places=12)
        self.assertAlmostEqual(crossing['maximising_alpha'], 1 / 3, places=12)
        self.assertAlmostEqual(crossing['worst_case_gap'], 0.2, places=12)
        self.assertIsNone(crossing['best_end'])

    def test_crossing_weight_reports_the_winning_end_when_no_crossing(self):
        from research.sensitivity import _crossing_weight  # noqa: PLC0415

        # SBERT is ahead on both gaps, so alpha = 0 wins and nothing crosses.
        rows = [
            {'scenario': 'lexical', 'tfidf': 0.6, 'sbert': 0.95},
            {'scenario': 'technique', 'tfidf': 0.5, 'sbert': 0.4},
            {'scenario': 'paraphrase', 'tfidf': 0.1, 'sbert': 0.8},
            {'scenario': 'control', 'tfidf': 0.3, 'sbert': 0.3},
        ]
        crossing = _crossing_weight(rows)
        self.assertIsNone(crossing['alpha'])
        self.assertEqual(crossing['best_end'], 0.0)
        self.assertAlmostEqual(crossing['worst_case_gap'], 0.5, places=12)

    def test_label_f1_counts_lexical_and_paraphrase_as_duplicates(self):
        from research.sensitivity import _label_f1  # noqa: PLC0415

        scored = [('lexical', 0.9), ('paraphrase', 0.5), ('technique', 0.7),
                  ('control', 0.3)]
        result = _label_f1(scored)
        self.assertEqual((result['tp'], result['fp'], result['fn'], result['tn']),
                         (1, 1, 1, 1))
        self.assertAlmostEqual(result['precision'], 0.5)
        self.assertAlmostEqual(result['recall'], 0.5)
        self.assertAlmostEqual(result['f1'], 0.5)
        self.assertEqual(result['threshold'], 0.65)

    def test_the_endpoint_accepts_technique_pairs(self):
        self._add_technique_pair()
        self.client.force_authenticate(self.admin)
        response = self._post()
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['counts']['technique'], 1)
        self.assertIn('crossing_weight', response.data)

    def test_commands_print_the_technique_columns(self):
        import csv  # noqa: PLC0415
        import io  # noqa: PLC0415
        import tempfile  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        from django.core.management import call_command  # noqa: PLC0415

        self._add_technique_pair()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'pairs.csv'
            with open(source, 'w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    'pair_id', 'scenario', 'anchor_id', 'title', 'background',
                    'problem_statement',
                ])
                writer.writeheader()
                for pair in self.pairs:
                    writer.writerow({'background': '', 'problem_statement': '', **pair})
            target = Path(folder) / 'out.csv'
            config_out, sens_out = io.StringIO(), io.StringIO()
            call_command('configuration_analysis', str(source), csv=str(target),
                         stdout=config_out)
            call_command('sensitivity_analysis', str(source), splits='1:0,0.4:0.6,0:1',
                         stdout=sens_out)
            with open(target, newline='', encoding='utf-8-sig') as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual([r['pair_id'] for r in rows], ['L1', 'P1', 'C1', 'T1'])
        for text in (config_out.getvalue(), sens_out.getvalue()):
            self.assertIn('L-T', text)
            self.assertIn('1 technique', text)
        self.assertIn('Crossing weight', sens_out.getvalue())


@override_settings(SIMILARITY_ENGINE=ENGINE_TFIDF)
class ResearchToolsAPITests(APITestCase):
    """Administrator weight split and anchor tracking on the comparison endpoint."""

    def setUp(self):
        from engine.tests.test_modes import FakeSBERT  # noqa: PLC0415

        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)
        patcher = mock.patch('engine.similarity.get_sbert_engine', return_value=FakeSBERT())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.records = create_archive()
        self.admin = User.objects.create_user(
            username='admin', email='admin@ccis.edu', password='AdminPass!234',
            role=User.Role.ADMIN,
        )
        self.client.force_authenticate(self.admin)

    def _post(self, **extra):
        payload = {'title': 'Predicting student academic performance with gradient boosting',
                   'background': 'Advisers need early warning of students at risk of failing.',
                   'preset': 'hybrid-raw', **extra}
        return self.client.post(reverse('similarity-compare'), payload, format='json')

    def test_scores_follow_the_chosen_split(self):
        response = self._post(tfidf_weight=0.6)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['engine']['weights'], {'tfidf': 0.6, 'sbert': 0.4})
        for item in response.data['results']:
            s = item['scores']
            self.assertAlmostEqual(
                s['total_score'], round(0.6 * s['tfidf_score'] + 0.4 * s['sbert_score'], 6), places=5)

    def test_the_split_is_recorded_on_the_log(self):
        self._post(tfidf_weight=0.5)
        log = SimilarityLog.objects.latest('created_at')
        self.assertEqual((log.tfidf_weight, log.sbert_weight), (0.5, 0.5))

    def test_the_default_split_is_recorded_when_none_is_chosen(self):
        self._post()
        log = SimilarityLog.objects.latest('created_at')
        self.assertEqual((log.tfidf_weight, log.sbert_weight), (0.4, 0.6))

    def test_a_tracked_anchor_is_reported_with_its_rank_among_all_studies(self):
        anchor = self.records[-1]       # blockchain certificates: unrelated, ranks low
        response = self._post(anchor_id=anchor.id)
        tracked = response.data['tracked']
        self.assertEqual(len(tracked), 1)
        self.assertEqual(tracked[0]['research_id'], anchor.id)
        self.assertGreaterEqual(tracked[0]['rank'], 1)
        self.assertLessEqual(tracked[0]['rank'], len(self.records))
        self.assertIn('tfidf_breakdown', tracked[0])

    def test_an_unknown_anchor_is_a_warning_not_an_error(self):
        response = self._post(anchor_id=99999)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['tracked'], [])
        self.assertTrue(any('99999' in w for w in response.data['warnings']))

    def test_weights_need_a_hybrid_configuration(self):
        response = self._post(preset='tfidf-raw', tfidf_weight=0.6)
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(response.data['code'], 'weights_need_hybrid')

    def test_weights_outside_zero_to_one_are_rejected(self):
        self.assertEqual(self._post(tfidf_weight=1.5).status_code, status.HTTP_400_BAD_REQUEST)

    def test_students_and_faculty_cannot_use_the_research_tools(self):
        for role in (User.Role.STUDENT, User.Role.FACULTY):
            user = User.objects.create_user(
                username=f'{role}-t', email=f'{role}-t@ccis.edu', password='SomePass!2345', role=role)
            self.client.force_authenticate(user)
            for extra in ({'tfidf_weight': 0.5}, {'anchor_id': self.records[0].id}):
                with self.subTest(role=role, extra=extra):
                    response = self.client.post(
                        reverse('similarity-compare'),
                        {'title': 'Predicting student academic performance', **extra}, format='json')
                    self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
                    self.assertEqual(response.data['code'], 'admin_only')

    def test_semantic_only_comparisons_are_logged(self):
        """Regression: the null TF-IDF variant of SBERT-only mode broke the log row."""
        response = self._post(preset='sbert')
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        log = SimilarityLog.objects.latest('created_at')
        self.assertEqual(log.mode, 'sbert')
        self.assertEqual(log.tfidf_variant, '')

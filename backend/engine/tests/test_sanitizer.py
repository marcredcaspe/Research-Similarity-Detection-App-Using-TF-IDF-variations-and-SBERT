"""
Tests for the input sanitisation gate.

The first class is the regression suite for audit finding A4 -- the single largest
source of score error in the previous system, where SQL keywords were stripped
from academic prose.
"""

from __future__ import annotations

from django.test import SimpleTestCase

from engine.sanitizer import sanitizer


class AcademicProsePreservationTests(SimpleTestCase):
    """
    Ordinary English must survive sanitisation intact.

    The old gate substituted away ``SELECT|INSERT|UPDATE|DELETE|DROP|UNION|
    ALTER|CREATE|EXEC`` case-insensitively, plus every ``;``, ``--``, ``/*`` and
    ``*/``. Since the sanitised text is exactly what gets scored, that silently
    corrupted the input to the similarity calculation.
    """

    def test_sql_keywords_used_as_english_verbs_are_preserved(self):
        text = (
            'The system will create a dashboard, update student records, '
            'select eligible courses and delete stale entries.'
        )
        report = sanitizer.sanitize(text)
        for word in ('create', 'update', 'select', 'delete'):
            self.assertIn(word, report.clean_text, f'{word!r} was stripped')
        self.assertEqual(report.clean_text, text)
        self.assertTrue(report.is_safe)

    def test_remaining_sql_keywords_are_preserved(self):
        text = (
            'Researchers drop outliers, alter the schema, exec the pipeline and '
            'form a union of both datasets.'
        )
        report = sanitizer.sanitize(text)
        for word in ('drop', 'alter', 'exec', 'union'):
            self.assertIn(word, report.clean_text, f'{word!r} was stripped')

    def test_punctuation_is_preserved(self):
        text = (
            'The module has three stages; each stage logs its output. '
            'Accuracy was 96.8% -- well above the baseline.'
        )
        report = sanitizer.sanitize(text)
        self.assertIn(';', report.clean_text)
        self.assertIn('--', report.clean_text)
        self.assertIn('96.8%', report.clean_text)
        self.assertTrue(report.is_safe)

    def test_ordinary_prose_raises_no_security_warning(self):
        report = sanitizer.sanitize(
            'This study proposes a system to create and update academic records.'
        )
        self.assertTrue(report.is_safe)
        self.assertEqual(report.threats_neutralized, [])


class ThreatNeutralisationTests(SimpleTestCase):
    """Markup and script content must still be removed."""

    def test_script_block_and_its_contents_are_removed(self):
        report = sanitizer.sanitize(
            '<script>alert("xss")</script>Machine learning study'
        )
        self.assertNotIn('alert', report.clean_text)
        self.assertNotIn('script', report.clean_text.lower())
        self.assertIn('Machine learning study', report.clean_text)
        self.assertFalse(report.is_safe)

    def test_unterminated_script_is_removed(self):
        report = sanitizer.sanitize('Intro <script>steal() and more text')
        self.assertNotIn('steal', report.clean_text)
        self.assertFalse(report.is_safe)

    def test_inline_event_handler_is_removed(self):
        report = sanitizer.sanitize('<img src=x onerror="steal()">IoT sensors')
        self.assertNotIn('onerror', report.clean_text.lower())
        self.assertNotIn('steal', report.clean_text)
        self.assertIn('IoT sensors', report.clean_text)
        self.assertFalse(report.is_safe)

    def test_javascript_uri_is_removed(self):
        report = sanitizer.sanitize('Click <a href="javascript:evil()">here</a>')
        self.assertNotIn('javascript:', report.clean_text.lower())
        self.assertFalse(report.is_safe)

    def test_encoded_script_payload_is_caught(self):
        """
        Entities are decoded before the tag patterns run.

        Decoding afterwards would leave ``&lt;script&gt;`` as literal text that a
        later consumer could decode into live markup.
        """
        report = sanitizer.sanitize(
            '&lt;script&gt;alert(1)&lt;/script&gt;Neural networks'
        )
        self.assertNotIn('alert', report.clean_text)
        self.assertIn('Neural networks', report.clean_text)
        self.assertFalse(report.is_safe)

    def test_plain_html_tags_are_stripped_but_content_kept(self):
        report = sanitizer.sanitize(
            '<p>A study of <strong>neural networks</strong> in education.</p>'
        )
        self.assertNotIn('<', report.clean_text)
        self.assertIn('neural networks', report.clean_text)
        # Formatting markup is not an attack.
        self.assertTrue(report.is_safe)

    def test_zero_width_characters_are_removed(self):
        report = sanitizer.sanitize('neural​network​study')
        self.assertNotIn('​', report.clean_text)
        self.assertFalse(report.is_safe)


class NormalisationTests(SimpleTestCase):
    """Housekeeping must not be reported as a security event."""

    def test_truncation_is_not_a_threat(self):
        """
        Guards audit finding A6.

        The old gate set ``is_safe = False`` when it truncated an over-long
        abstract, reporting routine length handling as an attack.
        """
        report = sanitizer.sanitize('word ' * 500, max_length=200)
        self.assertTrue(report.is_safe)
        self.assertLessEqual(report.clean_length, 200)
        self.assertTrue(
            any('truncated' in note for note in report.normalizations)
        )

    def test_truncation_prefers_a_word_boundary(self):
        report = sanitizer.sanitize('alpha beta gamma delta epsilon', max_length=20)
        self.assertFalse(report.clean_text.endswith('delt'))
        self.assertLessEqual(report.clean_length, 20)

    def test_whitespace_is_collapsed(self):
        report = sanitizer.sanitize('  neural    network\n\nstudy  ')
        self.assertEqual(report.clean_text, 'neural network study')
        self.assertTrue(report.is_safe)

    def test_unicode_is_folded_to_nfkc(self):
        """Full-width characters normalise, so they cannot smuggle a variant."""
        report = sanitizer.sanitize('ＮｅｕｒａｌＮｅｔｗｏｒｋ')
        self.assertEqual(report.clean_text, 'NeuralNetwork')

    def test_empty_and_none_input_are_handled(self):
        for value in (None, '', '   ', '\n\t'):
            report = sanitizer.sanitize(value)
            self.assertEqual(report.clean_text, '')
            self.assertTrue(report.is_safe)
            self.assertFalse(report.was_modified)

    def test_report_serialises_with_both_categories(self):
        report = sanitizer.sanitize('<script>x()</script>  spaced   out  ')
        payload = report.as_dict()
        self.assertIn('threats_neutralized', payload)
        self.assertIn('normalizations', payload)
        # 'warnings' is retained for existing consumers and is the union.
        self.assertEqual(
            len(payload['warnings']),
            len(payload['threats_neutralized']) + len(payload['normalizations']),
        )

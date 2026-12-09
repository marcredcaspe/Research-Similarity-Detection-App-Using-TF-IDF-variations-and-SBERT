"""
Tests for the account features added after the ISO/IEC 25010 evaluation:
the first-sign-in tutorial flag, sign-in lockout with administrator unlock,
and the account audit log.
"""

from __future__ import annotations

from django.test import override_settings
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from accounts.models import AccountAuditLog, User
from accounts.tests import NO_THROTTLE
from config.test_utils import no_throttling

PASSWORD = 'Str0ng!Passphrase'


@override_settings(REST_FRAMEWORK=NO_THROTTLE, LOGIN_LOCKOUT_THRESHOLD=3, LOGIN_LOCKOUT_MINUTES=15)
class PostIsoAccountFeatureTests(APITestCase):

    def setUp(self):
        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)
        self.admin = User.objects.create_user(
            email='admin@ccis.edu', username='Admin', password=PASSWORD, role=User.Role.ADMIN)
        self.student = User.objects.create_user(
            email='student@ccis.edu', username='Student', password=PASSWORD)

    def _login(self, email, password):
        return self.client.post(reverse('login'), {'email': email, 'password': password}, format='json')

    # ── tutorial ──────────────────────────────────────────────────────

    def test_tutorial_is_unseen_until_marked(self):
        response = self._login('student@ccis.edu', PASSWORD)
        self.assertFalse(response.data['user']['tutorial_seen'])
        self.client.force_authenticate(self.student)
        response = self.client.post(reverse('tutorial-seen'))
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data['tutorial_seen'])
        self.student.refresh_from_db()
        self.assertTrue(self.student.tutorial_seen)

    # ── lockout ───────────────────────────────────────────────────────

    def test_account_locks_after_threshold_and_refuses_correct_password(self):
        self.assertEqual(self._login('student@ccis.edu', 'wrong-1').status_code, 401)
        self.assertEqual(self._login('student@ccis.edu', 'wrong-2').status_code, 401)
        third = self._login('student@ccis.edu', 'wrong-3')
        self.assertEqual(third.status_code, 403)
        self.assertEqual(third.data['code'], 'account_locked')
        # Even the right password is refused while locked.
        self.assertEqual(self._login('student@ccis.edu', PASSWORD).status_code, 403)
        self.assertTrue(AccountAuditLog.objects.filter(
            action=AccountAuditLog.Action.LOCKED, target_email='student@ccis.edu').exists())

    def test_success_resets_the_failure_count(self):
        self._login('student@ccis.edu', 'wrong-1')
        self._login('student@ccis.edu', 'wrong-2')
        self.assertEqual(self._login('student@ccis.edu', PASSWORD).status_code, 200)
        self.student.refresh_from_db()
        self.assertEqual(self.student.failed_login_count, 0)
        self.assertEqual(self._login('student@ccis.edu', 'wrong-3').status_code, 401)

    def test_unknown_email_locks_nothing(self):
        for _ in range(5):
            self.assertEqual(self._login('nobody@ccis.edu', 'x').status_code, 401)
        self.assertFalse(AccountAuditLog.objects.filter(action=AccountAuditLog.Action.LOCKED).exists())

    def test_admin_can_unlock_and_student_cannot(self):
        for n in range(3):
            self._login('student@ccis.edu', f'wrong-{n}')
        url = reverse('user-unlock', args=[self.student.pk])
        other = User.objects.create_user(email='other@ccis.edu', username='Other', password=PASSWORD)
        self.client.force_authenticate(other)
        self.assertEqual(self.client.post(url).status_code, 403)
        self.client.force_authenticate(self.admin)
        response = self.client.post(url)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.data['is_locked'])
        self.client.force_authenticate(None)
        self.assertEqual(self._login('student@ccis.edu', PASSWORD).status_code, 200)
        self.assertTrue(AccountAuditLog.objects.filter(
            action=AccountAuditLog.Action.UNLOCKED, actor_email='admin@ccis.edu').exists())

    # ── audit log ─────────────────────────────────────────────────────

    def test_admin_changes_are_audited(self):
        self.client.force_authenticate(self.admin)
        created = self.client.post(reverse('user-create'), {
            'email': 'faculty@ccis.edu', 'username': 'Faculty', 'password': PASSWORD,
            'password_confirm': PASSWORD, 'role': 'faculty'}, format='json')
        self.assertEqual(created.status_code, 201)
        target = User.objects.get(email='faculty@ccis.edu')
        detail = reverse('user-detail', args=[target.pk])
        self.client.patch(detail, {'role': 'admin'}, format='json')
        self.client.patch(detail, {'is_active': False}, format='json')
        self.client.delete(detail)

        actions = list(AccountAuditLog.objects.filter(target_email='faculty@ccis.edu')
                       .order_by('created_at', 'id').values_list('action', flat=True))
        self.assertEqual(actions, ['created', 'role_changed', 'disabled', 'deleted'])
        self.assertTrue(all(e.actor_email == 'admin@ccis.edu'
                            for e in AccountAuditLog.objects.filter(target_email='faculty@ccis.edu')))
        # The deletion survives the account being gone.
        self.assertIsNone(AccountAuditLog.objects.get(action='deleted').target)

    def test_registration_is_audited(self):
        self.client.post(reverse('register'), {
            'email': 'new@ccis.edu', 'username': 'New', 'password': PASSWORD,
            'password_confirm': PASSWORD}, format='json')
        self.assertTrue(AccountAuditLog.objects.filter(action='registered', target_email='new@ccis.edu').exists())

    def test_audit_log_is_admin_only(self):
        url = reverse('audit-logs')
        self.client.force_authenticate(self.student)
        self.assertEqual(self.client.get(url).status_code, 403)
        self.client.force_authenticate(self.admin)
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertIn('results', response.data)

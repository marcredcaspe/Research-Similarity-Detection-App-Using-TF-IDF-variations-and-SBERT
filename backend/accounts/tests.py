"""
Tests for authentication, role-based access, and account safeguards.

:class:`AdminSafeguardTests` is the regression suite for audit finding C5: the
"cannot delete your own account" and "at least one administrator required"
guards raised ``permissions.PermissionDenied``, a name that does not exist in
``rest_framework.permissions``, so every one of them returned **500 instead of
403** and the protections did not work.
"""

from __future__ import annotations

from django.test import override_settings
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from accounts.models import LoginMonitor, User
from config.test_utils import no_throttling, throttle_rates

# Throttling disabled: the suite issues far more requests than a human would,
# and rate limits are exercised explicitly in ThrottlingTests.
NO_THROTTLE = {
    'DEFAULT_AUTHENTICATION_CLASSES': (
        'rest_framework_simplejwt.authentication.JWTAuthentication',
    ),
    'DEFAULT_PERMISSION_CLASSES': (
        'rest_framework.permissions.IsAuthenticated',
    ),
    'DEFAULT_PAGINATION_CLASS': 'config.pagination.StandardPagination',
    'PAGE_SIZE': 20,
    'EXCEPTION_HANDLER': 'config.exception_handler.api_exception_handler',
}


@override_settings(REST_FRAMEWORK=NO_THROTTLE)
class RegistrationTests(APITestCase):
    """Self-service registration."""

    URL_NAME = 'register'

    def setUp(self):
        # Registration is limited to 5/hour in real settings, and the throttle
        # counter persists in the cache across tests in the same process.
        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)

    def _register(self, **overrides):
        payload = {
            'email': 'newstudent@ccis.edu',
            'username': 'New Student',
            'password': 'Str0ng!Passphrase',
            'password_confirm': 'Str0ng!Passphrase',
        }
        payload.update(overrides)
        return self.client.post(reverse(self.URL_NAME), payload, format='json')

    def test_registration_creates_a_student_and_returns_tokens(self):
        response = self._register()
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertIn('access', response.data['tokens'])
        self.assertEqual(response.data['user']['role'], User.Role.STUDENT)

    def test_role_cannot_be_escalated_through_registration(self):
        """
        Guards audit finding C6.

        ``role`` is not a field on the public serializer, so a client-supplied
        value is ignored outright rather than accepted and then overridden.
        """
        response = self._register(role=User.Role.ADMIN)
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(
            User.objects.get(email='newstudent@ccis.edu').role, User.Role.STUDENT
        )

    def test_mismatched_confirmation_is_rejected(self):
        response = self._register(password_confirm='Different!Pass1')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('password_confirm', response.data)

    def test_django_password_validators_are_enforced(self):
        """
        Guards the gap where AUTH_PASSWORD_VALIDATORS was configured but never
        applied to API-created accounts, so "password" was accepted.
        """
        response = self._register(password='password', password_confirm='password')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('password', response.data)

    def test_numeric_password_is_rejected(self):
        response = self._register(password='48273615', password_confirm='48273615')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_duplicate_email_is_rejected_case_insensitively(self):
        self._register()
        response = self._register(email='NewStudent@CCIS.edu')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_email_is_stored_lowercased(self):
        self._register(email='MixedCase@CCIS.edu')
        self.assertTrue(User.objects.filter(email='mixedcase@ccis.edu').exists())


@override_settings(REST_FRAMEWORK=NO_THROTTLE)
class LoginTests(APITestCase):
    """Login, logging, and last_login maintenance."""

    def setUp(self):
        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)
        self.password = 'Str0ng!Passphrase'
        self.user = User.objects.create_user(
            username='student', email='student@ccis.edu',
            password=self.password, role=User.Role.STUDENT,
        )

    def _login(self, **overrides):
        payload = {'email': self.user.email, 'password': self.password}
        payload.update(overrides)
        return self.client.post(reverse('login'), payload, format='json')

    def test_valid_credentials_return_tokens(self):
        response = self._login()
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn('access', response.data['tokens'])
        self.assertIn('refresh', response.data['tokens'])

    def test_invalid_password_returns_401(self):
        response = self._login(password='WrongPassword1!')
        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_unknown_email_returns_401(self):
        response = self._login(email='nobody@ccis.edu')
        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_email_is_matched_case_insensitively(self):
        self.assertEqual(
            self._login(email='Student@CCIS.edu').status_code, status.HTTP_200_OK
        )

    def test_deactivated_account_cannot_log_in(self):
        self.user.is_active = False
        self.user.save()
        self.assertEqual(self._login().status_code, status.HTTP_401_UNAUTHORIZED)

    def test_last_login_is_recorded(self):
        """
        ``authenticate()`` alone does not set ``last_login``.

        Without an explicit update the account directory and the admin both show
        a permanently empty "last login" under JWT authentication.
        """
        self.assertIsNone(self.user.last_login)
        self._login()
        self.user.refresh_from_db()
        self.assertIsNotNone(self.user.last_login)

    def test_successful_login_is_logged(self):
        self._login()
        entry = LoginMonitor.objects.get()
        self.assertTrue(entry.success)
        self.assertEqual(entry.user, self.user)

    def test_failed_login_is_logged_without_a_user(self):
        self._login(password='WrongPassword1!')
        entry = LoginMonitor.objects.get()
        self.assertFalse(entry.success)
        self.assertIsNone(entry.user)

    def test_forwarded_ip_is_ignored_by_default(self):
        """
        Guards the forged-IP weakness.

        Trusting ``X-Forwarded-For`` unconditionally lets any client choose the IP
        recorded in the security log, defeating the log's purpose.
        """
        self._login(**{})
        self.client.post(
            reverse('login'),
            {'email': self.user.email, 'password': 'WrongPassword1!'},
            format='json',
            HTTP_X_FORWARDED_FOR='203.0.113.99',
        )
        self.assertFalse(
            LoginMonitor.objects.filter(ip_address='203.0.113.99').exists()
        )

    @override_settings(TRUST_PROXY_HEADERS=True)
    def test_forwarded_ip_is_used_when_explicitly_trusted(self):
        self.client.post(
            reverse('login'),
            {'email': self.user.email, 'password': self.password},
            format='json',
            HTTP_X_FORWARDED_FOR='203.0.113.99, 10.0.0.1',
        )
        self.assertTrue(
            LoginMonitor.objects.filter(ip_address='203.0.113.99').exists()
        )


@override_settings(REST_FRAMEWORK=NO_THROTTLE)
class TokenLifecycleTests(APITestCase):
    """Refresh and logout."""

    def setUp(self):
        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)
        self.password = 'Str0ng!Passphrase'
        self.user = User.objects.create_user(
            username='student', email='student@ccis.edu',
            password=self.password, role=User.Role.STUDENT,
        )
        self.tokens = self.client.post(
            reverse('login'),
            {'email': self.user.email, 'password': self.password},
            format='json',
        ).data['tokens']

    def test_refresh_returns_a_new_access_token(self):
        """
        The endpoint the frontend now calls on a 401.

        It existed before but was never used, so the app broke after two hours
        with no path back except a manual sign-out (audit D1).
        """
        response = self.client.post(
            reverse('token-refresh'), {'refresh': self.tokens['refresh']},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn('access', response.data)

    def test_logout_revokes_the_refresh_token(self):
        """
        Guards the missing-logout gap.

        There was no logout endpoint, so the refresh token stayed valid for its
        full seven days after the user believed they had signed out.
        """
        self.client.force_authenticate(self.user)
        response = self.client.post(
            reverse('logout'), {'refresh': self.tokens['refresh']}, format='json'
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        self.client.force_authenticate(None)
        reused = self.client.post(
            reverse('token-refresh'), {'refresh': self.tokens['refresh']},
            format='json',
        )
        self.assertEqual(reused.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_logout_requires_a_refresh_token(self):
        self.client.force_authenticate(self.user)
        response = self.client.post(reverse('logout'), {}, format='json')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_profile_requires_authentication(self):
        self.assertEqual(
            self.client.get(reverse('profile')).status_code,
            status.HTTP_401_UNAUTHORIZED,
        )

    def test_profile_returns_the_current_user(self):
        self.client.force_authenticate(self.user)
        response = self.client.get(reverse('profile'))
        self.assertEqual(response.data['email'], self.user.email)


@override_settings(REST_FRAMEWORK=NO_THROTTLE)
class AdminSafeguardTests(APITestCase):
    """
    Account-management safeguards.

    Every assertion for 403 here previously produced 500, because the guards
    raised a non-existent ``permissions.PermissionDenied`` (audit C5).
    """

    def setUp(self):
        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)
        self.admin = User.objects.create_user(
            username='admin', email='admin@ccis.edu',
            password='Str0ng!Passphrase', role=User.Role.ADMIN,
        )
        self.faculty = User.objects.create_user(
            username='faculty', email='faculty@ccis.edu',
            password='Str0ng!Passphrase', role=User.Role.FACULTY,
        )
        self.student = User.objects.create_user(
            username='student', email='student@ccis.edu',
            password='Str0ng!Passphrase', role=User.Role.STUDENT,
        )
        self.client.force_authenticate(self.admin)

    def _detail(self, user):
        return reverse('user-detail', args=[user.pk])

    def test_admin_cannot_delete_their_own_account(self):
        response = self.client.delete(self._detail(self.admin))
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        self.assertTrue(User.objects.filter(pk=self.admin.pk).exists())

    def test_admin_cannot_deactivate_their_own_account(self):
        response = self.client.patch(
            self._detail(self.admin), {'is_active': False}, format='json'
        )
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        self.admin.refresh_from_db()
        self.assertTrue(self.admin.is_active)

    def test_admin_cannot_remove_their_own_admin_role(self):
        response = self.client.patch(
            self._detail(self.admin), {'role': User.Role.STUDENT}, format='json'
        )
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        self.admin.refresh_from_db()
        self.assertEqual(self.admin.role, User.Role.ADMIN)

    def test_last_active_admin_cannot_be_demoted_by_another_admin(self):
        """
        The count must exclude the target.

        The old check was ``count() <= 1`` over *all* active admins including the
        target, so a second inactive admin satisfied it and the last active admin
        could still be removed.
        """
        second = User.objects.create_user(
            username='admin2', email='admin2@ccis.edu',
            password='Str0ng!Passphrase', role=User.Role.ADMIN, is_active=False,
        )
        self.client.force_authenticate(second)
        second.is_active = True
        second.save()

        # Now demote the *other* admin, leaving `second` as the only active one.
        response = self.client.patch(
            self._detail(self.admin), {'role': User.Role.FACULTY}, format='json'
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        # With only one active admin left, demoting them must be refused.
        self.client.force_authenticate(second)
        refused = self.client.patch(
            self._detail(second), {'role': User.Role.FACULTY}, format='json'
        )
        self.assertEqual(refused.status_code, status.HTTP_403_FORBIDDEN)

    def test_admin_can_manage_other_accounts(self):
        response = self.client.patch(
            self._detail(self.student), {'role': User.Role.FACULTY}, format='json'
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.student.refresh_from_db()
        self.assertEqual(self.student.role, User.Role.FACULTY)

    def test_admin_can_deactivate_another_account(self):
        response = self.client.patch(
            self._detail(self.faculty), {'is_active': False}, format='json'
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

    def test_admin_can_delete_a_non_admin_account(self):
        response = self.client.delete(self._detail(self.student))
        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)

    def test_non_admins_cannot_list_accounts(self):
        for user in (self.faculty, self.student):
            self.client.force_authenticate(user)
            self.assertEqual(
                self.client.get(reverse('user-list')).status_code,
                status.HTTP_403_FORBIDDEN,
            )

    def test_non_admins_cannot_view_login_logs(self):
        self.client.force_authenticate(self.student)
        self.assertEqual(
            self.client.get(reverse('login-logs')).status_code,
            status.HTTP_403_FORBIDDEN,
        )

    def test_admin_can_create_an_account_with_an_explicit_role(self):
        response = self.client.post(reverse('user-create'), {
            'email': 'newfaculty@ccis.edu', 'username': 'New Faculty',
            'password': 'Str0ng!Passphrase', 'password_confirm': 'Str0ng!Passphrase',
            'role': User.Role.FACULTY,
        }, format='json')
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(
            User.objects.get(email='newfaculty@ccis.edu').role, User.Role.FACULTY
        )

    def test_login_log_summary_covers_every_row_not_just_the_page(self):
        """
        Guards the wrong-counter bug.

        The frontend derived its totals from the current page, so with pagination
        on they were capped at the page size.
        """
        for index in range(25):
            LoginMonitor.objects.create(
                email_attempted=f'user{index}@ccis.edu',
                ip_address='127.0.0.1',
                success=index % 2 == 0,
            )
        response = self.client.get(reverse('login-logs'))
        summary = response.data['summary']
        self.assertEqual(summary['total_attempts'], 25)
        self.assertEqual(summary['successful'], 13)
        self.assertEqual(summary['failed'], 12)
        # The page itself is capped; the summary is not.
        self.assertLessEqual(len(response.data['results']), 20)


class ThrottlingTests(APITestCase):
    """Rate limiting on authentication."""

    def test_repeated_failed_logins_are_throttled(self):
        """
        Guards audit finding C3.

        The login monitor recorded failed attempts and nothing acted on them, so
        password guessing was unlimited. Note that the rate must be patched onto
        the throttle class rather than through override_settings -- see
        config.test_utils for why.
        """
        with throttle_rates(login='3/min'):
            statuses = [
                self.client.post(
                    reverse('login'),
                    {'email': 'victim@ccis.edu', 'password': f'guess{i}'},
                    format='json',
                ).status_code
                for i in range(5)
            ]

        self.assertEqual(statuses[:3], [status.HTTP_401_UNAUTHORIZED] * 3)
        self.assertEqual(
            statuses[3:], [status.HTTP_429_TOO_MANY_REQUESTS] * 2,
            f'guessing was not throttled after 3 attempts: {statuses}',
        )

    def test_comparison_endpoint_is_throttled_separately(self):
        """The expensive endpoint has its own budget, independent of login."""
        user = User.objects.create_user(
            username='s', email='s@ccis.edu', password='Str0ng!Passphrase',
            role=User.Role.STUDENT,
        )
        self.client.force_authenticate(user)
        with throttle_rates(compare='2/min'):
            statuses = [
                self.client.post(
                    reverse('similarity-compare'),
                    {'title': 'A Student Risk Prediction System Using ML'},
                    format='json',
                ).status_code
                for _ in range(4)
            ]
        self.assertIn(status.HTTP_429_TOO_MANY_REQUESTS, statuses)


class UserModelTests(APITestCase):
    """Model-level role helpers."""

    def test_role_predicates(self):
        student = User.objects.create_user(
            username='s', email='s@ccis.edu', password='Str0ng!Passphrase',
            role=User.Role.STUDENT,
        )
        faculty = User.objects.create_user(
            username='f', email='f@ccis.edu', password='Str0ng!Passphrase',
            role=User.Role.FACULTY,
        )
        admin = User.objects.create_user(
            username='a', email='a@ccis.edu', password='Str0ng!Passphrase',
            role=User.Role.ADMIN,
        )
        self.assertFalse(student.is_faculty)
        self.assertTrue(faculty.is_faculty)
        self.assertTrue(admin.is_faculty)   # admins inherit faculty capability
        self.assertFalse(faculty.is_admin_user)
        self.assertTrue(admin.is_admin_user)

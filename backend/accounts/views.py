"""Accounts views: authentication, user management, login monitoring."""

from __future__ import annotations

import logging
from datetime import timedelta

from django.contrib.auth import update_session_auth_hash  # noqa: F401 - see note
from django.utils import timezone
from rest_framework import generics, permissions, status
from rest_framework.exceptions import PermissionDenied, ValidationError
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView
from rest_framework_simplejwt.tokens import RefreshToken

from .models import AccountAuditLog, LoginMonitor, User
from .permissions import IsAdmin
from .serializers import (
    AccountAuditLogSerializer,
    AdminUserCreateSerializer,
    LoginMonitorSerializer,
    LoginSerializer,
    RegisterSerializer,
    UserManagementSerializer,
    UserSerializer,
)

logger = logging.getLogger(__name__)


def issue_tokens(user: User) -> dict:
    """Mint a refresh/access pair for a user."""
    refresh = RefreshToken.for_user(user)
    return {'refresh': str(refresh), 'access': str(refresh.access_token)}


def client_ip(request) -> str:
    """
    Best-effort client IP.

    ``X-Forwarded-For`` is only consulted when the deployment declares it is
    behind a proxy. Trusting that header unconditionally -- as the previous code
    did -- lets any client forge the IP recorded in the security log, which makes
    the log useless for exactly the purpose it exists for.
    """
    from django.conf import settings

    if getattr(settings, 'TRUST_PROXY_HEADERS', False):
        forwarded = request.META.get('HTTP_X_FORWARDED_FOR')
        if forwarded:
            return forwarded.split(',')[0].strip()
    return request.META.get('REMOTE_ADDR') or '0.0.0.0'


def audit(request, action, target, detail='', *, target_email=None, actor=None):
    """
    Record one account change. Never lets a logging failure break the change.

    ``actor`` defaults to the signed-in user; pass it explicitly for changes the
    system makes itself (a lockout) or that create the actor (registration).
    """
    if actor is None and request is not None and getattr(request, 'user', None) \
            and request.user.is_authenticated:
        actor = request.user
    try:
        AccountAuditLog.objects.create(
            actor=actor if actor and actor.pk else None,
            actor_email=(actor.email if actor else ''),
            target=target if target is not None and target.pk else None,
            target_email=target_email or (target.email if target is not None else ''),
            action=action,
            detail=detail[:255],
            ip_address=client_ip(request) if request is not None else None,
        )
    except Exception:
        logger.exception('Failed to record account audit entry')


def lock_message(account) -> str:
    until = timezone.localtime(account.locked_until).strftime('%I:%M %p').lstrip('0')
    return (
        'This account is locked after too many failed sign-in attempts. '
        f'Try again after {until}, or ask an administrator to unlock it.'
    )


# ── Authentication ──────────────────────────────────────────────────────────

class RegisterView(generics.CreateAPIView):
    """Self-service student registration."""

    serializer_class = RegisterSerializer
    permission_classes = [permissions.AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = 'register'

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.save()
        audit(request, AccountAuditLog.Action.REGISTERED, user,
              'Self-registration as Student', actor=user)
        return Response(
            {'user': UserSerializer(user).data, 'tokens': issue_tokens(user)},
            status=status.HTTP_201_CREATED,
        )


class LoginView(APIView):
    """
    Email and password login, returning a JWT pair.

    Throttled. The previous version recorded failed attempts in
    ``LoginMonitor`` and did nothing with them -- monitoring with no response, so
    an unlimited number of password guesses was accepted.
    """

    permission_classes = [permissions.AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = 'login'

    def post(self, request):
        ip = client_ip(request)
        user_agent = request.META.get('HTTP_USER_AGENT', '')[:512]
        serializer = LoginSerializer(data=request.data)

        # The account the email names, if any, for the lockout. Looked up
        # separately so a wrong password can be counted against it.
        email = str(request.data.get('email', '')).strip().lower()[:254]
        account = User.objects.filter(email__iexact=email).first() if email else None

        if account is not None and account.is_locked:
            self._record(account, email, ip, user_agent, False)
            return Response(
                {'code': 'account_locked', 'detail': lock_message(account)},
                status=status.HTTP_403_FORBIDDEN,
            )

        # Catch only validation failures. The previous code wrapped this in a
        # bare `except Exception` and returned 401 for everything, so a genuine
        # bug -- a database outage, a serializer error -- was reported to the user
        # as "invalid password" and logged as a failed credential attempt.
        try:
            serializer.is_valid(raise_exception=True)
        except ValidationError:
            self._record(
                None, request.data.get('email', '')[:254], ip, user_agent, False
            )
            if account is not None and account.is_active and self._count_failure(request, account):
                return Response(
                    {'code': 'account_locked', 'detail': lock_message(account)},
                    status=status.HTTP_403_FORBIDDEN,
                )
            return Response(
                {'detail': 'Invalid email or password.'},
                status=status.HTTP_401_UNAUTHORIZED,
            )

        user = serializer.validated_data['user']
        self._record(user, user.email, ip, user_agent, True)

        # last_login is not set by `authenticate()` alone, only by the session
        # login flow. Without this the admin's "last login" column and the
        # account directory both stay permanently empty under JWT auth.
        # A successful sign-in also clears any failed-attempt count.
        user.last_login = timezone.now()
        user.failed_login_count = 0
        user.locked_until = None
        user.save(update_fields=['last_login', 'failed_login_count', 'locked_until'])

        return Response({
            'user': UserSerializer(user).data,
            'tokens': issue_tokens(user),
        })

    @staticmethod
    def _count_failure(request, account) -> bool:
        """Count a failed sign-in; lock the account at the threshold. True if locked now."""
        from django.conf import settings  # noqa: PLC0415

        account.failed_login_count += 1
        locked = account.failed_login_count >= settings.LOGIN_LOCKOUT_THRESHOLD
        if locked:
            account.locked_until = timezone.now() + timedelta(minutes=settings.LOGIN_LOCKOUT_MINUTES)
            account.failed_login_count = 0
        account.save(update_fields=['failed_login_count', 'locked_until'])
        if locked:
            audit(request, AccountAuditLog.Action.LOCKED, account,
                  f'{settings.LOGIN_LOCKOUT_THRESHOLD} failed sign-ins in a row; '
                  f'locked for {settings.LOGIN_LOCKOUT_MINUTES} minutes',
                  actor=None)
        return locked

    @staticmethod
    def _record(user, email, ip, user_agent, success) -> None:
        """Write the audit row; never let logging break authentication."""
        try:
            LoginMonitor.objects.create(
                user=user,
                email_attempted=email,
                ip_address=ip,
                user_agent=user_agent,
                success=success,
            )
        except Exception:
            logger.exception('Failed to record login attempt')


class LogoutView(APIView):
    """
    Blacklist a refresh token on sign-out.

    There was no logout endpoint at all: the frontend deleted its copy of the
    token, leaving the refresh token valid for its full seven days. Anyone
    holding a copy could keep minting access tokens after the user believed they
    had signed out.
    """

    permission_classes = [permissions.IsAuthenticated]

    def post(self, request):
        token = request.data.get('refresh')
        if not token:
            return Response(
                {'detail': 'A refresh token is required to sign out.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            RefreshToken(token).blacklist()
        except AttributeError:
            # token_blacklist app not installed; nothing to revoke.
            return Response({'detail': 'Signed out.'})
        except Exception:
            # An already-blacklisted or malformed token is not an error worth
            # blocking sign-out over.
            return Response({'detail': 'Signed out.'})
        return Response({'detail': 'Signed out and refresh token revoked.'})


class ProfileView(APIView):
    """The authenticated user's own profile."""

    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        return Response(UserSerializer(request.user).data)


# ── Administration: user management ─────────────────────────────────────────

class UserListView(generics.ListAPIView):
    serializer_class = UserManagementSerializer
    permission_classes = [IsAdmin]
    queryset = User.objects.all()


class UserDetailView(generics.RetrieveUpdateDestroyAPIView):
    """
    Retrieve, update or delete an account.

    The guards here previously raised ``permissions.PermissionDenied``, a name
    that does not exist -- ``PermissionDenied`` lives in
    ``rest_framework.exceptions``. Every one of these protections therefore
    raised ``AttributeError`` and returned **500 instead of 403**, so the
    "cannot delete your own account" and "at least one administrator required"
    safeguards did not work. They are imported correctly now.
    """

    serializer_class = UserManagementSerializer
    permission_classes = [IsAdmin]
    queryset = User.objects.all()

    def perform_update(self, serializer):
        target = self.get_object()
        data = serializer.validated_data
        new_role = data.get('role')
        new_active = data.get('is_active')

        if target == self.request.user:
            if new_active is False:
                raise PermissionDenied('You cannot deactivate your own account.')
            if new_role is not None and new_role != User.Role.ADMIN:
                raise PermissionDenied(
                    'You cannot remove your own administrator role.'
                )

        if self._would_remove_last_admin(target, new_role, new_active):
            raise PermissionDenied(
                'At least one active administrator account is required.'
            )
        before = (target.role, target.is_active, target.username)
        before_role_label = target.get_role_display()
        saved = serializer.save()

        A = AccountAuditLog.Action
        if saved.role != before[0]:
            audit(self.request, A.ROLE_CHANGED, saved,
                  f'{before_role_label} → {saved.get_role_display()}')
        if saved.is_active != before[1]:
            audit(self.request, A.ENABLED if saved.is_active else A.DISABLED, saved)
        if saved.username != before[2]:
            audit(self.request, A.UPDATED, saved, f'Display name: {before[2]} → {saved.username}')

    def perform_destroy(self, instance):
        if instance == self.request.user:
            raise PermissionDenied('You cannot delete your own account.')
        if self._would_remove_last_admin(instance, None, False):
            raise PermissionDenied(
                'At least one active administrator account is required.'
            )
        email, role = instance.email, instance.get_role_display()
        instance.delete()
        audit(self.request, AccountAuditLog.Action.DELETED, None, f'{role} account',
              target_email=email)

    @staticmethod
    def _would_remove_last_admin(target, new_role, new_active) -> bool:
        """
        Whether this change would leave no active administrator.

        Counts administrators *other than* the target rather than counting all
        and comparing to 1. The previous version's ``count() <= 1`` was correct
        only by coincidence -- it counted the target itself, so a second
        *inactive* admin would satisfy it and the last active admin could still
        be removed.
        """
        if target.role != User.Role.ADMIN:
            return False

        demoted = new_role is not None and new_role != User.Role.ADMIN
        deactivated = new_active is False
        if not (demoted or deactivated):
            return False

        others = User.objects.filter(
            role=User.Role.ADMIN, is_active=True
        ).exclude(pk=target.pk).count()
        return others == 0


class CreateUserView(generics.CreateAPIView):
    """Administrators provision accounts with an explicit role."""

    permission_classes = [IsAdmin]
    serializer_class = AdminUserCreateSerializer

    def perform_create(self, serializer):
        user = serializer.save()
        audit(self.request, AccountAuditLog.Action.CREATED, user,
              f'{user.get_role_display()} account')


class UnlockUserView(APIView):
    """An administrator lifts a sign-in lockout before it expires."""

    permission_classes = [IsAdmin]

    def post(self, request, pk):
        account = generics.get_object_or_404(User, pk=pk)
        was_locked = account.is_locked
        account.locked_until = None
        account.failed_login_count = 0
        account.save(update_fields=['locked_until', 'failed_login_count'])
        if was_locked:
            audit(request, AccountAuditLog.Action.UNLOCKED, account)
        return Response(UserManagementSerializer(account).data)


class TutorialSeenView(APIView):
    """Mark the first-sign-in tutorial as seen on the signed-in account."""

    permission_classes = [permissions.IsAuthenticated]

    def post(self, request):
        if not request.user.tutorial_seen:
            request.user.tutorial_seen = True
            request.user.save(update_fields=['tutorial_seen'])
        return Response(UserSerializer(request.user).data)


class AccountAuditLogListView(generics.ListAPIView):
    """Account changes, newest first, for the Security page."""

    serializer_class = AccountAuditLogSerializer
    permission_classes = [IsAdmin]

    def get_queryset(self):
        queryset = AccountAuditLog.objects.all()
        action = self.request.query_params.get('action', '').strip()
        if action:
            queryset = queryset.filter(action=action)
        return queryset


# ── Administration: login monitoring ────────────────────────────────────────

class LoginMonitorListView(generics.ListAPIView):
    """Login attempt log, with a summary of the full set."""

    serializer_class = LoginMonitorSerializer
    permission_classes = [IsAdmin]

    def get_queryset(self):
        queryset = LoginMonitor.objects.select_related('user')
        outcome = self.request.query_params.get('success')
        if outcome in ('true', 'false'):
            queryset = queryset.filter(success=(outcome == 'true'))
        return queryset

    def list(self, request, *args, **kwargs):
        response = super().list(request, *args, **kwargs)
        # Totals are computed in the database over every row. The frontend
        # previously derived its "recorded attempts / successful / failed"
        # counters from the current page, so with pagination on they were
        # capped at the page size and simply wrong.
        all_attempts = LoginMonitor.objects.all()
        successes = all_attempts.filter(success=True).count()
        total = all_attempts.count()
        response.data['summary'] = {
            'total_attempts': total,
            'successful': successes,
            'failed': total - successes,
            'distinct_emails': (
                all_attempts.values('email_attempted').distinct().count()
            ),
        }
        return response

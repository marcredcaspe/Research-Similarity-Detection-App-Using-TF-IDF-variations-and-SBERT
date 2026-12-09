"""
Custom User model with RBAC roles (student, faculty, admin).
"""

from django.contrib.auth.models import AbstractUser
from django.db import models


class User(AbstractUser):
    """Custom user with role-based access control."""

    class Role(models.TextChoices):
        STUDENT = 'student', 'Student'
        FACULTY = 'faculty', 'Faculty'
        ADMIN = 'admin', 'Admin'

    email = models.EmailField(unique=True)

    #: Display name. Overridden from ``AbstractUser`` to drop two inherited
    #: constraints that are wrong for this application.
    #:
    #: ``AbstractUser.username`` is ``unique=True`` and carries
    #: ``UnicodeUsernameValidator``, which permits only letters, digits and
    #: ``@ . + - _`` -- **spaces are rejected**. But ``USERNAME_FIELD`` here is
    #: ``email``, so this column is not an identifier; the registration form asks
    #: for "your name" and the interface renders it as the account's display
    #: name. Under the inherited field, a student entering "Juan Dela Cruz" got
    #: ``Enter a valid username``, and two students who happened to share a name
    #: could not both hold an account.
    username = models.CharField(
        max_length=150,
        verbose_name='display name',
        help_text=(
            'Name shown in the interface. Not a login identifier -- '
            'authentication uses the email address.'
        ),
    )

    role = models.CharField(
        max_length=10,
        choices=Role.choices,
        default=Role.STUDENT,
    )
    #: Retained as a column but no longer collected anywhere: the system is
    #: exclusive to CCIS, so the only answer it could hold is already known.
    #: Kept rather than dropped because removing it would be a destructive
    #: migration for a field that simply goes unused.
    institution = models.CharField(max_length=200, blank=True, default='')

    #: Whether the first-sign-in tutorial has been shown (and closed) on this
    #: account. Kept on the server so it appears once per account, not once per
    #: browser.
    tutorial_seen = models.BooleanField(default=False)

    # ── Sign-in lockout ────────────────────────────────────────────────
    #: Consecutive failed sign-ins since the last success or unlock.
    failed_login_count = models.PositiveIntegerField(default=0)
    #: While in the future, the account cannot sign in. Cleared by a
    #: successful sign-in after it passes, or by an administrator.
    locked_until = models.DateTimeField(null=True, blank=True)

    USERNAME_FIELD = 'email'
    REQUIRED_FIELDS = ['username']

    class Meta:
        db_table = 'accounts_user'
        ordering = ['-date_joined']

    def __str__(self):
        return f"{self.email} ({self.get_role_display()})"

    @property
    def is_faculty(self):
        return self.role in (self.Role.FACULTY, self.Role.ADMIN)

    @property
    def is_admin_user(self):
        return self.role == self.Role.ADMIN

    @property
    def is_locked(self) -> bool:
        from django.utils import timezone  # noqa: PLC0415

        return bool(self.locked_until and self.locked_until > timezone.now())


class AccountAuditLog(models.Model):
    """
    Who changed which account, and how.

    Emails are copied onto the row rather than read through the relations, so
    the record survives the deletion of either account.
    """

    class Action(models.TextChoices):
        REGISTERED = 'registered', 'Registered'
        CREATED = 'created', 'Created'
        UPDATED = 'updated', 'Updated'
        ROLE_CHANGED = 'role_changed', 'Role changed'
        DISABLED = 'disabled', 'Disabled'
        ENABLED = 'enabled', 'Enabled'
        DELETED = 'deleted', 'Deleted'
        LOCKED = 'locked', 'Locked'
        UNLOCKED = 'unlocked', 'Unlocked'

    actor = models.ForeignKey(
        User, on_delete=models.SET_NULL, null=True, blank=True,
        related_name='audit_actions',
    )
    actor_email = models.CharField(max_length=254, blank=True, default='')
    target = models.ForeignKey(
        User, on_delete=models.SET_NULL, null=True, blank=True,
        related_name='audit_entries',
    )
    target_email = models.CharField(max_length=254)
    action = models.CharField(max_length=20, choices=Action.choices)
    detail = models.CharField(max_length=255, blank=True, default='')
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'account_audit_log'
        ordering = ['-created_at']
        indexes = [models.Index(fields=['-created_at'], name='audit_created_idx')]

    def __str__(self):
        return f'{self.get_action_display()}: {self.target_email} by {self.actor_email or "system"}'


class LoginMonitor(models.Model):
    """Tracks login attempts for security monitoring."""

    user = models.ForeignKey(
        User, on_delete=models.CASCADE,
        related_name='login_attempts',
        null=True, blank=True,
    )
    email_attempted = models.EmailField()
    ip_address = models.GenericIPAddressField()
    user_agent = models.TextField(blank=True, default='')
    login_time = models.DateTimeField(auto_now_add=True)
    success = models.BooleanField(default=False)

    class Meta:
        db_table = 'login_monitor'
        ordering = ['-login_time']
        indexes = [
            models.Index(fields=['-login_time'], name='login_time_idx'),
            models.Index(fields=['success', '-login_time'], name='login_success_idx'),
        ]

    def __str__(self):
        status = "SUCCESS" if self.success else "FAILED"
        return f"[{status}] {self.email_attempted} @ {self.login_time}"

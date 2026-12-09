"""Accounts serializers: registration, login, user management."""

from __future__ import annotations

from django.contrib.auth import authenticate
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError as DjangoValidationError
from rest_framework import serializers

from .models import AccountAuditLog, LoginMonitor, User


class UserSerializer(serializers.ModelSerializer):
    """The authenticated user's own profile."""

    role_label = serializers.CharField(source='get_role_display', read_only=True)

    class Meta:
        model = User
        fields = [
            'id', 'email', 'username', 'role', 'role_label',
            'is_active', 'date_joined', 'last_login', 'tutorial_seen',
        ]
        read_only_fields = fields


class PasswordValidationMixin:
    """
    Shared password checks.

    Both account-creation serializers previously duplicated the confirmation
    check and neither ran Django's validators, so ``AUTH_PASSWORD_VALIDATORS``
    was configured in settings and never applied to an API-created account --
    "password" passed the 8-character minimum and was accepted.
    """

    def validate_password(self, value: str) -> str:
        try:
            validate_password(value)
        except DjangoValidationError as exc:
            raise serializers.ValidationError(list(exc.messages)) from exc
        return value

    def check_confirmation(self, data: dict) -> dict:
        if data.get('password') != data.get('password_confirm'):
            raise serializers.ValidationError(
                {'password_confirm': 'Passwords do not match.'}
            )
        return data


class RegisterSerializer(PasswordValidationMixin, serializers.ModelSerializer):
    """
    Self-service registration. Always creates a student.

    ``role`` is not a field here. The previous serializer exposed it and then
    silently overrode it in ``create()`` -- the override was right, but publishing
    a writable field the server ignores invites a client to believe it can choose
    a role.
    """

    password = serializers.CharField(write_only=True, min_length=8)
    password_confirm = serializers.CharField(write_only=True)

    class Meta:
        model = User
        # No institution field: the system is exclusive to CCIS, so the one
        # answer it could have is already known. Asking for it adds a
        # question with no purpose and one more thing to get wrong.
        fields = ['email', 'username', 'password', 'password_confirm']

    def validate_email(self, value: str) -> str:
        email = value.strip().lower()
        if User.objects.filter(email__iexact=email).exists():
            raise serializers.ValidationError(
                'An account with this email already exists.'
            )
        return email

    def validate(self, data):
        return self.check_confirmation(data)

    def create(self, validated_data):
        validated_data.pop('password_confirm')
        password = validated_data.pop('password')
        user = User(**validated_data, role=User.Role.STUDENT)
        user.set_password(password)
        user.save()
        return user


class AdminUserCreateSerializer(PasswordValidationMixin, serializers.ModelSerializer):
    """Administrator-side account creation with an explicit role."""

    password = serializers.CharField(write_only=True, min_length=8)
    password_confirm = serializers.CharField(write_only=True)

    class Meta:
        model = User
        fields = ['email', 'username', 'password', 'password_confirm', 'role']

    def validate_email(self, value: str) -> str:
        email = value.strip().lower()
        if User.objects.filter(email__iexact=email).exists():
            raise serializers.ValidationError(
                'An account with this email already exists.'
            )
        return email

    def validate(self, data):
        return self.check_confirmation(data)

    def create(self, validated_data):
        validated_data.pop('password_confirm')
        password = validated_data.pop('password')
        user = User(**validated_data)
        user.set_password(password)
        user.save()
        return user


class LoginSerializer(serializers.Serializer):
    """Email and password authentication."""

    email = serializers.EmailField()
    password = serializers.CharField(write_only=True, trim_whitespace=False)

    def validate(self, data):
        # The email is stored lowercased, and USERNAME_FIELD lookups are
        # case-sensitive on some backends, so normalise before authenticating.
        user = authenticate(
            request=self.context.get('request'),
            username=data['email'].strip().lower(),
            password=data['password'],
        )
        if user is None:
            raise serializers.ValidationError('Invalid email or password.')
        if not user.is_active:
            raise serializers.ValidationError('This account has been deactivated.')
        data['user'] = user
        return data


class LoginMonitorSerializer(serializers.ModelSerializer):
    """Login attempt record."""

    user_email = serializers.SerializerMethodField()

    class Meta:
        model = LoginMonitor
        fields = [
            'id', 'user_email', 'email_attempted', 'ip_address',
            'user_agent', 'login_time', 'success',
        ]
        read_only_fields = fields

    def get_user_email(self, obj) -> str:
        # A failed attempt has no user, so the relation is null.
        return obj.user.email if obj.user_id else 'Unrecognised account'


class UserManagementSerializer(serializers.ModelSerializer):
    """Administrator view of an account."""

    role_label = serializers.CharField(source='get_role_display', read_only=True)
    comparison_count = serializers.IntegerField(read_only=True, default=0)
    is_locked = serializers.BooleanField(read_only=True)

    class Meta:
        model = User
        fields = [
            'id', 'email', 'username', 'role', 'role_label',
            'is_active', 'date_joined', 'last_login', 'comparison_count',
            'is_locked', 'locked_until', 'failed_login_count',
        ]
        read_only_fields = [
            'id', 'email', 'date_joined', 'last_login', 'role_label',
            'comparison_count', 'is_locked', 'locked_until', 'failed_login_count',
        ]


class AccountAuditLogSerializer(serializers.ModelSerializer):
    """One account change, for the Security page."""

    action_label = serializers.CharField(source='get_action_display', read_only=True)

    class Meta:
        model = AccountAuditLog
        fields = [
            'id', 'action', 'action_label', 'target_email', 'actor_email',
            'detail', 'ip_address', 'created_at',
        ]
        read_only_fields = fields

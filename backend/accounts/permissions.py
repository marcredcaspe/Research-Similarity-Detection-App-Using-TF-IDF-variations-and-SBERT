"""
Role-based permission classes.

Extracted from ``accounts.views``, which the research app was importing from --
``from accounts.views import IsFacultyOrAdmin, IsAdmin`` -- coupling one app's
views to another's. Permissions are shared vocabulary and belong in their own
module.
"""

from __future__ import annotations

from rest_framework import permissions

from .models import User


class IsAdmin(permissions.BasePermission):
    """Administrators only."""

    message = 'This action requires administrator access.'

    def has_permission(self, request, view) -> bool:
        user = request.user
        return bool(user and user.is_authenticated and user.is_admin_user)


def can_choose_engine(user) -> bool:
    """
    Whether this account may switch the scoring or classification method.

    Administrators only. Everyone else is scored and classified by the
    configured default, so every student and faculty member sees results
    produced the same way and comparable with one another.
    """
    return bool(user and user.is_authenticated and user.is_admin_user)


class IsFacultyOrAdmin(permissions.BasePermission):
    """Faculty and administrators."""

    message = 'This action requires faculty or administrator access.'

    def has_permission(self, request, view) -> bool:
        user = request.user
        return bool(
            user
            and user.is_authenticated
            and user.role in (User.Role.FACULTY, User.Role.ADMIN)
        )

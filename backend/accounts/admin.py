"""Django admin registration for the accounts app."""

from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as DjangoUserAdmin

from .models import LoginMonitor, User


@admin.register(User)
class UserAdmin(DjangoUserAdmin):
    """
    Account administration.

    Subclasses Django's own ``UserAdmin`` rather than a plain ``ModelAdmin``.
    The previous registration used ``ModelAdmin``, which renders the password as
    an editable plain text field -- saving a user through the admin stored the
    literal string as the password hash and locked the account out.
    """

    list_display = ['email', 'username', 'role', 'is_active', 'last_login']
    list_filter = ['role', 'is_active', 'is_staff']
    search_fields = ['email', 'username']
    ordering = ['-date_joined']

    fieldsets = (
        (None, {'fields': ('email', 'username', 'password')}),
        ('Profile', {'fields': ('role', 'first_name', 'last_name')}),
        ('Permissions', {
            'fields': ('is_active', 'is_staff', 'is_superuser', 'groups',
                       'user_permissions'),
        }),
        ('Dates', {'fields': ('last_login', 'date_joined')}),
    )
    add_fieldsets = (
        (None, {
            'classes': ('wide',),
            'fields': ('email', 'username', 'role', 'password1', 'password2'),
        }),
    )


@admin.register(LoginMonitor)
class LoginMonitorAdmin(admin.ModelAdmin):
    list_display = ['email_attempted', 'ip_address', 'success', 'login_time']
    list_filter = ['success', 'login_time']
    search_fields = ['email_attempted', 'ip_address']
    list_select_related = ['user']
    readonly_fields = [f.name for f in LoginMonitor._meta.fields]

    def has_add_permission(self, request):
        return False

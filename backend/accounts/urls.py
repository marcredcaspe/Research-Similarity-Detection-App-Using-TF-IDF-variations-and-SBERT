"""Accounts URL patterns."""

from django.urls import path
from rest_framework_simplejwt.views import TokenRefreshView

from . import views

urlpatterns = [
    # Authentication
    path('register/', views.RegisterView.as_view(), name='register'),
    path('login/', views.LoginView.as_view(), name='login'),
    path('logout/', views.LogoutView.as_view(), name='logout'),
    path('token/refresh/', TokenRefreshView.as_view(), name='token-refresh'),
    path('profile/', views.ProfileView.as_view(), name='profile'),
    path('tutorial/seen/', views.TutorialSeenView.as_view(), name='tutorial-seen'),

    # Administration
    path('users/', views.UserListView.as_view(), name='user-list'),
    path('users/create/', views.CreateUserView.as_view(), name='user-create'),
    path('users/<int:pk>/', views.UserDetailView.as_view(), name='user-detail'),
    path('users/<int:pk>/unlock/', views.UnlockUserView.as_view(), name='user-unlock'),
    path('login-logs/', views.LoginMonitorListView.as_view(), name='login-logs'),
    path('audit-logs/', views.AccountAuditLogListView.as_view(), name='audit-logs'),
]

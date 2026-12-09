"""Research URL patterns."""

from django.urls import path

from . import views

urlpatterns = [
    # Similarity analysis. Declared before the <int:pk> routes so that
    # "compare" and "engine" are never captured as a detail lookup.
    path('compare/', views.SimilarityCompareView.as_view(), name='similarity-compare'),
    path('engine/', views.EngineConfigView.as_view(), name='engine-config'),
    path('trends/', views.TrendsView.as_view(), name='research-trends'),
    path('sensitivity/', views.SensitivityAnalysisView.as_view(),
         name='sensitivity-analysis'),
    path('logs/', views.SimilarityLogListView.as_view(), name='similarity-logs'),

    # Archive
    path('', views.ResearchListView.as_view(), name='research-list'),
    path('create/', views.ResearchCreateView.as_view(), name='research-create'),
    path('bulk-create/', views.ResearchBulkCreateView.as_view(),
         name='research-bulk-create'),
    path('<int:pk>/', views.ResearchDetailView.as_view(), name='research-detail'),
    path('<int:pk>/update/', views.ResearchUpdateView.as_view(), name='research-update'),
    path('<int:pk>/delete/', views.ResearchDeleteView.as_view(), name='research-delete'),

    # Recycle bin: removed studies, restorable for RECYCLE_BIN_DAYS.
    path('bin/', views.RecycleBinListView.as_view(), name='research-bin'),
    path('bin/<int:pk>/restore/', views.RecycleBinRestoreView.as_view(),
         name='research-bin-restore'),
    path('bin/<int:pk>/purge/', views.RecycleBinPurgeView.as_view(),
         name='research-bin-purge'),
]

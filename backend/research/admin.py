"""Django admin registration for the research app."""

from django.contrib import admin

from .models import LexicalIndex, ResearchArchive, SemanticVector, SimilarityLog


@admin.register(ResearchArchive)
class ResearchArchiveAdmin(admin.ModelAdmin):
    list_display = ['short_title', 'added_by', 'indexed', 'created_at']
    search_fields = ['title', 'abstract']
    list_filter = ['created_at']
    readonly_fields = ['title_hash', 'created_at', 'updated_at']
    list_select_related = ['added_by', 'lexical_index']

    @admin.display(description='Title', ordering='title')
    def short_title(self, obj):
        return obj.title[:90]

    @admin.display(description='Indexed', boolean=True)
    def indexed(self, obj):
        return obj.is_indexed


@admin.register(LexicalIndex)
class LexicalIndexAdmin(admin.ModelAdmin):
    list_display = ['research', 'token_count', 'backend', 'updated_at']
    list_filter = ['backend']
    list_select_related = ['research']
    # tokens can hold hundreds of entries; editing them by hand would only
    # desynchronise them from source_hash.
    readonly_fields = ['tokens', 'token_count', 'source_hash']


@admin.register(SemanticVector)
class SemanticVectorAdmin(admin.ModelAdmin):
    list_display = ['research', 'model_name', 'dimension', 'updated_at']
    list_filter = ['model_name']
    list_select_related = ['research']
    readonly_fields = ['dimension', 'source_hash']
    exclude = ['vector_blob']


@admin.register(SimilarityLog)
class SimilarityLogAdmin(admin.ModelAdmin):
    list_display = [
        'user', 'short_query', 'mode', 'tfidf_variant', 'top_score', 'created_at',
    ]
    list_filter = ['mode', 'tfidf_variant', 'degraded', 'created_at']
    search_fields = ['query_title', 'user__email']
    list_select_related = ['user']
    readonly_fields = [f.name for f in SimilarityLog._meta.fields]

    @admin.display(description='Query', ordering='query_title')
    def short_query(self, obj):
        return obj.query_title[:70]

    def has_add_permission(self, request):
        # Logs are an audit trail written by the comparison endpoint.
        return False

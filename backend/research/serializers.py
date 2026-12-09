"""Research serializers."""

from __future__ import annotations

from rest_framework import serializers

from engine import config as engine_config
from engine.errors import EngineConfigurationError

from .models import RECYCLE_BIN_DAYS, ResearchArchive, SimilarityLog


class RecycleBinSerializer(serializers.ModelSerializer):
    """A study in the recycle bin, with who removed it and when it expires."""

    added_by_email = serializers.SerializerMethodField()
    deleted_by_email = serializers.SerializerMethodField()
    expires_at = serializers.SerializerMethodField()

    class Meta:
        model = ResearchArchive
        fields = [
            'id', 'title', 'abstract', 'publication_year', 'added_by_email',
            'deleted_at', 'deleted_by_email', 'expires_at',
        ]
        read_only_fields = fields

    def get_added_by_email(self, obj) -> str:
        return obj.added_by.email if obj.added_by_id else 'System'

    def get_deleted_by_email(self, obj) -> str:
        return obj.deleted_by.email if obj.deleted_by_id else '—'

    def get_expires_at(self, obj):
        from datetime import timedelta  # noqa: PLC0415

        return (obj.deleted_at + timedelta(days=RECYCLE_BIN_DAYS)).isoformat() if obj.deleted_at else None


class ResearchArchiveSerializer(serializers.ModelSerializer):
    """Read serializer for an archived study."""

    added_by_email = serializers.SerializerMethodField()
    is_indexed = serializers.BooleanField(read_only=True)
    token_count = serializers.SerializerMethodField()
    domain_label = serializers.CharField(read_only=True)
    technique_label = serializers.CharField(read_only=True)
    domain_accent = serializers.SerializerMethodField()

    class Meta:
        model = ResearchArchive
        fields = [
            'id', 'title', 'abstract', 'added_by_email', 'is_indexed',
            'token_count', 'publication_year',
            'research_domain', 'domain_label', 'domain_accent',
            'domain_confidence', 'research_technique', 'technique_label',
            'created_at', 'updated_at',
        ]
        read_only_fields = fields

    def get_domain_accent(self, obj) -> str:
        from engine.taxonomy import AXIS_DOMAIN, accent_for  # noqa: PLC0415

        return accent_for(obj.research_domain, AXIS_DOMAIN)

    def to_representation(self, obj):
        """
        Report the fields under the viewer's chosen classification method.

        The list view passes a ``label_set`` in the context when the viewer has
        picked a method other than the default; the stored labels are left as
        they are and only this response shows the previewed ones.
        """
        data = super().to_representation(obj)
        label_set = self.context.get('label_set')
        label = label_set.label_of(obj.id) if label_set is not None else None
        if label is None:
            return data

        from engine.taxonomy import (  # noqa: PLC0415
            AXIS_DOMAIN, AXIS_TECHNIQUE, accent_for, label_for,
        )

        data.update(
            research_domain=label.domain,
            domain_label=label_for(label.domain, AXIS_DOMAIN),
            domain_accent=accent_for(label.domain, AXIS_DOMAIN),
            domain_confidence=label.domain_confidence,
            research_technique=label.technique,
            technique_label=label_for(label.technique, AXIS_TECHNIQUE),
        )
        return data

    def get_added_by_email(self, obj) -> str:
        # A record loaded from the SQL seed has added_by = NULL. The old
        # serializer declared default='System' on a CharField sourced through a
        # relation, which DRF does not apply when the relation itself is null.
        return obj.added_by.email if obj.added_by_id else 'System'

    def get_token_count(self, obj) -> int:
        index = getattr(obj, 'lexical_index', None)
        return index.token_count if index else 0


class ResearchWriteSerializer(serializers.ModelSerializer):
    """
    Create and update serializer.

    Handles both, so the two paths cannot drift in validation. The previous code
    reused a create-only serializer for updates.
    """

    class Meta:
        model = ResearchArchive
        fields = ['title', 'abstract', 'publication_year']

    def validate_title(self, value: str) -> str:
        title = ' '.join(value.split())
        if len(title) < 10:
            raise serializers.ValidationError(
                'A research title must be at least 10 characters.'
            )

        # Enforce the uniqueness constraint here so the client receives a 400
        # with a useful message rather than a 500 from an IntegrityError.
        duplicate = ResearchArchive.objects.filter(
            title_hash=ResearchArchive.hash_title(title)
        )
        if self.instance is not None:
            duplicate = duplicate.exclude(pk=self.instance.pk)
        if duplicate.exists():
            raise serializers.ValidationError(
                'A study with this title is already in the archive.'
            )
        return title

    def validate_abstract(self, value: str) -> str:
        abstract = value.strip()
        if len(abstract) < 50:
            raise serializers.ValidationError(
                'An abstract must be at least 50 characters to be worth '
                'indexing.'
            )
        return abstract


class SimilarityQuerySerializer(serializers.Serializer):
    """
    Comparison input.

    Field limits derive from ``SIMILARITY_ENGINE['MAX_INPUT_CHARS']`` rather than
    being hardcoded. Previously the serializer capped the title at 1000 and the
    other fields at 5000 while the sanitiser capped at 10000 -- three limits, none
    reconciled, so text could pass validation and then be silently truncated
    before scoring.

    ``preset`` selects which scoring combination to run. It is optional; without
    it the comparison uses whatever ``SIMILARITY_ENGINE`` in settings specifies,
    so existing callers are unaffected. Only an administrator may name a
    non-default preset; the view enforces that after validation. Whichever combination runs is recorded
    on the resulting log row, which is what keeps stored history interpretable
    now that the choice can differ per request.
    """

    title = serializers.CharField(trim_whitespace=True)
    background = serializers.CharField(
        required=False, allow_blank=True, default='', trim_whitespace=True
    )
    problem_statement = serializers.CharField(
        required=False, allow_blank=True, default='', trim_whitespace=True
    )
    preset = serializers.CharField(
        required=False, allow_blank=True, default='', trim_whitespace=True
    )
    # Administrator research tools (enforced in the view). The TF-IDF weight α;
    # SBERT takes the rest, β = 1 − α, so the pair always sums to one.
    tfidf_weight = serializers.FloatField(
        required=False, allow_null=True, default=None, min_value=0.0, max_value=1.0
    )
    # An archived study to report wherever it ranks: the anchor of a test pair.
    anchor_id = serializers.IntegerField(
        required=False, allow_null=True, default=None, min_value=1
    )
    # How many closest studies to return, in place of the configured TOP_K.
    top_k = serializers.IntegerField(
        required=False, allow_null=True, default=None, min_value=1, max_value=50
    )

    def validate_preset(self, value: str) -> str:
        """
        Reject an unknown preset here rather than deep in the engine.

        A bad key becomes a 400 naming the valid options, instead of a 500 from
        a lookup failure several layers down.
        """
        if not value:
            return ''
        try:
            engine_config.resolve_preset(value)
        except EngineConfigurationError as exc:
            raise serializers.ValidationError(exc.message) from exc
        return value.strip().lower()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        limit = engine_config.resolve().max_input_chars
        self.fields['title'].max_length = limit
        self.fields['background'].max_length = limit
        self.fields['problem_statement'].max_length = limit

    def validate_title(self, value: str) -> str:
        if len(value.strip()) < 10:
            raise serializers.ValidationError(
                'Enter a research title of at least 10 characters to analyse.'
            )
        return value

    def validate(self, attrs):
        # Guard the case where every field is whitespace: the engine would raise
        # EmptyQueryError, but a 400 from validation is the clearer answer.
        combined = ' '.join(
            attrs.get(field, '') for field in
            ('title', 'background', 'problem_statement')
        ).strip()
        if not combined:
            raise serializers.ValidationError(
                'Provide text to analyse in at least one field.'
            )
        return attrs


class SimilarityLogSerializer(serializers.ModelSerializer):
    """Read serializer for comparison history."""

    user_email = serializers.CharField(source='user.email', read_only=True)
    domain_label = serializers.SerializerMethodField()

    class Meta:
        model = SimilarityLog
        fields = [
            'id', 'user_email', 'query_title', 'query_background',
            'query_problem_statement', 'mode', 'tfidf_variant', 'degraded',
            'tfidf_weight', 'sbert_weight',
            'research_domain', 'domain_label', 'research_technique',
            'results_json', 'documents_compared', 'top_score', 'created_at',
        ]
        read_only_fields = fields

    def get_domain_label(self, obj) -> str:
        from engine.taxonomy import AXIS_DOMAIN, label_for  # noqa: PLC0415

        return label_for(obj.research_domain, AXIS_DOMAIN)


class SensitivityPairSerializer(serializers.Serializer):
    """One controlled test pair: an archived anchor and a proposal written from it."""

    pair_id = serializers.CharField(max_length=40)
    scenario = serializers.ChoiceField(
        choices=('lexical', 'paraphrase', 'technique', 'control')
    )
    anchor_id = serializers.IntegerField(min_value=1)
    title = serializers.CharField(trim_whitespace=True)
    background = serializers.CharField(
        required=False, allow_blank=True, default='', trim_whitespace=True
    )
    problem_statement = serializers.CharField(
        required=False, allow_blank=True, default='', trim_whitespace=True
    )


class SensitivityRequestSerializer(serializers.Serializer):
    """
    A sensitivity analysis run.

    ``splits`` defaults to the three compared in the manuscript. Each pair is
    checked here only for shape; that the weights sum to one is checked by the
    engine, with the same rule the configured default obeys.
    """

    pairs = SensitivityPairSerializer(many=True, allow_empty=False, max_length=200)
    splits = serializers.ListField(
        child=serializers.ListField(
            child=serializers.FloatField(min_value=0.0, max_value=1.0),
            min_length=2, max_length=2,
        ),
        required=False, min_length=1, max_length=21,
    )
    variant = serializers.ChoiceField(
        choices=engine_config.VARIANTS, required=False,
    )

"""Research views: archive CRUD, similarity comparison, history, engine status."""

from __future__ import annotations

import collections
import logging
from datetime import timedelta

from django.core.cache import cache
from django.db import transaction
from django.utils import timezone
from rest_framework import generics, permissions, status
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsAdmin, IsFacultyOrAdmin, can_choose_engine
from engine import config as engine_config
from engine.errors import EngineConfigurationError, EngineError
from engine.preprocessor import preprocessor
from engine.sbert_engine import get_sbert_engine
from engine.similarity import SCORE_BANDS, Document, similarity_engine
from engine.taxonomy import AXIS_DOMAIN, AXIS_TECHNIQUE, describe_taxonomy, label_for
from engine.tfidf import available_variants

from . import field_labels
from .indexing import classify_research, index_health, index_research, load_documents
from .models import RECYCLE_BIN_DAYS, ResearchArchive, SimilarityLog
from .trends import compute_trends
from .serializers import (
    RecycleBinSerializer,
    ResearchArchiveSerializer,
    ResearchWriteSerializer,
    SensitivityRequestSerializer,
    SimilarityLogSerializer,
    SimilarityQuerySerializer,
)

logger = logging.getLogger(__name__)


# ── Archive CRUD ────────────────────────────────────────────────────────────

def _engine_choice_denied(request, preset_key: str | None) -> Response | None:
    """
    Refuse a non-default method from anyone but an administrator.

    Naming the default explicitly is allowed for every role, since it changes
    nothing. Enforced here rather than only by hiding the selector, so a
    hand-written request cannot get round it.
    """
    if (
        preset_key
        and not field_labels.is_default(preset_key)
        and not can_choose_engine(request.user)
    ):
        return Response(
            {
                'code': 'admin_only',
                'detail': 'Only an administrator can change the scoring or '
                          'classification method.',
            },
            status=status.HTTP_403_FORBIDDEN,
        )
    return None


def _preset_param(request) -> tuple[str | None, Response | None]:
    """
    Read and validate an optional ``?preset=`` classification method.

    Returns ``(key, None)``, or ``(None, error_response)`` for a key that is not
    one of the offered presets (400), or a non-default key from an account that
    is not an administrator (403).
    """
    key = request.query_params.get('preset', '').strip().lower()
    if key and key not in engine_config.PRESET_BY_KEY:
        return None, Response(
            {
                'code': 'unknown_preset',
                'detail': f'Unknown classification method {key!r}.',
                'valid': list(engine_config.PRESET_BY_KEY),
            },
            status=status.HTTP_400_BAD_REQUEST,
        )
    denied = _engine_choice_denied(request, key)
    if denied is not None:
        return None, denied
    return key or None, None


class ResearchListView(generics.ListAPIView):
    """
    List archived studies. Any authenticated user may read.

    ``?preset=`` shows each study's fields, and filters by domain or technique,
    as that classification method would assign them. The stored labels are
    unchanged; see :mod:`research.field_labels`.
    """

    serializer_class = ResearchArchiveSerializer
    permission_classes = [permissions.IsAuthenticated]

    #: The previewed fields for this request, or None for the stored ones.
    label_set = None

    def list(self, request, *args, **kwargs):
        preset_key, error = _preset_param(request)
        if error is not None:
            return error
        try:
            if not field_labels.is_default(preset_key):
                self.label_set = field_labels.labels_for(preset_key)
        except EngineError as exc:
            return Response(exc.as_payload(), status=exc.status_code)
        return super().list(request, *args, **kwargs)

    def get_serializer_context(self):
        context = super().get_serializer_context()
        context['label_set'] = self.label_set
        return context

    def _ids_where(self, attribute: str, key: str) -> list[int]:
        """Record ids whose previewed field on one axis equals ``key``."""
        return [
            record_id for record_id, label in self.label_set.labels.items()
            if getattr(label, attribute) == key
        ]

    def get_queryset(self):
        # select_related feeds the indexed flag without a query per row.
        queryset = ResearchArchive.objects.select_related(
            'added_by', 'lexical_index'
        )
        params = self.request.query_params

        # Every word typed must appear in the title, in any order and ignoring
        # case, so "QR Code point of sale" finds "...a QR-Code Point of Sale
        # System...". Matching the whole text as one exact phrase missed titles
        # whenever the punctuation or word order differed.
        search = params.get('search', '').strip()
        for word in search.split():
            word = word.strip('.,;:!?()[]"\'“”‘’')
            if word:
                queryset = queryset.filter(title__icontains=word)

        # Field filters, so the trend cards on the home screen can link
        # straight into the studies behind a statistic.
        domain = params.get('domain', '').strip()
        if domain:
            queryset = (
                queryset.filter(id__in=self._ids_where('domain', domain))
                if self.label_set is not None
                else queryset.filter(research_domain=domain)
            )

        technique = params.get('technique', '').strip()
        if technique:
            queryset = (
                queryset.filter(id__in=self._ids_where('technique', technique))
                if self.label_set is not None
                else queryset.filter(research_technique=technique)
            )

        return queryset


class ResearchDetailView(generics.RetrieveAPIView):
    serializer_class = ResearchArchiveSerializer
    permission_classes = [permissions.IsAuthenticated]
    queryset = ResearchArchive.objects.select_related('added_by', 'lexical_index')


class ResearchCreateView(generics.CreateAPIView):
    """Faculty and administrators add a study, which is indexed on save."""

    serializer_class = ResearchWriteSerializer
    permission_classes = [IsFacultyOrAdmin]

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        with transaction.atomic():
            research = serializer.save(added_by=request.user)
            outcome = index_research(research)

        # Classify after the transaction commits: an unclassified record is
        # still fully usable for comparison, so a classifier problem must not
        # roll back a study that saved and indexed correctly. Without this the
        # record would carry no domain until classify_fields was next run, and
        # would be missing from the trend statistics in the meantime.
        classify_research(research)
        research.refresh_from_db()

        payload = ResearchArchiveSerializer(research).data
        payload['indexing'] = {
            'lexical': outcome.lexical,
            'semantic': outcome.semantic,
            'token_count': outcome.token_count,
            'notes': outcome.notes,
        }
        return Response(payload, status=status.HTTP_201_CREATED)


#: Rows accepted in one bulk request. Each row costs a full preprocessing pass
#: and an SBERT encode, so an unbounded list would hold a worker for minutes and
#: time out behind a proxy. A larger archive is loaded in successive batches.
MAX_BULK_ROWS = 100


class ResearchBulkCreateView(APIView):
    """
    Add many studies in one request.

    Rows are independent: a row that is malformed or already in the archive is
    reported and skipped, and the rest are still saved. Failing the whole batch
    on one bad row is the wrong behaviour for an import, because the person
    pasting sixty titles would have to find the offending one with no help.

    Classification runs once at the end rather than per row. It is
    corpus-relative, so doing it inside the loop would reload and refit the
    whole archive for every record.
    """

    permission_classes = [IsFacultyOrAdmin]

    def post(self, request):
        rows = request.data.get('records')
        if not isinstance(rows, list) or not rows:
            return Response(
                {'detail': 'Send a non-empty "records" list.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if len(rows) > MAX_BULK_ROWS:
            return Response(
                {'detail': f'At most {MAX_BULK_ROWS} studies per request; '
                           f'{len(rows)} were sent. Split the list and import '
                           f'it in batches.'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        results: list[dict] = []
        created: list[ResearchArchive] = []
        # Titles already accepted in *this* batch. The serializer checks the
        # database, which cannot see a duplicate that arrived two rows earlier.
        seen: dict[str, int] = {}

        for position, raw in enumerate(rows, start=1):
            if not isinstance(raw, dict):
                results.append({
                    'row': position, 'status': 'invalid', 'title': '',
                    'errors': {'detail': ['Each row must be an object.']},
                })
                continue

            title = ' '.join(str(raw.get('title', '')).split())
            digest = ResearchArchive.hash_title(title) if title else ''
            if digest and digest in seen:
                results.append({
                    'row': position, 'status': 'duplicate', 'title': title,
                    'detail': f'Same title as row {seen[digest]} in this batch.',
                })
                continue

            serializer = ResearchWriteSerializer(data=raw)
            if not serializer.is_valid():
                errors = serializer.errors
                already = 'already in the archive' in str(errors.get('title', ''))
                results.append({
                    'row': position,
                    'status': 'duplicate' if already else 'invalid',
                    'title': title,
                    **({'detail': 'Already in the archive.'} if already
                       else {'errors': errors}),
                })
                continue

            try:
                with transaction.atomic():
                    research = serializer.save(added_by=request.user)
                    outcome = index_research(research)
            except Exception as exc:  # noqa: BLE001 - one row must not end the batch
                logger.exception('Bulk import failed on row %s', position)
                results.append({
                    'row': position, 'status': 'failed', 'title': title,
                    'errors': {'detail': [str(exc)]},
                })
                continue

            seen[digest] = position
            created.append(research)
            results.append({
                'row': position, 'status': 'created', 'id': research.id,
                'title': research.title, 'token_count': outcome.token_count,
                'semantic': outcome.semantic,
            })

        # The trends cache is keyed on the archive's row count and timestamps,
        # so these inserts invalidate it without an explicit eviction here.
        if created:
            self._classify(created, results)

        counts = collections.Counter(item['status'] for item in results)
        return Response(
            {
                'created': counts['created'],
                'duplicate': counts['duplicate'],
                'invalid': counts['invalid'],
                'failed': counts['failed'],
                'results': results,
            },
            status=status.HTTP_201_CREATED if counts['created']
            else status.HTTP_200_OK,
        )

    @staticmethod
    def _classify(created, results) -> None:
        """Classify the new records against the archive, loading it once."""
        try:
            corpus = load_documents()
        except Exception:  # noqa: BLE001 - classification is not load-bearing
            logger.exception('Bulk import could not load the corpus to classify')
            return

        by_id = {item.get('id'): item for item in results if item.get('id')}
        for research in created:
            outcome, domain, technique = classify_research(research, corpus=corpus)
            row = by_id.get(research.id)
            if row is not None:
                row['classification'] = outcome
                row['domain'] = domain
                row['technique'] = technique


class ResearchUpdateView(generics.UpdateAPIView):
    """Faculty and administrators edit a study, which is then re-indexed."""

    serializer_class = ResearchWriteSerializer
    permission_classes = [IsFacultyOrAdmin]
    queryset = ResearchArchive.objects.all()

    def perform_update(self, serializer):
        with transaction.atomic():
            research = serializer.save()
            # Forced: the text changed, so cached tokens and embeddings are
            # stale even though the hash check would catch it anyway.
            index_research(research, force=True)
        # The same argument applies to the stored classification: edited text
        # can belong to a different field than the text it replaced.
        classify_research(research)


class ResearchDeleteView(generics.DestroyAPIView):
    """
    Remove a study from the archive.

    Faculty and administrators, matching the rest of archive management: a role
    trusted to add and edit records is trusted to withdraw one. Restricting
    deletion to administrators alone left faculty able to replace a record's
    entire contents through the update endpoint but not to remove it, which is
    a distinction without a difference.
    """

    permission_classes = [IsFacultyOrAdmin]
    queryset = ResearchArchive.objects.all()

    def perform_destroy(self, instance):
        """Move the study to the recycle bin rather than deleting it."""
        instance.deleted_at = timezone.now()
        instance.deleted_by = self.request.user
        instance.save(update_fields=['deleted_at', 'deleted_by', 'updated_at'])


# ── Recycle bin ─────────────────────────────────────────────────────────────

def _purge_expired_bin() -> int:
    """Permanently delete studies that have been in the bin past the limit."""
    cutoff = timezone.now() - timedelta(days=RECYCLE_BIN_DAYS)
    deleted, _ = ResearchArchive.all_objects.filter(deleted_at__lt=cutoff).delete()
    return deleted


class RecycleBinListView(generics.ListAPIView):
    """Studies removed from the archive and still restorable."""

    serializer_class = RecycleBinSerializer
    permission_classes = [IsFacultyOrAdmin]

    def get_queryset(self):
        _purge_expired_bin()
        return (ResearchArchive.all_objects
                .filter(deleted_at__isnull=False)
                .select_related('added_by', 'deleted_by')
                .order_by('-deleted_at'))

    def list(self, request, *args, **kwargs):
        response = super().list(request, *args, **kwargs)
        response.data['retention_days'] = RECYCLE_BIN_DAYS
        return response


def _binned_or_404(pk):
    return generics.get_object_or_404(
        ResearchArchive.all_objects.filter(deleted_at__isnull=False), pk=pk
    )


class RecycleBinRestoreView(APIView):
    """Put a removed study back into the archive."""

    permission_classes = [IsFacultyOrAdmin]

    def post(self, request, pk):
        research = _binned_or_404(pk)
        # Another study with the same title may have been added meanwhile.
        if ResearchArchive.objects.filter(title_hash=research.hash_title(research.title)).exists():
            return Response(
                {'code': 'duplicate_title',
                 'detail': 'A study with this title is already in the archive, so this '
                           'one cannot be restored. Remove or rename the other first.'},
                status=status.HTTP_409_CONFLICT,
            )
        research.deleted_at = None
        research.deleted_by = None
        research.save(update_fields=['deleted_at', 'deleted_by', 'updated_at'])
        # Make sure its index is current; normally this finds nothing to do.
        index_research(research)
        return Response(ResearchArchiveSerializer(research).data)


class RecycleBinPurgeView(APIView):
    """Delete a removed study for good, with its stored index."""

    permission_classes = [IsFacultyOrAdmin]

    def delete(self, request, pk):
        _binned_or_404(pk).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


# ── Similarity comparison ───────────────────────────────────────────────────

class SimilarityCompareView(APIView):
    """
    Compare a proposal against the archive.

    An administrator can choose the scoring combination per request through
    ``preset``, one of the keys listed by the engine-configuration endpoint.
    Students and faculty always run the configured default; a non-default
    preset from them is refused with a 403. Omitting it falls back to
    ``SIMILARITY_ENGINE`` in ``settings.py``.

    A score is only meaningful against a known configuration, so whichever
    combination ran is written onto the log row. That is what keeps the stored
    history interpretable now that the choice varies between comparisons.
    """

    permission_classes = [permissions.IsAuthenticated]
    # Comparison is the expensive endpoint; throttle it separately from auth.
    throttle_scope = 'compare'

    def post(self, request):
        serializer = SimilarityQuerySerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        denied = _engine_choice_denied(request, data.get('preset'))
        if denied is not None:
            return denied

        # Research tools: a custom weight split and a tracked anchor study are
        # administrator-only, like the method selection they belong with.
        tfidf_weight = data.get('tfidf_weight')
        anchor_id = data.get('anchor_id')
        top_k = data.get('top_k')
        is_admin = can_choose_engine(request.user)
        if not is_admin and any(v is not None for v in (tfidf_weight, anchor_id, top_k)):
            return Response(
                {'code': 'admin_only',
                 'detail': 'Only an administrator can set the weighting coefficients, '
                           'track an anchor study or change the number of results.'},
                status=status.HTTP_403_FORBIDDEN,
            )

        # The serializer has already rejected an unknown key, so this cannot
        # raise here.
        mode, variant = (
            engine_config.resolve_preset(data['preset'])
            if data.get('preset') else (None, None)
        )

        weights = None
        if tfidf_weight is not None:
            if (mode or engine_config.resolve().mode) != engine_config.MODE_HYBRID:
                return Response(
                    {'code': 'weights_need_hybrid',
                     'detail': 'Weighting coefficients apply only to a hybrid '
                               'configuration, which combines TF-IDF and SBERT.'},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            alpha = round(float(tfidf_weight), 4)
            weights = (alpha, round(1.0 - alpha, 4))

        documents = load_documents()

        try:
            results = similarity_engine.compare(
                query_title=data['title'],
                query_background=data.get('background', ''),
                query_problem=data.get('problem_statement', ''),
                documents=documents,
                mode=mode,
                variant=variant,
                weights=weights,
                top_k=top_k,
                track_ids=[anchor_id] if anchor_id is not None else None,
                # An administrator sees every shared term, so the listed
                # contributions add up to the TF-IDF cosine with no remainder.
                explain_terms=None if is_admin else 10,
            )
        except EngineError as exc:
            # Typed engine failures carry their own status: an empty archive is
            # a 400, an unavailable component a 503. Only genuinely unexpected
            # exceptions become 500s.
            logger.warning('Similarity comparison failed: %s', exc.message)
            return Response(exc.as_payload(), status=exc.status_code)

        if anchor_id is not None and not results['tracked']:
            results['warnings'].append(f'Study #{anchor_id} is not in the archive, so it could not be tracked.')

        engine_meta = results['engine']
        results['classification'] = self._classify_query(data, results, documents)
        self._log(request, data, results, engine_meta)
        if not request.user.is_faculty:
            results = self._student_view(results)
        return Response(results)

    @staticmethod
    def _student_view(results) -> dict:
        """
        The result as a student sees it: the verdict without the workings.

        A student needs to know which archived studies resemble the proposal,
        how closely and what to do about it -- the percentage, its band and the
        band's guidance. The component cosines, weights, formulas, per-term
        tables and preprocessing record answer a question about how the engine
        works, which is staff business, so they are left out of the response
        rather than merely hidden by the interface. In their place each result
        names the words the two texts share, most influential first, which says
        why it matched in terms a student can act on.
        """
        def plain(item):
            terms = (item.get('tfidf_breakdown') or {}).get('tfidf_weights', {}).get('terms', [])
            scores = item['scores']
            return {
                'rank': item['rank'],
                'research_id': item['research_id'],
                'title': item['title'],
                'abstract': item['abstract'],
                'scores': {
                    'total_score': scores['total_score'],
                    'total_percentage': scores['total_percentage'],
                    'interpretation': scores['interpretation'],
                },
                'common_terms': [entry['term'] for entry in terms[:8]],
            }

        engine = results['engine']
        return {
            # Enough to say which configuration scored it, not how it works.
            'engine': {key: engine.get(key) for key in (
                'preset', 'mode', 'mode_label', 'tfidf_variant', 'degraded',
            )},
            'results': [plain(item) for item in results['results']],
            'tracked': [],
            'total_documents_compared': results['total_documents_compared'],
            'classification': results.get('classification'),
            # The engine's own warnings name its components; one plain notice
            # carries the part a student needs.
            'warnings': (
                ['Part of the check could not run just now, so these results may '
                 'be less complete than usual.']
                if results['warnings'] else []
            ),
        }

    @staticmethod
    def _classify_query(data, results, documents) -> dict | None:
        """
        Place the submitted proposal on the taxonomy.

        Two things come out of this. The student is told which research domain
        their proposal reads as, which is useful on its own. And the archived
        answer becomes demand-side evidence: the archive shows what has already
        been studied, these show what is being proposed now, and comparing the
        two is what the trend statistics are built on.

        Best-effort: a classification failure must not cost the user an analysis
        that already succeeded.
        """
        from engine.classifier import field_classifier  # noqa: PLC0415

        try:
            # processed_text is the token stream joined by spaces, so splitting
            # it recovers exactly the tokens the lexical score was computed from.
            tokens = (results.get('preprocessing', {})
                      .get('processed_text', '') or '').split()
            if not tokens:
                return None

            query_doc = Document(
                id=-1,                      # never collides with an archive id
                title=data['title'],
                abstract=data.get('background', ''),
                tokens=tokens,
            )
            outcome = field_classifier.classify_one(query_doc, documents)
        except Exception:
            logger.exception('Query classification failed')
            return None

        return {
            'domain': {
                **outcome.domain.as_dict(),
                'label': label_for(outcome.domain.field_key, AXIS_DOMAIN),
            },
            'technique': {
                **outcome.technique.as_dict(),
                'label': label_for(outcome.technique.field_key, AXIS_TECHNIQUE),
            },
        }

    @staticmethod
    def _log(request, data, results, engine_meta) -> None:
        """
        Archive the comparison.

        Wrapped: a logging failure must not discard a successful analysis the
        user is waiting for.
        """
        try:
            summaries = SimilarityLog.summarize(results['results'])
            classification = results.get('classification') or {}
            SimilarityLog.objects.create(
                user=request.user,
                query_title=data['title'],
                query_background=data.get('background', ''),
                query_problem_statement=data.get('problem_statement', ''),
                mode=engine_meta['mode'],
                # None in semantic-only mode, where no variant takes part; the
                # column is not nullable, and None made the whole log row fail.
                tfidf_variant=engine_meta['tfidf_variant'] or '',
                degraded=engine_meta['degraded'],
                # The weights that actually scored it: an administrator may have
                # changed them, and the same query scores differently under each.
                tfidf_weight=engine_meta['weights']['tfidf'],
                sbert_weight=engine_meta['weights']['sbert'],
                research_domain=classification.get('domain', {}).get('field', ''),
                research_technique=classification.get('technique', {}).get('field', ''),
                domain_confidence=classification.get('domain', {}).get('confidence', 0.0),
                results_json=summaries,
                documents_compared=results['total_documents_compared'],
                top_score=(summaries[0]['total_score'] if summaries else 0.0),
            )
        except Exception:
            logger.exception('Failed to archive similarity log')


# ── Engine status ───────────────────────────────────────────────────────────

class EngineConfigView(APIView):
    """
    Report the active engine configuration, read-only.

    Exists so the interface can state which mode and which TF-IDF variant
    produced the numbers on screen, and warn up front when semantic scoring is
    offline instead of letting the user find out by running an analysis.
    Read-only by design: switching is a ``settings.py`` decision.
    """

    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        cfg = engine_config.resolve()
        payload = {
            'active': cfg.describe(),
            # Every combination the interface may offer, so the selector and
            # this endpoint cannot disagree about what exists.
            'presets': engine_config.describe_presets(),
            'variants': available_variants(),
            'components': {
                'tfidf': {'component': 'tfidf', 'available': True, 'reason': None},
                'sbert': get_sbert_engine().availability(),
            },
            'preprocessing_backend': preprocessor.backend,
            'score_bands': [
                {'threshold': t, 'band': b, 'label': label, 'guidance': guidance}
                for t, b, label, guidance in SCORE_BANDS
            ],
            'configuration_hint': (
                "Set MODE and TFIDF_VARIANT in SIMILARITY_ENGINE in "
                "backend/config/settings.py, then restart the server."
            ),
        }
        if request.user.is_staff or request.user.role == 'admin':
            # Index coverage is operational detail; only staff act on it.
            payload['index_health'] = index_health()
        return Response(payload)


# ── Sensitivity analysis ────────────────────────────────────────────────────

class SensitivityAnalysisView(APIView):
    """
    Run the controlled test dataset under several hybrid weight splits.

    Administrators only, enforced by the permission class, so a student or
    faculty request is refused before any scoring runs. The response reports,
    per split, the mean anchor score in each scenario and the separation gap
    (paraphrase mean minus control mean); see :mod:`research.sensitivity`.

    Measuring only: the configured weights are not changed, and the run is not
    written to anyone's comparison history.
    """

    permission_classes = [IsAdmin]
    # Thirty pairs is thirty comparisons' worth of work.
    throttle_scope = 'compare'

    def post(self, request):
        from .sensitivity import DEFAULT_SPLITS, TestPair, run_sensitivity  # noqa: PLC0415

        serializer = SensitivityRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        pairs = [TestPair(**pair) for pair in data['pairs']]
        splits = [tuple(split) for split in data.get('splits') or DEFAULT_SPLITS]
        try:
            result = run_sensitivity(pairs, splits, variant=data.get('variant'))
        except ValueError as exc:
            return Response(
                {'code': 'invalid_dataset', 'detail': str(exc)},
                status=status.HTTP_400_BAD_REQUEST,
            )
        except EngineConfigurationError as exc:
            # A split that is negative or does not sum to one: the request's
            # fault, not the server's.
            return Response(
                {'code': 'invalid_split', 'detail': exc.message},
                status=status.HTTP_400_BAD_REQUEST,
            )
        except EngineError as exc:
            return Response(exc.as_payload(), status=exc.status_code)
        return Response(result)


# ── Research trends ─────────────────────────────────────────────────────────

class TrendsView(APIView):
    """
    Research trend statistics for the home screen.

    By default this reads the classifications stored on each record, so it is a
    count rather than a re-run of the classifier. ``?preset=`` counts the fields
    as another classification method would assign them instead; that preview
    runs the classifier once and is cached until the archive changes. The other
    expensive part is the distinctive-terms calculation, which fits the TF-IDF
    index once; pass ``?terms=false`` to skip it.

    The response is cached briefly. The archive changes rarely, the numbers are
    identical for every user, and this is the first request every signed-in user
    makes -- so recomputing it per visit is wasted work.
    """

    permission_classes = [permissions.IsAuthenticated]

    #: Short enough that adding a study is reflected almost immediately, long
    #: enough to absorb a burst of page loads.
    CACHE_SECONDS = 120

    def get(self, request):
        include_terms = request.query_params.get('terms', 'true').lower() != 'false'
        preset_key, error = _preset_param(request)
        if error is not None:
            return error

        # ``?preset=`` counts the fields as that classification method would
        # assign them. The default preset reads the stored labels directly.
        try:
            label_set = field_labels.labels_for(preset_key)
        except EngineError as exc:
            return Response(exc.as_payload(), status=exc.status_code)

        cache_key = self._cache_key(include_terms, label_set.preset['key'])
        payload = cache.get(cache_key)
        if payload is None:
            payload = compute_trends(include_terms=include_terms, label_set=label_set)
            cache.set(cache_key, payload, self.CACHE_SECONDS)

        payload['taxonomy'] = describe_taxonomy()
        payload['method'] = label_set.describe()
        return Response(payload)

    @staticmethod
    def _cache_key(include_terms: bool, preset_key: str) -> str:
        """
        Key the cache on the archive's state and the classification method.

        Including the archive stamp means re-seeding, adding a study or
        re-running the classifier invalidates the entry immediately, instead of
        leaving stale statistics on screen for the rest of the window.
        """
        return (
            f'research-trends-{preset_key}-{int(include_terms)}-'
            f'{field_labels.archive_stamp()}'
        )


# ── History ─────────────────────────────────────────────────────────────────

class SimilarityLogListView(generics.ListAPIView):
    """
    The signed-in account's own comparison history.

    Scoped to the requester whatever their role, administrators included. This
    endpoint backs the screen the navigation calls "My history", and a page
    with that name listing other people's queries is both surprising and a
    needless disclosure: a comparison query is an unsubmitted research idea,
    which is exactly what someone expects to keep to themselves until they
    propose it. Administrators previously saw every account here, so the label
    and the behaviour disagreed.

    Scoping in the queryset rather than in the interface is deliberate. Hiding
    the other accounts' rows in the client would still send them over the wire,
    where anyone can read them in the network tab.
    """

    serializer_class = SimilarityLogSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return (
            SimilarityLog.objects
            .select_related('user')
            .filter(user=self.request.user)
        )

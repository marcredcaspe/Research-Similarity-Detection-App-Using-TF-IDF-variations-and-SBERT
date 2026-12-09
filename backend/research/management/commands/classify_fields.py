"""
Classify every archived study into a research domain and technique.

Classification is corpus-relative, so this fits the index once and classifies the
whole archive in a single pass -- far cheaper than classifying record by record.
Run it after seeding, after importing the SQL archive, and whenever the taxonomy
in ``engine/taxonomy.py`` changes.

Usage::

    python manage.py classify_fields
    python manage.py classify_fields --force          # re-classify everything
    python manage.py classify_fields --lexical-only   # skip SBERT
    python manage.py classify_fields --dry-run        # report, write nothing
    python manage.py classify_fields --explain 42     # why record 42 landed there
"""

from __future__ import annotations

from collections import Counter

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone

from engine.classifier import field_classifier
from engine.taxonomy import AXIS_DOMAIN, AXIS_TECHNIQUE, UNCLASSIFIED, label_for
from research.indexing import load_documents
from research.models import ResearchArchive


class Command(BaseCommand):
    help = 'Classify archived studies into research domains and techniques.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--force', action='store_true',
            help='Re-classify records that already have a classification.',
        )
        parser.add_argument(
            '--lexical-only', action='store_true',
            help='Skip the SBERT signal. Use when sentence-transformers is '
                 'unavailable, or to compare classifications with and without it.',
        )
        parser.add_argument(
            '--dry-run', action='store_true',
            help='Report what would change without writing anything.',
        )
        parser.add_argument(
            '--explain', type=int, metavar='ID',
            help='Show the full affinity breakdown for one record and exit.',
        )

    def handle(self, *args, **options):
        total = ResearchArchive.objects.count()
        if not total:
            raise CommandError(
                'The archive is empty. Run "python manage.py seed_data" first.'
            )

        self.stdout.write('Loading the archive...')
        documents = load_documents()

        missing_tokens = sum(1 for doc in documents if not doc.tokens)
        if missing_tokens:
            self.stdout.write(self.style.WARNING(
                f'  {missing_tokens} record(s) have no stored token index and '
                'will be preprocessed now. Run "python manage.py reindex" to '
                'avoid repeating that work.'
            ))

        self.stdout.write(
            f'Classifying {total} record(s) against the taxonomy'
            + (' (lexical only)...' if options['lexical_only'] else '...')
        )
        results = field_classifier.classify(
            documents, use_semantic=not options['lexical_only']
        )
        by_id = {doc.id: result for doc, result in zip(documents, results)}

        if options['explain'] is not None:
            self._explain(options['explain'], by_id)
            return

        written = self._persist(by_id, options['force'], options['dry_run'])
        self._report(results, written, total, options['dry_run'])

    # ── Persistence ────────────────────────────────────────────────────

    def _persist(self, by_id, force, dry_run) -> int:
        """Write classifications, skipping already-classified rows unless forced."""
        if dry_run:
            return 0

        queryset = ResearchArchive.objects.all()
        if not force:
            queryset = queryset.filter(classified_at__isnull=True)

        pending = list(queryset.only('id'))
        if not pending:
            return 0

        now = timezone.now()
        updates = []
        for record in pending:
            result = by_id.get(record.id)
            if result is None:
                continue
            record.research_domain = result.domain.field_key
            record.domain_confidence = result.domain.confidence
            record.research_technique = result.technique.field_key
            record.technique_confidence = result.technique.confidence
            record.field_scores = result.as_dict()
            record.classified_at = now
            updates.append(record)

        with transaction.atomic():
            ResearchArchive.objects.bulk_update(
                updates,
                ['research_domain', 'domain_confidence', 'research_technique',
                 'technique_confidence', 'field_scores', 'classified_at'],
                batch_size=200,
            )
        return len(updates)

    # ── Reporting ──────────────────────────────────────────────────────

    def _report(self, results, written, total, dry_run):
        domains = Counter(r.domain.field_key for r in results)
        techniques = Counter(r.technique.field_key for r in results)

        self.stdout.write(self.style.MIGRATE_HEADING('\nResearch domains'))
        self._print_distribution(domains, AXIS_DOMAIN, total)

        self.stdout.write(self.style.MIGRATE_HEADING('\nTechniques'))
        self._print_distribution(techniques, AXIS_TECHNIQUE, total)

        # A small margin means the study sits between two fields. Reporting the
        # count keeps the headline percentages honest.
        straddling = sum(1 for r in results if r.domain.margin < 0.08)
        unclassified = domains.get(UNCLASSIFIED, 0)

        self.stdout.write(self.style.MIGRATE_HEADING('\nConfidence'))
        self.stdout.write(
            f'  {total - unclassified}/{total} assigned a domain; '
            f'{unclassified} left unclassified.'
        )
        self.stdout.write(
            f'  {straddling} record(s) sit close to a second domain and are '
            'reported with a low margin.'
        )

        if dry_run:
            self.stdout.write(self.style.WARNING(
                '\nDry run: nothing was written.'
            ))
        else:
            self.stdout.write(self.style.SUCCESS(
                f'\n{written} record(s) updated.'
            ))
            if written == 0:
                self.stdout.write(
                    'Everything was already classified. Use --force to redo it.'
                )

    def _print_distribution(self, counts, axis, total):
        width = max((len(label_for(k, axis)) for k in counts), default=10)
        for key, count in counts.most_common():
            share = count / total if total else 0
            bar = '#' * max(1, round(share * 40))
            self.stdout.write(
                f'  {label_for(key, axis):<{width}}  {count:>4}  '
                f'{share * 100:>5.1f}%  {bar}'
            )

    def _explain(self, research_id, by_id):
        """Show the full affinity breakdown for one record."""
        try:
            record = ResearchArchive.objects.get(pk=research_id)
        except ResearchArchive.DoesNotExist:
            raise CommandError(f'No archive record with id {research_id}.') from None

        result = by_id.get(research_id)
        if result is None:
            raise CommandError(f'Record {research_id} was not classified.')

        self.stdout.write(self.style.MIGRATE_HEADING(f'\n{record.title}'))

        for assignment, axis in (
            (result.domain, AXIS_DOMAIN), (result.technique, AXIS_TECHNIQUE),
        ):
            self.stdout.write(self.style.MIGRATE_HEADING(f'\n{axis.title()}'))
            self.stdout.write(
                f'  assigned: {label_for(assignment.field_key, axis)}  '
                f'(confidence {assignment.confidence:.3f}, '
                f'margin {assignment.margin:.3f})'
            )
            if assignment.matched_anchors:
                self.stdout.write(
                    f'  anchor terms matched: {", ".join(assignment.matched_anchors)}'
                )
            self.stdout.write('  affinity share by field:')
            for key, score in list(assignment.scores.items())[:6]:
                bar = '#' * max(0, round(score * 50))
                self.stdout.write(
                    f'    {label_for(key, axis):<34} {score:.3f}  {bar}'
                )

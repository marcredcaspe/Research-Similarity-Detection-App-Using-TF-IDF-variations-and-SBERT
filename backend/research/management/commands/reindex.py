"""
Rebuild the stored index for the archive.

This is the command the previous codebase needed and did not have. The 100
records in ``database/ccis_research_seed_100.sql`` are inserted as raw SQL, which
bypasses Django entirely -- so they arrived with no token list and no embedding,
and nothing existed to give them one. Combined with the truncation bug in the old
comparison view, that meant the engine silently compared against only the first
handful of records.

Usage::

    python manage.py reindex                      # index whatever is missing
    python manage.py reindex --force              # rebuild everything
    python manage.py reindex --lexical-only       # no SBERT needed
    python manage.py reindex --semantic-only      # embeddings only
    python manage.py reindex --report-duplicates  # list duplicate titles
"""

from __future__ import annotations

from collections import defaultdict

from django.core.management.base import BaseCommand, CommandError

from research.indexing import index_health, index_research
from research.models import ResearchArchive


class Command(BaseCommand):
    help = 'Rebuild lexical token indexes and SBERT embeddings for the archive.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--force', action='store_true',
            help='Rebuild even when the source text is unchanged.',
        )
        parser.add_argument(
            '--lexical-only', action='store_true',
            help='Only rebuild token lists. Requires no ML dependencies.',
        )
        parser.add_argument(
            '--semantic-only', action='store_true',
            help='Only rebuild SBERT embeddings.',
        )
        parser.add_argument(
            '--report-duplicates', action='store_true',
            help='List archive records sharing a title, and exit.',
        )
        parser.add_argument(
            '--batch-size', type=int, default=50,
            help='Rows fetched per database round trip (default 50).',
        )

    def handle(self, *args, **options):
        if options['lexical_only'] and options['semantic_only']:
            raise CommandError(
                'Pass at most one of --lexical-only and --semantic-only.'
            )

        if options['report_duplicates']:
            self._report_duplicates()
            return

        total = ResearchArchive.objects.count()
        if not total:
            self.stdout.write(self.style.WARNING(
                'The archive is empty. Run "python manage.py seed_data" first.'
            ))
            return

        self._show_health('Before')

        include_semantic = not options['lexical_only']
        if options['semantic_only']:
            self.stdout.write(
                '\nRebuilding embeddings only; token lists left untouched.'
            )
        self.stdout.write(f'\nIndexing {total} record(s)...')

        stats = defaultdict(int)
        failures: list[tuple[int, str]] = []

        queryset = ResearchArchive.objects.select_related(
            'lexical_index', 'semantic_vector'
        ).order_by('id')

        for number, research in enumerate(
            queryset.iterator(chunk_size=options['batch_size']), start=1
        ):
            if options['semantic_only']:
                from research.indexing import _index_semantic  # noqa: PLC0415

                notes: list[str] = []
                text = research.combined_text
                from research.models import LexicalIndex  # noqa: PLC0415

                status, _ = _index_semantic(
                    research, text, LexicalIndex.hash_source(text),
                    options['force'], notes,
                )
                stats[f'semantic_{status}'] += 1
                if status == 'failed':
                    failures.append((research.id, '; '.join(notes)))
            else:
                outcome = index_research(
                    research,
                    force=options['force'],
                    include_semantic=include_semantic,
                )
                stats[f'lexical_{outcome.lexical}'] += 1
                stats[f'semantic_{outcome.semantic}'] += 1
                if 'failed' in (outcome.lexical, outcome.semantic):
                    failures.append((research.id, '; '.join(outcome.notes)))

            if number % 25 == 0 or number == total:
                self.stdout.write(f'  {number}/{total}')

        self._report_stats(stats)

        if failures:
            self.stderr.write(self.style.ERROR(
                f'\n{len(failures)} record(s) failed:'
            ))
            for research_id, note in failures[:20]:
                self.stderr.write(f'  id={research_id}: {note}')

        self._show_health('\nAfter')

    # ── Reporting ──────────────────────────────────────────────────────

    def _report_stats(self, stats):
        self.stdout.write('\nOutcomes:')
        for key in sorted(stats):
            component, _, status = key.partition('_')
            self.stdout.write(f'  {component:<9} {status:<10} {stats[key]}')

        skipped = stats.get('semantic_skipped', 0)
        if skipped:
            self.stdout.write(self.style.WARNING(
                f'\n{skipped} record(s) have no embedding because SBERT is '
                'unavailable.\n'
                "The archive is fully usable in mode='tfidf'. For semantic "
                'scoring:\n'
                '  pip install sentence-transformers\n'
                '  python manage.py reindex --semantic-only'
            ))

    def _show_health(self, label):
        health = index_health()
        self.stdout.write(self.style.MIGRATE_HEADING(f'{label}: index coverage'))
        self.stdout.write(
            f'  {health["total_records"]} record(s); '
            f'{health["lexically_indexed"]} lexical, '
            f'{health["semantically_indexed"]} semantic'
        )
        if health['missing_lexical']:
            self.stdout.write(self.style.WARNING(
                f'  {health["missing_lexical"]} missing a token list'
            ))
        if health['missing_semantic']:
            self.stdout.write(self.style.WARNING(
                f'  {health["missing_semantic"]} missing an embedding'
            ))

    def _report_duplicates(self):
        """
        List records sharing a normalised title.

        ``title_hash`` is indexed but not unique, because adding a UNIQUE
        constraint to an existing archive would have required deleting rows.
        This reports them instead, so the decision of what to remove stays with
        an administrator.
        """
        groups: dict[str, list[ResearchArchive]] = defaultdict(list)
        for record in ResearchArchive.objects.all().only('id', 'title', 'title_hash'):
            key = record.title_hash or ResearchArchive.hash_title(record.title)
            groups[key].append(record)

        duplicates = {k: v for k, v in groups.items() if len(v) > 1}
        if not duplicates:
            self.stdout.write(self.style.SUCCESS(
                'No duplicate titles in the archive.'
            ))
            return

        self.stdout.write(self.style.WARNING(
            f'{len(duplicates)} duplicated title(s):\n'
        ))
        for records in duplicates.values():
            self.stdout.write(f'  "{records[0].title[:78]}"')
            self.stdout.write(
                f'    ids: {", ".join(str(r.id) for r in records)}'
            )
        self.stdout.write(
            '\nDuplicates inflate the document frequency of their shared terms, '
            'which lowers those terms\' IDF and weakens the scores that depend '
            'on them.\nRemove the redundant ids in the Django admin, then run '
            '"python manage.py reindex".'
        )

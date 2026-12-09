"""
Seed accounts and the starter research archive.

Idempotent and repair-capable. The previous version only indexed a paper inside
its ``if created:`` branch, so once a record existed with a missing or broken
index, re-running the command could never fix it -- and the 100 records loaded
from raw SQL were never indexed at all. This command now reconciles the index on
every run.

Usage::

    python manage.py seed_data
    python manage.py seed_data --no-input       # non-interactive passwords
    python manage.py seed_data --lexical-only   # skip SBERT entirely
    python manage.py seed_data --reset-passwords
"""

from __future__ import annotations

import secrets
import string

from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand
from django.db import transaction

from accounts.models import User
from research.indexing import index_research
from research.models import ResearchArchive

from ._seed_papers import RESEARCH_PAPERS

#: Accounts created on first run. Passwords are generated, not hardcoded.
SEED_ACCOUNTS = (
    {
        'email': 'admin@ccis.edu',
        'username': 'admin',
        'role': User.Role.ADMIN,
        'is_staff': True,
        'is_superuser': True,
    },
    {
        'email': 'faculty@ccis.edu',
        'username': 'faculty',
        'role': User.Role.FACULTY,
        'is_staff': False,
        'is_superuser': False,
    },
)


def generate_password(length: int = 16) -> str:
    """
    Generate a password that satisfies the configured validators.

    The previous seed hardcoded ``Admin@12345`` and ``Faculty@12345`` in the
    source and printed them in the README, so every deployment of this project
    shipped with the same known administrator credentials. Generating them means
    each install differs, and the value is shown once at creation time.
    """
    alphabet = string.ascii_letters + string.digits + '!@#$%^&*-_'
    for _ in range(100):
        candidate = ''.join(secrets.choice(alphabet) for _ in range(length))
        if not (
            any(c.islower() for c in candidate)
            and any(c.isupper() for c in candidate)
            and any(c.isdigit() for c in candidate)
        ):
            continue
        try:
            validate_password(candidate)
        except ValidationError:
            continue
        return candidate
    # Unreachable in practice; a random 16-character mixed password passing the
    # default validators is overwhelmingly likely on the first attempt.
    raise RuntimeError('Could not generate a password meeting the validators.')


class Command(BaseCommand):
    help = 'Seed accounts and the starter research archive, and repair indexes.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--lexical-only',
            action='store_true',
            help='Skip SBERT encoding. Use when sentence-transformers is not '
                 'installed; the archive is still fully usable in tfidf mode.',
        )
        parser.add_argument(
            '--reset-passwords',
            action='store_true',
            help='Generate new passwords for the seed accounts even if they '
                 'already exist.',
        )
        parser.add_argument(
            '--force-reindex',
            action='store_true',
            help='Rebuild every index even when the source text is unchanged.',
        )
        parser.add_argument(
            '--skip-papers',
            action='store_true',
            help='Only create or repair accounts.',
        )

    def handle(self, *args, **options):
        lexical_only = options['lexical_only']

        self.stdout.write(self.style.MIGRATE_HEADING('Seeding accounts'))
        admin_user, credentials = self._seed_accounts(options['reset_passwords'])

        if not options['skip_papers']:
            self.stdout.write(self.style.MIGRATE_HEADING('\nSeeding research archive'))
            self._seed_papers(admin_user, lexical_only, options['force_reindex'])

        if credentials:
            self._report_credentials(credentials)

        self.stdout.write(self.style.SUCCESS('\nSeeding complete.'))

    # ── Accounts ───────────────────────────────────────────────────────

    def _seed_accounts(self, reset_passwords):
        """Create the seed accounts, or report that they exist."""
        credentials = []
        admin_user = None

        for spec in SEED_ACCOUNTS:
            user, created = User.objects.get_or_create(
                email=spec['email'],
                defaults={
                    'username': spec['username'],
                    'role': spec['role'],
                    'is_staff': spec['is_staff'],
                    'is_superuser': spec['is_superuser'],
                },
            )
            if created or reset_passwords:
                password = generate_password()
                user.set_password(password)
                user.save()
                credentials.append((spec['email'], password, spec['role']))
                verb = 'created' if created else 'password reset'
                self.stdout.write(
                    self.style.SUCCESS(f'  {spec["email"]} -- {verb}')
                )
            else:
                self.stdout.write(f'  {spec["email"]} -- already exists, unchanged')

            if spec['role'] == User.Role.ADMIN:
                admin_user = user

        return admin_user, credentials

    def _report_credentials(self, credentials):
        """Print generated passwords once."""
        self.stdout.write(self.style.MIGRATE_HEADING(
            '\n' + '=' * 66 + '\n  GENERATED CREDENTIALS -- shown once, store them now\n'
            + '=' * 66
        ))
        for email, password, role in credentials:
            self.stdout.write(
                f'  {str(role).title():<9} {email:<22} {self.style.WARNING(password)}'
            )
        self.stdout.write(self.style.MIGRATE_HEADING('=' * 66))
        self.stdout.write(
            '  These are not stored anywhere else. Re-run with\n'
            '  --reset-passwords to generate new ones.\n'
        )

    # ── Archive ────────────────────────────────────────────────────────

    def _seed_papers(self, admin_user, lexical_only, force):
        """Create missing papers and reconcile the index for all of them."""
        if not lexical_only:
            self.stdout.write(
                '  Loading the SBERT model (the first run downloads it)...'
            )

        created_count = 0
        for paper in RESEARCH_PAPERS:
            title_hash = ResearchArchive.hash_title(paper['title'])
            existing = ResearchArchive.objects.filter(title_hash=title_hash).first()
            if existing is None:
                with transaction.atomic():
                    ResearchArchive.objects.create(
                        title=paper['title'],
                        abstract=paper['abstract'],
                        added_by=admin_user,
                    )
                created_count += 1

        total = ResearchArchive.objects.count()
        self.stdout.write(
            f'  {created_count} new record(s); {total} in the archive.'
        )

        # Reconcile the index across the *whole* archive, not just new rows.
        # This is what picks up records inserted by the raw SQL seed.
        self.stdout.write('  Reconciling indexes...')
        stats = {'lexical': 0, 'semantic': 0, 'skipped': 0, 'failed': 0}
        queryset = ResearchArchive.objects.select_related(
            'lexical_index', 'semantic_vector'
        )

        for number, research in enumerate(queryset.iterator(chunk_size=50), start=1):
            outcome = index_research(
                research, force=force, include_semantic=not lexical_only
            )
            if outcome.lexical in ('created', 'updated'):
                stats['lexical'] += 1
            if outcome.semantic in ('created', 'updated'):
                stats['semantic'] += 1
            if outcome.semantic == 'skipped':
                stats['skipped'] += 1
            if 'failed' in (outcome.lexical, outcome.semantic):
                stats['failed'] += 1
                for note in outcome.notes:
                    self.stderr.write(self.style.WARNING(f'    {note}'))

            if number % 25 == 0:
                self.stdout.write(f'    {number}/{total} processed')

        self.stdout.write(
            f'  Lexical indexes written: {stats["lexical"]}; '
            f'embeddings written: {stats["semantic"]}'
        )
        if stats['skipped']:
            self.stdout.write(self.style.WARNING(
                f'  {stats["skipped"]} record(s) have no embedding because SBERT '
                'is unavailable.\n'
                "  The archive works in mode='tfidf'. To enable semantic "
                'scoring:\n'
                '    pip install sentence-transformers\n'
                '    python manage.py reindex --semantic-only'
            ))
        if stats['failed']:
            self.stderr.write(self.style.ERROR(
                f'  {stats["failed"]} record(s) failed to index. See the '
                'warnings above.'
            ))

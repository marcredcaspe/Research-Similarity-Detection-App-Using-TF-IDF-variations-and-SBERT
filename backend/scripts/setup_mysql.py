"""
Move the application onto a MySQL 8 server.

Run this once, after MySQL 8 is installed and running and after ``.env`` has
been switched to ``DB_ENGINE=mysql``:

    cd backend
    python scripts/setup_mysql.py

It checks the server is reachable and new enough, creates the database if it
does not exist, applies every migration, and loads the data exported from
SQLite. It is safe to re-run: it refuses to load data over a database that
already has accounts in it unless --force is given.

Why MySQL 8 rather than the MariaDB bundled with XAMPP: XAMPP ships MariaDB
10.4, and Django 6.0 requires MariaDB 10.6 or later. Django enforces that at
connection time, so the app cannot start against it at all.

IMPORTANT: run this with the project's virtual environment, not a system-wide
Python. A different Python may carry a different Django, and a schema built by
one version while the app runs another is exactly the kind of mismatch this
script exists to avoid. The check below refuses to continue if the Django in
use is older than the version requirements.txt asks for.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')

#: The fixture written before the move. Regenerate with:
#:   python manage.py dumpdata accounts research --indent 2 -o ../backups/database/sqlite-data.json
FIXTURE = PROJECT / 'backups' / 'database' / 'sqlite-data.json'

#: requirements.txt asks for Django >= 5.2. Anything older will happily build a
#: schema the running app then disagrees with.
MIN_DJANGO = (5, 2)


def fail(message: str, *hints: str) -> int:
    print(f'\n  {message}')
    for hint in hints:
        print(f'    {hint}')
    print()
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--force',
        action='store_true',
        help='Load the fixture even if the database already holds accounts.',
    )
    parser.add_argument(
        '--skip-data',
        action='store_true',
        help='Create the schema but do not load the fixture.',
    )
    args = parser.parse_args()

    import django

    if django.VERSION[:2] < MIN_DJANGO:
        return fail(
            f'Django {django.get_version()} is too old for this project.',
            f'requirements.txt asks for Django >= {MIN_DJANGO[0]}.{MIN_DJANGO[1]}.',
            'You are probably running a system Python instead of the project',
            'virtual environment. Activate it and run this script again.',
        )

    django.setup()

    from django.conf import settings
    from django.core.management import call_command
    from django.db import connection
    from django.db.utils import OperationalError

    db = settings.DATABASES['default']
    if 'mysql' not in db['ENGINE']:
        return fail(
            'The app is not configured for MySQL.',
            'Set DB_ENGINE=mysql in .env, then run this script again.',
        )

    name, host, port = db['NAME'], db['HOST'], db['PORT']
    print(f'Target: {name} at {host}:{port} (Django {django.get_version()})')

    # Connect to the server without naming a database, so the database can be
    # created if this is a fresh install.
    import MySQLdb

    try:
        server = MySQLdb.connect(
            host=host, port=int(port), user=db['USER'], passwd=db['PASSWORD'],
        )
    except MySQLdb.Error as exc:
        return fail(
            f'Cannot reach the MySQL server at {host}:{port}.',
            f'{exc}',
            'Is the MySQL 8 service running? Check services.msc.',
            'If it listens on a different port, set DB_PORT in .env to match.',
        )

    cur = server.cursor()
    cur.execute('SELECT VERSION()')
    version = cur.fetchone()[0]
    print(f'Server: {version}')
    if 'mariadb' in version.lower():
        return fail(
            f'That is MariaDB ({version}), not MySQL.',
            'This is most likely XAMPP on port 3306. MySQL 8 was installed on a',
            'separate port -- set DB_PORT in .env to that port.',
        )

    cur.execute(
        f'CREATE DATABASE IF NOT EXISTS `{name}` '
        'CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci'
    )
    server.close()
    print(f'Database `{name}` is present.')

    try:
        connection.ensure_connection()
    except OperationalError as exc:
        return fail('Django could not connect to that database.', str(exc))

    print('\nApplying migrations...')
    call_command('migrate', verbosity=1)

    if args.skip_data:
        print('\nSchema created. Data load skipped (--skip-data).')
        return 0

    from accounts.models import User

    existing = User.objects.count()
    if existing and not args.force:
        return fail(
            f'The database already holds {existing} account(s); not loading the fixture.',
            'Re-run with --force to load it anyway (this overwrites rows that',
            'share a primary key with the fixture).',
        )

    if not FIXTURE.exists():
        return fail(
            f'No fixture at {FIXTURE}.',
            'Export one first, from the database that currently has the data:',
            '  python manage.py dumpdata accounts research --indent 2 '
            '-o ../backups/database/sqlite-data.json',
        )

    print(f'\nLoading {FIXTURE.name}...')
    call_command('loaddata', str(FIXTURE), verbosity=1)

    from research.models import LexicalIndex, ResearchArchive, SemanticVector

    print('\nResult:')
    print(f'  accounts            {User.objects.count()}')
    print(f'  archive records     {ResearchArchive.objects.count()}')
    print(f'  lexically indexed   {LexicalIndex.objects.exclude(tokens=[]).count()}')
    print(f'  semantic vectors    {SemanticVector.objects.exclude(vector_blob=b"").count()}')
    print(f'  domain-classified   '
          f'{ResearchArchive.objects.exclude(research_domain="").count()}')
    print('\nDone. Restart the backend server.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

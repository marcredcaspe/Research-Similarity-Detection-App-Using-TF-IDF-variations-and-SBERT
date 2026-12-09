"""
Replace the placeholder studies with the real CCIS research archive.

    python backend/scripts/load_ccis_archive.py           # archive must hold the 115 placeholders
    python backend/scripts/load_ccis_archive.py --force   # any other starting count

In order, it:
  1. backs up the current research data to
     backups/database/research-before-ccis-import-<date-time>.json;
  2. deletes every study in research_archive (their token lists and SBERT
     vectors go with them);
  3. inserts the studies from database/ccis_research_archive_2025_2026.json.
     Steps 2 and 3 run as one transaction, so a failed insert deletes nothing;
  4. indexes every study (manage.py reindex);
  5. classifies every study (manage.py classify_fields --force).

Everything printed is also written to database/import-log.txt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
PROJECT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')

ARCHIVE = PROJECT / 'database' / 'ccis_research_archive_2025_2026.json'
BACKUPS = PROJECT / 'backups' / 'database'
LOG = PROJECT / 'database' / 'import-log.txt'

#: Count in the original placeholder set. Anything else needs --force.
PLACEHOLDER_COUNT = 115


class Tee:
    """Write to the console and the log file at once."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def load_records() -> list[dict]:
    if not ARCHIVE.is_file() or ARCHIVE.stat().st_size == 0:
        raise SystemExit(f'STOPPED: {ARCHIVE} is missing or empty.')
    data = json.loads(ARCHIVE.read_text(encoding='utf-8'))
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    records = [r for r in data if (r.get('title') or '').strip()]
    if not records:
        raise SystemExit(f'STOPPED: no studies found in {ARCHIVE.name}.')
    return records


def run(force: bool) -> int:
    import django

    django.setup()

    from django.conf import settings
    from django.core.management import call_command
    from django.db import transaction

    from research.models import ResearchArchive

    db = settings.DATABASES['default']
    print(f'Database: {db["ENGINE"]} {db["NAME"]} {db.get("PORT") or ""}'.rstrip())

    records = load_records()
    print(f'Archive file: {ARCHIVE.name} ({len(records)} studies)')

    current = ResearchArchive.objects.count()
    print(f'Archive currently holds {current} studies.')
    if current != PLACEHOLDER_COUNT and not force:
        print(f'\nSTOPPED: expected exactly {PLACEHOLDER_COUNT} placeholder studies, '
              f'found {current}. Nothing was changed.')
        print('Re-run with --force to replace them anyway.')
        return 1

    # 1. Backup
    BACKUPS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    backup = BACKUPS / f'research-before-ccis-import-{stamp}.json'
    call_command('dumpdata', 'research', indent=2, output=str(backup))
    print(f'\nBacked up current research data to {backup.relative_to(PROJECT)}')

    # 2 + 3. Replace, in one transaction
    rows = []
    seen = set()
    for r in records:
        title = ' '.join(r['title'].split())
        h = ResearchArchive.hash_title(title)
        if h in seen:
            print(f'  skipped duplicate title: {title[:70]}')
            continue
        seen.add(h)
        year = r.get('publication_year')
        rows.append(ResearchArchive(
            title=title,
            abstract=(r.get('abstract') or '').strip(),
            publication_year=int(year) if year else None,
            title_hash=h,  # bulk_create skips save(), so set it here
        ))

    with transaction.atomic():
        deleted = ResearchArchive.objects.all().delete()[1].get('research.ResearchArchive', 0)
        ResearchArchive.objects.bulk_create(rows, batch_size=100)
    print(f'Deleted {deleted} old studies; inserted {len(rows)} CCIS studies.')

    # 4. Index
    print('\nIndexing (manage.py reindex)...')
    call_command('reindex')

    # 5. Classify
    print('\nClassifying (manage.py classify_fields --force)...')
    call_command('classify_fields', force=True)

    print(f'\nDone. Archive now holds {ResearchArchive.objects.count()} studies.')
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--force', action='store_true',
                        help=f'Replace the archive even if it does not hold exactly '
                             f'{PLACEHOLDER_COUNT} studies.')
    args = parser.parse_args()

    with open(LOG, 'w', encoding='utf-8') as log:
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(out, log), Tee(err, log)
        try:
            code = run(args.force)
        except SystemExit as exc:
            if isinstance(exc.code, str):
                print(exc.code)
                code = 1
            else:
                code = exc.code or 0
        print(f'Exit code: {code}')
        sys.stdout, sys.stderr = out, err
    return code


if __name__ == '__main__':
    raise SystemExit(main())

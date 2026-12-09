"""
Run the weighting sensitivity analysis over a CSV of controlled test pairs.

Usage::

    python manage.py sensitivity_analysis pairs.csv
    python manage.py sensitivity_analysis pairs.csv --splits 0.6:0.4,0.5:0.5,0.4:0.6
    python manage.py sensitivity_analysis pairs.csv --pairs --json results.json

The CSV needs a header row with these columns (``docs/sensitivity-pairs-template.csv``
is a blank copy)::

    pair_id, scenario, anchor_id, title, background, problem_statement

``scenario`` is one of ``lexical``, ``paraphrase``, ``technique`` or ``control``;
``anchor_id`` is
the archive id of the study the proposal was written from.

This is the command-line route to the same analysis an administrator runs through
``/api/research/sensitivity/``. It needs shell access to the server, which is
already administrator-level access.
"""

from __future__ import annotations

import csv
import json

from django.core.management.base import BaseCommand, CommandError

from engine.errors import EngineError
from research.sensitivity import (
    DEFAULT_SPLITS,
    SCENARIO_CONTROL,
    SCENARIO_LEXICAL,
    SCENARIO_PARAPHRASE,
    SCENARIO_TECHNIQUE,
    TestPair,
    run_sensitivity,
)

COLUMNS = ('pair_id', 'scenario', 'anchor_id', 'title', 'background', 'problem_statement')


def read_pairs(path) -> list[TestPair]:
    """Read a CSV of test pairs. Shared with ``configuration_analysis``."""
    try:
        # utf-8-sig: a CSV saved from Excel starts with a byte-order mark.
        with open(path, newline='', encoding='utf-8-sig') as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        raise CommandError(f'Cannot read {path}: {exc}') from exc

    if not rows:
        raise CommandError(f'{path} has no data rows.')
    absent = [c for c in COLUMNS[:4] if c not in rows[0]]
    if absent:
        raise CommandError(f'{path} is missing column(s): {", ".join(absent)}.')

    pairs = []
    for line, row in enumerate(rows, start=2):
        try:
            anchor_id = int(row['anchor_id'])
        except (TypeError, ValueError) as exc:
            raise CommandError(f'Line {line}: anchor_id must be a number.') from exc
        pairs.append(TestPair(
            pair_id=(row['pair_id'] or str(line - 1)).strip(),
            scenario=(row['scenario'] or '').strip().lower(),
            anchor_id=anchor_id,
            title=(row['title'] or '').strip(),
            background=(row.get('background') or '').strip(),
            problem_statement=(row.get('problem_statement') or '').strip(),
        ))
    return pairs


class Command(BaseCommand):
    help = 'Compare hybrid weight splits on the controlled test dataset.'

    def add_arguments(self, parser):
        parser.add_argument('csv_path', help='CSV of test pairs.')
        parser.add_argument(
            '--splits', default='',
            help='Comma-separated alpha:beta pairs. Default 0.6:0.4,0.5:0.5,0.4:0.6.',
        )
        parser.add_argument('--variant', default=None, help='TF-IDF variant.')
        parser.add_argument(
            '--pairs', action='store_true', help='Also print every pair under every split.',
        )
        parser.add_argument('--json', dest='json_path', help='Write the full result here.')

    def handle(self, *args, **options):
        pairs = self._read_pairs(options['csv_path'])
        splits = self._parse_splits(options['splits']) or DEFAULT_SPLITS

        self.stdout.write(f'Scoring {len(pairs)} pair(s) under {len(splits)} split(s)...')
        try:
            result = run_sensitivity(pairs, splits, variant=options['variant'])
        except (ValueError, EngineError) as exc:
            raise CommandError(getattr(exc, 'message', str(exc))) from exc

        self._print_summary(result)
        if options['pairs']:
            self._print_pairs(result)
        if options['json_path']:
            with open(options['json_path'], 'w', encoding='utf-8') as handle:
                json.dump(result, handle, indent=2)
            self.stdout.write(f'\nFull result written to {options["json_path"]}')

    # ── Input ──────────────────────────────────────────────────────────

    @staticmethod
    def _read_pairs(path) -> list[TestPair]:
        return read_pairs(path)

    @staticmethod
    def _parse_splits(raw: str) -> list[tuple[float, float]]:
        splits = []
        for part in filter(None, (p.strip() for p in raw.split(','))):
            try:
                alpha, beta = (float(x) for x in part.split(':'))
            except ValueError as exc:
                raise CommandError(f'Bad split {part!r}; write it as alpha:beta.') from exc
            splits.append((alpha, beta))
        return splits

    # ── Output ─────────────────────────────────────────────────────────

    def _print_summary(self, result):
        counts = result['counts']
        self.stdout.write(self.style.MIGRATE_HEADING(
            f'\nTF-IDF variant: {result["variant"]}   pairs: '
            f'{counts[SCENARIO_LEXICAL]} lexical, {counts[SCENARIO_PARAPHRASE]} '
            f'paraphrase, {counts[SCENARIO_TECHNIQUE]} technique, '
            f'{counts[SCENARIO_CONTROL]} control'
        ))
        self.stdout.write(
            f'  {"alpha / beta":<14}{"L":>8}{"P":>8}{"T":>8}{"C":>8}'
            f'{"P-C":>9}{"L-T":>9}{"L-C":>9}{"worst":>9}{"rank":>7}{"F1":>7}'
        )

        def fmt(value):
            return f'{value:.4f}' if value is not None else '—'

        for split in result['splits']:
            means = split['mean_score']
            marker = '  (default)' if split['is_default'] else ''
            f1 = split['label_f1']['f1']
            self.stdout.write(
                f'  {split["label"]:<14}{fmt(means[SCENARIO_LEXICAL]):>8}'
                f'{fmt(means[SCENARIO_PARAPHRASE]):>8}{fmt(means[SCENARIO_TECHNIQUE]):>8}'
                f'{fmt(means[SCENARIO_CONTROL]):>8}'
                f'{fmt(split["separation_gap"]):>9}{fmt(split["technique_gap"]):>9}'
                f'{fmt(split["lexical_gap"]):>9}{fmt(split["worst_case_gap"]):>9}'
                f'{split["mean_anchor_rank"]:>7.2f}{fmt(f1):>7}{marker}'
            )

        crossing = result['crossing_weight']
        if crossing['maximising_alpha'] is not None:
            where = (
                f'alpha* = {crossing["alpha"]:.4f}' if crossing['alpha'] is not None
                else 'no crossing between 0 and 1'
            )
            self.stdout.write(
                f'\n  Crossing weight (P-C = L-T): {where}; widest worst-case gap '
                f'{crossing["worst_case_gap"]:.4f} at alpha = '
                f'{crossing["maximising_alpha"]:.4f}'
            )

        if result['widest_gap']:
            self.stdout.write(self.style.SUCCESS(
                f'\n  Widest separation gap: {", ".join(result["widest_gap"])}'
            ))
            if result['widest_technique_gap']:
                self.stdout.write(self.style.SUCCESS(
                    f'  Widest technique gap: {", ".join(result["widest_technique_gap"])}'
                ))
            if result['widest_worst_case_gap']:
                self.stdout.write(self.style.SUCCESS(
                    '  Widest worst-case gap: '
                    f'{", ".join(result["widest_worst_case_gap"])}'
                ))
        else:
            self.stdout.write(self.style.WARNING(
                '\n  No gap: the dataset needs both paraphrase and control pairs.'
            ))

    def _print_pairs(self, result):
        labels = [s['label'] for s in result['splits']]
        self.stdout.write(self.style.MIGRATE_HEADING('\nPer pair (anchor score / rank)'))
        for row in result['pairs']:
            cells = '  '.join(
                f'{row["by_split"][label]["score"]:.4f}/#{row["by_split"][label]["rank"]}'
                for label in labels
            )
            self.stdout.write(
                f'  {row["pair_id"]:<6}{row["scenario"]:<11}anchor={row["anchor_id"]:<5}'
                f'tfidf={row["tfidf"]:.4f} sbert={row["sbert"]:.4f}  {cells}'
            )

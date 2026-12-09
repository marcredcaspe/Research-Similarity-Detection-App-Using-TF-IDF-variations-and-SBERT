"""
Score the controlled test dataset under all seven engine configurations.

Usage::

    python manage.py configuration_analysis pairs.csv
    python manage.py configuration_analysis pairs.csv --pairs
    python manage.py configuration_analysis pairs.csv --csv per-pair.csv --json results.json

The CSV is the one ``sensitivity_analysis`` reads (columns ``pair_id, scenario,
anchor_id, title, background, problem_statement``). The summary is Table 4-6:
the mean anchor score per scenario under each configuration, with the separation
gap (paraphrase - control) and the worst-case gap. ``--csv`` writes one row per
pair with every configuration's score, rank and band, which also holds the
default configuration's columns for Table 4-5.

Each pair's cosines are computed once and combined per configuration, so the
210 scores of a 30-pair dataset take about as long as 90 comparisons.
"""

from __future__ import annotations

import csv
import json

from django.core.management.base import BaseCommand, CommandError

from engine import config as engine_config
from engine.errors import EngineError
from research.sensitivity import (
    SCENARIO_CONTROL,
    SCENARIO_LEXICAL,
    SCENARIO_PARAPHRASE,
    SCENARIO_TECHNIQUE,
    run_configurations,
)

from .sensitivity_analysis import read_pairs


class Command(BaseCommand):
    help = 'Compare the seven engine configurations on the controlled test dataset.'

    def add_arguments(self, parser):
        parser.add_argument('csv_path', help='CSV of test pairs.')
        parser.add_argument(
            '--pairs', action='store_true',
            help='Also print every pair under every configuration.',
        )
        parser.add_argument('--csv', dest='out_csv', help='Write one row per pair here.')
        parser.add_argument('--json', dest='json_path', help='Write the full result here.')

    def handle(self, *args, **options):
        pairs = read_pairs(options['csv_path'])

        self.stdout.write(
            f'Scoring {len(pairs)} pair(s) under {len(engine_config.PRESETS)} '
            'configurations...'
        )
        try:
            result = run_configurations(pairs)
        except (ValueError, EngineError) as exc:
            raise CommandError(getattr(exc, 'message', str(exc))) from exc

        self._print_summary(result)
        if options['pairs']:
            self._print_pairs(result)
        if options['out_csv']:
            self._write_csv(result, options['out_csv'])
            self.stdout.write(f'\nPer-pair scores written to {options["out_csv"]}')
        if options['json_path']:
            with open(options['json_path'], 'w', encoding='utf-8') as handle:
                json.dump(result, handle, indent=2)
            self.stdout.write(f'Full result written to {options["json_path"]}')

    # ── Output ─────────────────────────────────────────────────────────

    def _print_summary(self, result):
        counts = result['counts']
        weights = result['weights']
        self.stdout.write(self.style.MIGRATE_HEADING(
            f'\nHybrid weights: alpha {weights["alpha"]:g}, beta {weights["beta"]:g}   '
            f'pairs: {counts[SCENARIO_LEXICAL]} lexical, '
            f'{counts[SCENARIO_PARAPHRASE]} paraphrase, '
            f'{counts[SCENARIO_TECHNIQUE]} technique, {counts[SCENARIO_CONTROL]} control'
        ))
        self.stdout.write(
            f'  {"configuration":<36}{"L":>8}{"P":>8}{"T":>8}{"C":>8}'
            f'{"P-C":>9}{"L-T":>9}{"L-C":>9}{"worst":>9}{"rank":>7}{"F1":>7}'
        )

        def fmt(value):
            return f'{value:.4f}' if value is not None else '—'

        for row in result['configurations']:
            means = row['mean_score']
            marker = '  (default)' if row['is_default'] else ''
            self.stdout.write(
                f'  {row["label"]:<36}{fmt(means[SCENARIO_LEXICAL]):>8}'
                f'{fmt(means[SCENARIO_PARAPHRASE]):>8}{fmt(means[SCENARIO_TECHNIQUE]):>8}'
                f'{fmt(means[SCENARIO_CONTROL]):>8}'
                f'{fmt(row["separation_gap"]):>9}{fmt(row["technique_gap"]):>9}'
                f'{fmt(row["lexical_gap"]):>9}{fmt(row["worst_case_gap"]):>9}'
                f'{row["mean_anchor_rank"]:>7.2f}{fmt(row["label_f1"]["f1"]):>7}{marker}'
            )

        labels = {row['key']: row['label'] for row in result['configurations']}
        if result['widest_gap']:
            self.stdout.write(self.style.SUCCESS(
                '\n  Widest separation gap: '
                + ', '.join(labels[k] for k in result['widest_gap'])
            ))
            if result['widest_technique_gap']:
                self.stdout.write(self.style.SUCCESS(
                    '  Widest technique gap: '
                    + ', '.join(labels[k] for k in result['widest_technique_gap'])
                ))
            if result['widest_worst_case_gap']:
                self.stdout.write(self.style.SUCCESS(
                    '  Widest worst-case gap: '
                    + ', '.join(labels[k] for k in result['widest_worst_case_gap'])
                ))
        else:
            self.stdout.write(self.style.WARNING(
                '\n  No gap: the dataset needs both paraphrase and control pairs.'
            ))
        self.stdout.write(
            '  Augmented TF-IDF scores run higher by construction; compare '
            'configurations on their gaps, not their raw means.'
        )

    def _print_pairs(self, result):
        keys = [row['key'] for row in result['configurations']]
        self.stdout.write(self.style.MIGRATE_HEADING(
            '\nPer pair (anchor score / rank), configurations in order: '
            + ', '.join(keys)
        ))
        for row in result['pairs']:
            cells = '  '.join(
                f'{row["by_config"][k]["score"]:.4f}/#{row["by_config"][k]["rank"]}'
                for k in keys
            )
            self.stdout.write(
                f'  {row["pair_id"]:<6}{row["scenario"]:<11}anchor={row["anchor_id"]:<5}{cells}'
            )

    @staticmethod
    def _write_csv(result, path):
        keys = [row['key'] for row in result['configurations']]
        variants = list(engine_config.VARIANTS)
        header = (
            ['pair_id', 'scenario', 'anchor_id', 'anchor_title', 'sbert_cosine']
            + [f'tfidf_cosine_{v}' for v in variants]
            + [f'{k}_{field}' for k in keys for field in ('score', 'rank', 'band')]
        )
        try:
            # utf-8-sig so Excel opens the file with its accents intact.
            with open(path, 'w', newline='', encoding='utf-8-sig') as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                for row in result['pairs']:
                    writer.writerow(
                        [row['pair_id'], row['scenario'], row['anchor_id'],
                         row['anchor_title'], f'{row["sbert"]:.6f}']
                        + [f'{row["tfidf"][v]:.6f}' for v in variants]
                        + [
                            value
                            for k in keys
                            for value in (
                                f'{row["by_config"][k]["score"]:.6f}',
                                row['by_config'][k]['rank'],
                                row['by_config'][k]['band'],
                            )
                        ]
                    )
        except OSError as exc:
            raise CommandError(f'Cannot write {path}: {exc}') from exc

"""
Score one query under every TF-IDF variant and every mode.

Because mode and variant are settings-level choices, this is how you compare them
without editing ``settings.py`` and restarting between each run -- useful for
verifying a configuration change and for producing side-by-side evidence.

Usage::

    python manage.py compare_variants --title "A Web-Based Student Risk ..."
    python manage.py compare_variants --title "..." --background "..." --problem "..."
    python manage.py compare_variants --title "..." --modes
    python manage.py compare_variants --title "..." --top-k 10 --show-terms

An important caution on reading the output: absolute scores are **not**
comparable across variants. Augmented TF gives every present term a floor of 0.5,
so it systematically produces higher cosines than raw or logarithmic TF. What is
comparable is the *ranking* and the *gaps* between documents within one variant.
"""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from engine import config as engine_config
from engine.errors import EngineError
from engine.similarity import similarity_engine
from research.indexing import load_documents
from research.models import ResearchArchive


class Command(BaseCommand):
    help = 'Score one query under all three TF-IDF variants for comparison.'

    def add_arguments(self, parser):
        parser.add_argument('--title', required=True, help='Proposed research title.')
        parser.add_argument('--background', default='', help='Background text.')
        parser.add_argument('--problem', default='', help='Problem statement.')
        parser.add_argument(
            '--top-k', type=int, default=5, help='Results per run (default 5).',
        )
        parser.add_argument(
            '--modes', action='store_true',
            help='Also run each mode (hybrid, tfidf, sbert) at the configured '
                 'variant.',
        )
        parser.add_argument(
            '--show-terms', action='store_true',
            help='Print the top contributing terms for the best match.',
        )

    def handle(self, *args, **options):
        if not ResearchArchive.objects.exists():
            raise CommandError(
                'The archive is empty. Run "python manage.py seed_data" first.'
            )

        query = {
            'query_title': options['title'],
            'query_background': options['background'],
            'query_problem': options['problem'],
        }
        top_k = options['top_k']

        active = engine_config.resolve()
        self.stdout.write(self.style.MIGRATE_HEADING('Configured engine'))
        self.stdout.write(
            f'  mode={active.mode}  variant={active.variant}  '
            f'weights: tfidf={active.alpha} sbert={active.beta}'
        )
        self.stdout.write(f'  query: {options["title"][:80]}')

        self._compare_variants(query, top_k, options['show_terms'])

        if options['modes']:
            self._compare_modes(query, top_k)

    # ── Variants ───────────────────────────────────────────────────────

    def _compare_variants(self, query, top_k, show_terms):
        """Run lexical-only scoring under each variant."""
        self.stdout.write(self.style.MIGRATE_HEADING(
            '\nTF-IDF variants (mode=tfidf, so the comparison is purely lexical)'
        ))

        runs = {}
        for variant in engine_config.VARIANTS:
            try:
                # Documents are reloaded per run: the engine fills in tokens on
                # Document objects, and reusing them across runs would share
                # state between variants.
                result = similarity_engine.compare(
                    documents=load_documents(),
                    mode='tfidf',
                    variant=variant,
                    top_k=top_k,
                    **query,
                )
            except EngineError as exc:
                self.stderr.write(self.style.ERROR(f'  {variant}: {exc.message}'))
                continue
            runs[variant] = result
            self._print_ranking(variant, result)

        if len(runs) > 1:
            self._print_agreement(runs)

        if show_terms and runs:
            self._print_terms(runs)

    def _print_ranking(self, variant, result):
        formula = result['results'][0]['tfidf_breakdown']['variant']['tf_formula'] \
            if result['results'] else ''
        self.stdout.write(f'\n  {self.style.SUCCESS(variant)}   {formula}')
        for item in result['results']:
            scores = item['scores']
            self.stdout.write(
                f'    {scores["total_percentage"]:>6.2f}%  '
                f'[{scores["interpretation"]["band"]:<9}] '
                f'id={item["research_id"]:<5} {item["title"][:60]}'
            )

    def _print_agreement(self, runs):
        """
        Report whether the variants agree on the ranking.

        The interesting question is not which variant gives the biggest number,
        but whether they surface the same studies. Broad agreement means the
        result is robust to the weighting choice; disagreement means the choice
        of variant is doing real work and deserves to be justified.
        """
        self.stdout.write(self.style.MIGRATE_HEADING('\nAgreement between variants'))

        orders = {v: [r['research_id'] for r in res['results']]
                  for v, res in runs.items()}
        names = list(orders)

        top_choices = {orders[v][0] for v in names if orders[v]}
        if len(top_choices) == 1:
            self.stdout.write(self.style.SUCCESS(
                f'  All variants rank id={top_choices.pop()} first.'
            ))
        else:
            self.stdout.write(self.style.WARNING(
                '  The variants disagree on the closest study: '
                + ', '.join(
                    f'{v}->id={orders[v][0]}' for v in names if orders[v]
                )
            ))

        for i, left in enumerate(names):
            for right in names[i + 1:]:
                shared = set(orders[left]) & set(orders[right])
                identical = orders[left] == orders[right]
                self.stdout.write(
                    f'  {left:<12} vs {right:<12} '
                    f'{len(shared)}/{len(orders[left])} studies in common'
                    + ('  (identical order)' if identical else '')
                )

    def _print_terms(self, runs):
        """Print the terms driving the best match under each variant."""
        self.stdout.write(self.style.MIGRATE_HEADING(
            "\nTop contributing terms for each variant's best match"
        ))
        for variant, result in runs.items():
            if not result['results']:
                continue
            best = result['results'][0]
            terms = best['tfidf_breakdown']['tfidf_weights']['terms']
            self.stdout.write(f'\n  {variant} -- id={best["research_id"]}')
            self.stdout.write(
                f'    {"term":<22}{"q_tf":>8}{"d_tf":>8}{"idf":>8}'
                f'{"contrib":>10}'
            )
            for term in terms[:8]:
                self.stdout.write(
                    f'    {term["term"][:20]:<22}'
                    f'{term["query_tf"]:>8.3f}{term["doc_tf"]:>8.3f}'
                    f'{term["idf"]:>8.3f}{term["contribution"]:>10.4f}'
                )

    # ── Modes ──────────────────────────────────────────────────────────

    def _compare_modes(self, query, top_k):
        """Run each mode, reporting unavailable components rather than failing."""
        self.stdout.write(self.style.MIGRATE_HEADING('\nScoring modes'))

        for mode in engine_config.MODES:
            try:
                result = similarity_engine.compare(
                    documents=load_documents(), mode=mode, top_k=top_k, **query
                )
            except EngineError as exc:
                self.stdout.write(
                    f'\n  {mode}: {self.style.WARNING("unavailable")} -- '
                    f'{exc.message}'
                )
                continue

            meta = result['engine']
            suffix = (
                f'  {self.style.WARNING("(degraded to " + meta["mode"] + ")")}'
                if meta['degraded'] else ''
            )
            self.stdout.write(f'\n  {self.style.SUCCESS(mode)}{suffix}')
            self.stdout.write(f'    {meta["formula"]}')
            for item in result['results']:
                scores = item['scores']
                parts = []
                if 'tfidf_score' in scores:
                    parts.append(f'tfidf={scores["tfidf_score"]:.4f}')
                if 'sbert_score' in scores:
                    parts.append(f'sbert={scores["sbert_score"]:.4f}')
                self.stdout.write(
                    f'    {scores["total_percentage"]:>6.2f}%  '
                    f'id={item["research_id"]:<5} {" ".join(parts):<34}'
                    f'{item["title"][:44]}'
                )

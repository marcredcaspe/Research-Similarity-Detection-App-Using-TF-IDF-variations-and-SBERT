"""
Measure the SBERT input limit and compare truncated with chunked encoding.

Usage::

    python manage.py long_text_analysis pairs.csv --json out.json

What it does, without writing anything to the database:

1. Counts, with the model's own tokenizer, how many word pieces each archived
   study (title + abstract, exactly the text that is indexed) and each test
   proposal contains, and how many exceed the input limit.
2. Encodes the whole archive in memory with ``SBERT_LONG_TEXT='chunk'`` (the
   stored vectors, which were produced by truncation, are left untouched).
3. Runs the seven-configuration analysis and the three-split weight analysis
   twice on the controlled test pairs: once with the stored (truncated) vectors,
   which must reproduce the final run, and once with chunked vectors.
4. Compares every archived study with every other under both encodings and
   counts the pairs in each interpretation band.

The configured default is not changed. Making chunking the default remains a
``settings.py`` change followed by ``manage.py reindex``.
"""

from __future__ import annotations

import copy
import json

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.test import override_settings

from engine import config as engine_config
from engine.errors import EngineError
from engine.sbert_engine import get_sbert_engine
from engine.similarity import Document, SCORE_BANDS, hybrid_score
from engine.tfidf import get_variant
from research.indexing import load_documents
from research.sensitivity import DEFAULT_SPLITS, run_configurations, run_sensitivity

from .sensitivity_analysis import read_pairs


def _band_counts(values: np.ndarray) -> dict:
    counts, upper = {}, np.inf
    for threshold, key, _label, _guidance in SCORE_BANDS:
        counts[key] = int(np.sum((values >= threshold) & (values < upper)))
        upper = threshold
    return counts


def _archive_self_similarity(documents, sbert_matrix, alpha, beta) -> dict:
    """Every archived study against every other, under the default hybrid."""
    index = get_variant(engine_config.resolve().variant).fit(
        [doc.tokens for doc in documents]
    )
    tfidf = np.stack([index.cosine_scores(index.transform(doc.tokens)[0])
                      for doc in documents])
    sbert = sbert_matrix.astype(np.float64) @ sbert_matrix.astype(np.float64).T
    total = hybrid_score(tfidf, sbert, alpha, beta)
    n = len(documents)
    upper = np.triu_indices(n, 1)
    values = total[upper]
    nearest = total.copy()
    np.fill_diagonal(nearest, -1.0)
    nearest = nearest.max(axis=1)
    top = np.argsort(-values)[:10]
    return {
        'studies': n,
        'pairs': int(values.size),
        'bands': _band_counts(values),
        'pairs_at_or_above_0.65': int(np.sum(values >= 0.65)),
        'pairs_at_or_above_0.45': int(np.sum(values >= 0.45)),
        'studies_with_neighbour_at_or_above_0.65': int(np.sum(nearest >= 0.65)),
        'studies_with_neighbour_at_or_above_0.45': int(np.sum(nearest >= 0.45)),
        'nearest_neighbour_median': float(np.median(nearest)),
        'top_pairs': [
            {
                'a': documents[upper[0][k]].id,
                'b': documents[upper[1][k]].id,
                'score': float(values[k]),
                'tfidf': float(tfidf[upper[0][k], upper[1][k]]),
                'sbert': float(sbert[upper[0][k], upper[1][k]]),
            }
            for k in top
        ],
    }


class Command(BaseCommand):
    help = 'Count texts over the SBERT input limit and compare truncation with chunking.'

    def add_arguments(self, parser):
        parser.add_argument('csv_path', help='CSV of test pairs.')
        parser.add_argument('--json', dest='json_path', help='Write the full result here.')

    def handle(self, *args, **options):
        pairs = read_pairs(options['csv_path'])
        engine = get_sbert_engine()
        limit = engine.input_limit()
        if limit is None:
            raise CommandError('SBERT is not available on this machine.')

        stored = load_documents()
        if any(doc.vector is None or doc.tokens is None for doc in stored):
            raise CommandError('Every study must be indexed first (manage.py reindex).')
        if any(doc.vector_long_text != 'truncate' for doc in stored):
            raise CommandError('The stored vectors are not the truncated ones.')

        # 1. Word-piece counts.
        archive_counts = [engine.word_piece_count(doc.combined_text) for doc in stored]
        proposal_counts = [
            engine.word_piece_count('. '.join(
                p for p in (pair.title, pair.background, pair.problem_statement) if p
            ))
            for pair in pairs
        ]
        archive_counts_np = np.array(archive_counts)
        self.stdout.write(
            f'Input limit: {limit} word pieces. Archive texts over it: '
            f'{int(np.sum(archive_counts_np > limit))} of {len(stored)} '
            f'(median {int(np.median(archive_counts_np))}, max {int(archive_counts_np.max())}). '
            f'Test proposals over it: {sum(c > limit for c in proposal_counts)} of {len(pairs)}.'
        )

        # 2. Chunked archive vectors, in memory only.
        self.stdout.write('Encoding the archive in chunks (in memory only)...')
        chunk_counts = [len(engine.split_into_chunks(doc.combined_text)) for doc in stored]
        chunked_matrix = engine.encode_texts(
            [doc.combined_text for doc in stored], long_text='chunk'
        )
        chunked = [
            Document(id=d.id, title=d.title, abstract=d.abstract, tokens=d.tokens,
                     vector=chunked_matrix[i], vector_long_text='chunk')
            for i, d in enumerate(stored)
        ]
        truncated_matrix = np.stack([doc.vector for doc in stored])

        chunk_settings = copy.deepcopy(settings.SIMILARITY_ENGINE)
        chunk_settings['SBERT_LONG_TEXT'] = engine_config.LONG_TEXT_CHUNK
        truncate_settings = copy.deepcopy(settings.SIMILARITY_ENGINE)
        truncate_settings['SBERT_LONG_TEXT'] = engine_config.LONG_TEXT_TRUNCATE

        cfg = engine_config.resolve()
        try:
            self.stdout.write('Scoring the test pairs with truncated vectors...')
            with override_settings(SIMILARITY_ENGINE=truncate_settings):
                truncated_configs = run_configurations(pairs, documents=stored)
                truncated_splits = run_sensitivity(pairs, DEFAULT_SPLITS, documents=stored)
                truncated_archive = _archive_self_similarity(
                    stored, truncated_matrix, cfg.alpha, cfg.beta)
            self.stdout.write('Scoring the test pairs with chunked vectors...')
            with override_settings(SIMILARITY_ENGINE=chunk_settings):
                chunked_configs = run_configurations(pairs, documents=chunked)
                chunked_splits = run_sensitivity(pairs, DEFAULT_SPLITS, documents=chunked)
                chunked_archive = _archive_self_similarity(
                    chunked, chunked_matrix, cfg.alpha, cfg.beta)
        except (EngineError, ValueError) as exc:
            raise CommandError(str(exc)) from exc

        per_study = [
            {'id': doc.id, 'word_pieces': archive_counts[i], 'chunks': chunk_counts[i],
             'truncated_vs_chunked_cosine': float(
                 np.dot(truncated_matrix[i].astype(np.float64),
                        chunked_matrix[i].astype(np.float64)))}
            for i, doc in enumerate(stored)
        ]
        result = {
            'model': engine.model_name,
            'input_limit_word_pieces': limit,
            'weights': {'alpha': cfg.alpha, 'beta': cfg.beta},
            'archive_word_pieces': {
                'over_limit': int(np.sum(archive_counts_np > limit)),
                'total': len(stored),
                'median': float(np.median(archive_counts_np)),
                'mean': float(np.mean(archive_counts_np)),
                'max': int(archive_counts_np.max()),
                'share_of_word_pieces_read_when_truncated': float(
                    np.minimum(archive_counts_np, limit).sum() / archive_counts_np.sum()),
            },
            'proposal_word_pieces': {
                'over_limit': sum(c > limit for c in proposal_counts),
                'total': len(pairs),
                'max': max(proposal_counts),
                'by_pair': {p.pair_id: c for p, c in zip(pairs, proposal_counts)},
            },
            'per_study': per_study,
            'truncated': {'configurations': truncated_configs, 'splits': truncated_splits,
                          'archive': truncated_archive},
            'chunked': {'configurations': chunked_configs, 'splits': chunked_splits,
                        'archive': chunked_archive},
        }

        for label, configs in (('truncated', truncated_configs), ('chunked', chunked_configs)):
            self.stdout.write(f'\n{label}:')
            for row in configs['configurations']:
                m = row['mean_score']
                self.stdout.write(
                    f"  {row['label']:<38} L {m['lexical']:.3f} P {m['paraphrase']:.3f} "
                    f"T {m['technique']:.3f} C {m['control']:.3f} "
                    f"worst {row['worst_case_gap']:+.3f} rank {row['mean_anchor_rank']:.2f} "
                    f"F1 {row['label_f1']['f1']:.3f}"
                )
        for label, archive in (('truncated', truncated_archive), ('chunked', chunked_archive)):
            self.stdout.write(
                f"Archive ({label}): pairs >= 0.65: {archive['pairs_at_or_above_0.65']}, "
                f">= 0.45: {archive['pairs_at_or_above_0.45']}, studies with a neighbour "
                f">= 0.45: {archive['studies_with_neighbour_at_or_above_0.45']}"
            )

        if options.get('json_path'):
            with open(options['json_path'], 'w', encoding='utf-8') as handle:
                json.dump(result, handle, indent=2, default=float)
            self.stdout.write(f"\nFull result written to {options['json_path']}")

"""
Research trend statistics.

Turns the stored field classifications into the figures shown on the home
screen. Everything here reads classifications already written to the database by
``manage.py classify_fields``; nothing is re-classified per request.

Four things are reported, and they answer different questions:

**Composition** -- what the archive is made of, by domain and by technique.

**Cross-tab** -- which technique dominates each domain. This is the statistic
that needs two axes to exist at all: "agriculture research is mostly computer
vision, health research is mostly predictive modelling" is a far more useful
observation than either axis alone.

**Distinctive terms** -- the vocabulary that separates a domain from the rest of
the archive, computed from the same TF-IDF weights the comparison engine uses.

**Demand against supply** -- what students are *proposing* (from the comparison
log) set against what the archive already *holds*. A domain attracting many
proposals but holding few archived studies is an opening; one where both are
high is crowded. This is the closest thing the data supports to a forward-looking
trend, and it grows more meaningful with every comparison run.

A note on time series
---------------------
A timeline is included but is only meaningful once records carry a
``publication_year``. The seeded archive has none, so every record falls into the
year it was imported and the series is a single bar. The API reports
``timeline.meaningful`` so the interface can hide a chart that would otherwise
imply a trend that the data does not contain.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from django.db.models import Count
from django.utils import timezone

from engine.taxonomy import (
    AXIS_DOMAIN,
    AXIS_TECHNIQUE,
    UNCLASSIFIED,
    UNCLASSIFIED_ACCENT,
    UNCLASSIFIED_LABEL,
    accent_for,
    entries_for,
    label_for,
)

from .models import LexicalIndex, ResearchArchive, SimilarityLog

#: Terms shown per domain.
TOP_TERMS = 10

#: Pressure above which a domain is called "rising": proposals are running this
#: much further ahead of the archive's coverage, in share terms.
RISING_THRESHOLD = 0.04

#: A domain holding at least this share of the archive is "established"; below
#: it, and with little demand, it is "sparse".
ESTABLISHED_SHARE = 0.12


def compute_trends(*, include_terms: bool = True, label_set=None) -> dict:
    """
    Build the full trend payload.

    Args:
        include_terms: Compute distinctive terms per domain. Costs one TF-IDF
            fit over the archive; skip it for lightweight polling.
        label_set: A :class:`research.field_labels.LabelSet` to count instead of
            the stored labels, so the statistics follow the classification
            method the viewer selected. ``None`` uses the stored labels.

    Demand is always read as recorded: each proposal was classified when it was
    compared, and re-classifying every logged proposal per preview would cost
    more than the rest of this payload combined.
    """
    rows = _archive_rows(label_set)
    total = len(rows)
    if not total:
        return _empty_payload()

    domain_counts = Counter(row['research_domain'] or '' for row in rows)
    technique_counts = Counter(row['research_technique'] or '' for row in rows)
    classified = sum(
        count for key, count in domain_counts.items()
        if key and key != UNCLASSIFIED
    )

    demand = _demand_by_domain()
    matrix = _cross_tab(rows)
    terms = _distinctive_terms(rows, label_set) if include_terms else {}

    domains = _axis_rows(
        AXIS_DOMAIN, domain_counts, total,
        demand=demand, matrix=matrix, terms=terms,
    )
    techniques = _axis_rows(AXIS_TECHNIQUE, technique_counts, total)

    return {
        'generated_at': timezone.now().isoformat(),
        'archive': {
            'total': total,
            'classified': classified,
            'unclassified': domain_counts.get(UNCLASSIFIED, 0),
            'unindexed': total - classified - domain_counts.get(UNCLASSIFIED, 0),
            'coverage': round(classified / total, 4) if total else 0.0,
        },
        'domains': domains,
        'techniques': techniques,
        'matrix': _matrix_payload(matrix),
        'timeline': _timeline(rows),
        'demand': {
            'total_comparisons': demand['total'],
            'by_domain': [
                {
                    'key': key,
                    'label': label_for(key, AXIS_DOMAIN),
                    'accent': accent_for(key, AXIS_DOMAIN),
                    'count': count,
                    'share': round(count / demand['total'], 4) if demand['total'] else 0.0,
                }
                for key, count in demand['counts'].most_common()
                if key and key != UNCLASSIFIED
            ],
        },
        'highlights': _highlights(domains, techniques, demand, total),
    }


# ── Building blocks ─────────────────────────────────────────────────────

def _archive_rows(label_set) -> list[dict]:
    """
    One row per archived study, carrying the fields to count.

    Counted in Python rather than grouped in the database, because a preview's
    labels exist only in memory. An archive of a few thousand rows is a trivial
    loop either way.
    """
    rows = list(ResearchArchive.objects.values(
        'id', 'research_domain', 'research_technique',
        'publication_year', 'created_at',
    ))
    if label_set is not None and not label_set.stored:
        for row in rows:
            label = label_set.label_of(row['id'])
            row['research_domain'] = label.domain if label else ''
            row['research_technique'] = label.technique if label else ''
    return rows


def _demand_by_domain() -> dict:
    """What students are proposing, from the comparison log."""
    rows = (
        SimilarityLog.objects.exclude(research_domain='')
        .values('research_domain')
        .annotate(n=Count('id'))
    )
    counts = Counter({row['research_domain']: row['n'] for row in rows})
    return {'counts': counts, 'total': sum(counts.values())}


def _cross_tab(rows) -> dict[str, Counter]:
    """Technique counts within each domain."""
    matrix: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        if row['research_domain']:
            matrix[row['research_domain']][row['research_technique'] or UNCLASSIFIED] += 1
    return matrix


def _axis_rows(axis, counts, total, *, demand=None, matrix=None, terms=None) -> list[dict]:
    """One row per field on an axis, largest first."""
    rows = []
    for entry in entries_for(axis):
        count = counts.get(entry.key, 0)
        share = count / total if total else 0.0
        row = {
            'key': entry.key,
            'label': entry.label,
            'summary': entry.summary,
            'accent': entry.accent,
            'count': count,
            'share': round(share, 4),
            'percentage': round(share * 100, 1),
        }

        if terms is not None:
            row['top_terms'] = terms.get(entry.key, [])

        if matrix is not None:
            inner = matrix.get(entry.key, Counter())
            row['techniques'] = [
                {
                    'key': key,
                    'label': label_for(key, AXIS_TECHNIQUE),
                    'accent': accent_for(key, AXIS_TECHNIQUE),
                    'count': n,
                    'share': round(n / count, 4) if count else 0.0,
                }
                for key, n in inner.most_common(4)
            ]
            row['lead_technique'] = row['techniques'][0] if row['techniques'] else None

        if demand is not None:
            demand_count = demand['counts'].get(entry.key, 0)
            demand_share = (
                demand_count / demand['total'] if demand['total'] else 0.0
            )
            pressure = demand_share - share
            row['demand'] = {
                'count': demand_count,
                'share': round(demand_share, 4),
                'pressure': round(pressure, 4),
                'status': _status(share, demand_share, demand['total']),
            }

        rows.append(row)

    rows.sort(key=lambda r: r['count'], reverse=True)
    return rows


def _status(supply_share, demand_share, demand_total) -> str:
    """
    Label a domain by how proposals compare with existing coverage.

    Returns ``'unknown'`` until enough comparisons exist to say anything. With a
    handful of queries the shares are far too noisy to call a field saturated,
    and printing a confident label on three data points would be misleading.
    """
    if demand_total < 10:
        return 'unknown'

    pressure = demand_share - supply_share
    if pressure >= RISING_THRESHOLD:
        return 'rising'
    if supply_share >= ESTABLISHED_SHARE and pressure <= 0:
        return 'crowded'
    if supply_share < 0.05 and demand_share < 0.05:
        return 'sparse'
    return 'steady'


def _matrix_payload(matrix) -> dict:
    """Domain x technique grid, for a heat map."""
    domains = [e.key for e in entries_for(AXIS_DOMAIN)]
    techniques = [e.key for e in entries_for(AXIS_TECHNIQUE)]
    return {
        'domains': [
            {'key': k, 'label': label_for(k, AXIS_DOMAIN),
             'accent': accent_for(k, AXIS_DOMAIN)}
            for k in domains
        ],
        'techniques': [
            {'key': k, 'label': label_for(k, AXIS_TECHNIQUE),
             'accent': accent_for(k, AXIS_TECHNIQUE)}
            for k in techniques
        ],
        'cells': [
            [matrix.get(d, Counter()).get(t, 0) for t in techniques]
            for d in domains
        ],
    }


def _timeline(rows) -> dict:
    """
    Records per year per domain.

    Uses ``publication_year`` when present, falling back to the year the record
    was added. ``meaningful`` tells the interface whether there is enough spread
    to be worth charting.
    """
    buckets: dict[int, Counter] = defaultdict(Counter)
    for row in rows:
        year = row['publication_year'] or (
            row['created_at'].year if row['created_at'] else 0
        )
        if not year:
            continue
        buckets[year][row['research_domain'] or UNCLASSIFIED] += 1

    years = sorted(buckets)
    return {
        'meaningful': len(years) > 1,
        'has_publication_years': any(row['publication_year'] for row in rows),
        'points': [
            {
                'year': year,
                'total': sum(buckets[year].values()),
                'domains': dict(buckets[year]),
            }
            for year in years
        ],
    }


def _distinctive_terms(rows, label_set=None) -> dict[str, list[str]]:
    """
    The vocabulary that separates each domain from the rest of the archive.

    Computed from the same TF-IDF weights the comparison engine scores with: a
    domain's mean weight vector minus the archive's mean, so terms that are
    common everywhere (and therefore say nothing about a domain) fall away.
    Under a previewed preset the weights use that preset's TF-IDF variant; an
    SBERT-only preset has none, so the configured variant is used.
    """
    from engine.tfidf import get_variant  # noqa: PLC0415
    from engine import config as engine_config  # noqa: PLC0415

    tokens_by_id = dict(
        LexicalIndex.objects.values_list('research_id', 'tokens')
    )
    usable = [
        (row['research_domain'], tokens_by_id.get(row['id']))
        for row in rows
        if row['research_domain'] and row['research_domain'] != UNCLASSIFIED
    ]
    usable = [(domain, tokens) for domain, tokens in usable if tokens]
    if len(usable) < 2:
        return {}

    preset_variant = label_set.preset['variant'] if label_set is not None else None
    variant = get_variant(preset_variant or engine_config.resolve().variant)
    index = variant.fit([tokens for _, tokens in usable])
    lookup = np.array(index.terms, dtype=object)

    # The weight matrix is sparse; a column mean over it is a dense 1-D vector.
    overall_mean = np.asarray(index.matrix.mean(axis=0)).ravel()

    by_domain: dict[str, list[int]] = defaultdict(list)
    for position, (domain, _) in enumerate(usable):
        by_domain[domain].append(position)

    result: dict[str, list[str]] = {}
    for domain, positions in by_domain.items():
        if not positions:
            continue
        mean = np.asarray(index.matrix[positions].mean(axis=0)).ravel()
        distinctive = mean - overall_mean
        top = np.argsort(-distinctive)[:TOP_TERMS]
        result[domain] = [
            str(lookup[i]) for i in top if distinctive[i] > 0
        ]
    return result


def _highlights(domains, techniques, demand, total) -> list[dict]:
    """
    Two or three sentences summarising the statistics.

    Written server-side so the interface, the API and the documentation all tell
    the same story, and so the wording can stay honest about small samples.
    """
    highlights: list[dict] = []
    ranked = [d for d in domains if d['count']]
    if not ranked:
        return highlights

    leader = ranked[0]
    highlights.append({
        'kind': 'largest',
        'title': f"{leader['label']} leads the archive",
        'detail': (
            f"{leader['count']} of {total} studies ({leader['percentage']}%)"
            + (
                f", most often using {leader['lead_technique']['label'].lower()}."
                if leader.get('lead_technique') else '.'
            )
        ),
    })

    leading_technique = next((t for t in techniques if t['count']), None)
    if leading_technique:
        highlights.append({
            'kind': 'technique',
            'title': f"{leading_technique['label']} is the dominant approach",
            'detail': (
                f"Used in {leading_technique['count']} studies "
                f"({leading_technique['percentage']}%) across every domain."
            ),
        })

    sparse = [d for d in ranked if d['share'] < 0.05]
    if sparse:
        names = ', '.join(d['label'] for d in sparse[:3])
        highlights.append({
            'kind': 'gap',
            'title': 'Thinly covered domains',
            'detail': (
                f'{names} together hold under 5% of the archive each, so a '
                'proposal there competes with less existing work.'
            ),
        })

    if demand['total'] >= 10:
        rising = [
            d for d in domains
            if d.get('demand', {}).get('status') == 'rising'
        ]
        if rising:
            highlights.append({
                'kind': 'demand',
                'title': 'Proposals are outpacing the archive',
                'detail': (
                    f"{rising[0]['label']} attracts more proposals than its "
                    'share of archived work, which usually marks an emerging '
                    'interest.'
                ),
            })
    else:
        highlights.append({
            'kind': 'demand',
            'title': 'Demand signal still building',
            'detail': (
                f"{demand['total']} comparison"
                f"{'' if demand['total'] == 1 else 's'} recorded so far. "
                'Proposal trends appear here once at least 10 have been run.'
            ),
        })

    return highlights


def _empty_payload() -> dict:
    """Shape-compatible payload for an empty archive."""
    return {
        'generated_at': timezone.now().isoformat(),
        'archive': {
            'total': 0, 'classified': 0, 'unclassified': 0,
            'unindexed': 0, 'coverage': 0.0,
        },
        'domains': [], 'techniques': [],
        'matrix': {'domains': [], 'techniques': [], 'cells': []},
        'timeline': {'meaningful': False, 'has_publication_years': False,
                     'points': []},
        'demand': {'total_comparisons': 0, 'by_domain': []},
        'highlights': [{
            'kind': 'empty',
            'title': 'The archive is empty',
            'detail': 'Seed the archive to see research trends here.',
        }],
    }


__all__ = ['compute_trends', 'UNCLASSIFIED_LABEL', 'UNCLASSIFIED_ACCENT']

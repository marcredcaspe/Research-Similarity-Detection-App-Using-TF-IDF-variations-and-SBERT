"""
Sensitivity analysis of the hybrid weighting coefficients.

Runs the controlled test dataset (Section 3.6.2) under several ``(alpha, beta)``
splits and reports, for each split, the mean final score of the anchor study in
each scenario and the *separation gap*: the paraphrase mean minus the
shared-vocabulary (control) mean. A wider gap means a split credits genuine
conceptual overlap more strongly relative to shared wording alone, which is the
property the default weights are meant to have.

That gap is linear in the weights, so on its own it always favours a corner --
SBERT only, or TF-IDF only -- whichever component separates the two scenarios
better. A fourth scenario, *same topic, different technique* (``technique``),
gives the *technique gap*: the lexical mean minus the technique mean, which asks
whether a configuration places "the same study" above "the same topic, a new
method". The *worst-case gap* is the smaller of (paraphrase - control) and
(lexical - technique) when the dataset has technique pairs; it asks a split to
do both jobs at once, and it is the criterion that can favour a blend. A dataset
without technique pairs keeps the older definition, the smaller of
(paraphrase - control) and (lexical - control). The lexical gap
(lexical - control) is reported either way.

Each configuration and split also reports a label-based F1: lexical and
paraphrase pairs are duplicates, technique and control pairs are not, and a
final score at or above :data:`DUPLICATE_THRESHOLD` (the High band) counts as
the engine saying "duplicate".

Each test pair joins an **anchor study** already in the archive to a **test
proposal** written as a student would submit it. The anchor's score is read
wherever it ranks, not only when it reaches the top five, because a shared-
vocabulary pair is *supposed* to score low.

Only the weights vary. ``S_total`` is linear in them, so each pair's two
component cosines are computed once and recombined per split with
:func:`engine.similarity.hybrid_score`; the splits differ in nothing else.

Nothing here changes the configured default. It measures; making a different
split the default remains a ``settings.py`` change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine import config as engine_config
from engine.similarity import hybrid_score, interpret_score, similarity_engine

from .indexing import load_documents

SCENARIO_LEXICAL = 'lexical'
SCENARIO_PARAPHRASE = 'paraphrase'
SCENARIO_TECHNIQUE = 'technique'
SCENARIO_CONTROL = 'control'
SCENARIOS = (SCENARIO_LEXICAL, SCENARIO_PARAPHRASE, SCENARIO_TECHNIQUE, SCENARIO_CONTROL)

SCENARIO_LABELS = {
    SCENARIO_LEXICAL: 'Direct lexical overlap',
    SCENARIO_PARAPHRASE: 'Semantic paraphrasing',
    SCENARIO_TECHNIQUE: 'Same topic, different technique',
    SCENARIO_CONTROL: 'Shared vocabulary, different context',
}

#: Scenarios whose proposal is a duplicate of its anchor, for the label-based F1.
DUPLICATE_SCENARIOS = frozenset({SCENARIO_LEXICAL, SCENARIO_PARAPHRASE})

#: A final score at or above this (the High band) counts as "duplicate".
DUPLICATE_THRESHOLD = 0.65

#: The three splits compared in the manuscript, lexical focus first.
DEFAULT_SPLITS: tuple[tuple[float, float], ...] = ((0.6, 0.4), (0.5, 0.5), (0.4, 0.6))


@dataclass(frozen=True)
class TestPair:
    """One controlled test case: a proposal written from an archived anchor."""

    pair_id: str
    scenario: str
    anchor_id: int
    title: str
    background: str = ''
    problem_statement: str = ''


def split_label(alpha: float, beta: float) -> str:
    return f'{alpha:g} / {beta:g}'


def run_sensitivity(
    pairs: list[TestPair],
    splits=DEFAULT_SPLITS,
    *,
    variant: str | None = None,
    documents=None,
) -> dict:
    """
    Score every pair under every split.

    Args:
        pairs: The controlled test dataset.
        splits: ``(alpha, beta)`` pairs. Each is validated like the configured
            weights: non-negative and summing to one.
        variant: TF-IDF variant; the configured one when omitted.
        documents: The archive, if the caller already loaded it.

    Returns:
        ``{'splits': [...], 'pairs': [...], 'variant': str}``. Each split carries
        the mean anchor score per scenario, the separation gap (``None`` until
        both the paraphrase and the control scenario have pairs) and the mean
        anchor rank. Each pair carries its two component cosines and its score
        and rank under every split.

    Raises:
        ValueError: An unknown scenario, or an anchor id not in the archive.
        EngineConfigurationError: A split that is not a valid weight pair.
        ComponentUnavailableError: SBERT cannot run on this server.
    """
    validated = [engine_config.validate_weights(a, b) for a, b in splits]
    if not validated:
        raise ValueError('At least one weight split is required.')

    documents = documents if documents is not None else load_documents()
    position = _check_dataset(pairs, documents)

    pair_rows = []
    for pair in pairs:
        components = similarity_engine.component_scores(
            query_title=pair.title,
            query_background=pair.background,
            query_problem=pair.problem_statement,
            documents=documents,
            variant=variant,
        )
        anchor = position[pair.anchor_id]
        by_split = {}
        for alpha, beta in validated:
            totals = hybrid_score(components['tfidf'], components['sbert'], alpha, beta)
            score = float(totals[anchor])
            by_split[split_label(alpha, beta)] = {
                'score': score,
                # 1 = the anchor ranked first. Ties count in the anchor's favour.
                'rank': int(np.sum(totals > score)) + 1,
            }
        pair_rows.append({
            'pair_id': pair.pair_id,
            'scenario': pair.scenario,
            'anchor_id': pair.anchor_id,
            'anchor_title': documents[anchor].title,
            'tfidf': float(components['tfidf'][anchor]),
            'sbert': float(components['sbert'][anchor]),
            'by_split': by_split,
        })

    split_rows = []
    for alpha, beta in validated:
        label = split_label(alpha, beta)
        scored = [(r['scenario'], r['by_split'][label]['score']) for r in pair_rows]
        ranks = [r['by_split'][label]['rank'] for r in pair_rows]
        split_rows.append({
            'label': label,
            'alpha': alpha,
            'beta': beta,
            'is_default': _is_default_split(alpha, beta),
            **_summarise(scored, ranks),
        })

    return {
        'variant': engine_config.resolve(variant=variant).variant,
        # The splits tied for the best value of each criterion. Reported, not
        # acted on: the configured default changes only through settings.py.
        'widest_gap': _best(split_rows, 'separation_gap'),
        'widest_technique_gap': _best(split_rows, 'technique_gap'),
        'widest_worst_case_gap': _best(split_rows, 'worst_case_gap'),
        'crossing_weight': _crossing_weight(pair_rows),
        'counts': {s: sum(1 for p in pairs if p.scenario == s) for s in SCENARIOS},
        'splits': split_rows,
        'pairs': pair_rows,
    }


def run_configurations(pairs: list[TestPair], *, documents=None) -> dict:
    """
    Score every pair under all seven engine configurations (Table 4-6).

    Each pair's SBERT cosine and its TF-IDF cosine under each of the three
    variants are computed once; the configurations are then those cosines
    combined as :meth:`engine.similarity.SimilarityEngine.compare` combines
    them: the configured ``(alpha, beta)`` for a hybrid, ``(1, 0)`` for TF-IDF
    only and ``(0, 1)`` for SBERT only. A score here therefore equals the one
    the Analyse page reports for the same proposal, anchor and preset.

    Returns:
        ``{'configurations': [...], 'pairs': [...], 'weights': {...}}``. Each
        configuration carries the mean anchor score per scenario, the separation
        gap, the worst-case gap and the mean anchor rank. Each pair carries its
        component cosines and its score, rank and interpretation band under
        every configuration.

    Raises:
        ValueError: An unknown scenario, or an anchor id not in the archive.
        ComponentUnavailableError: SBERT cannot run on this server.
    """
    documents = documents if documents is not None else load_documents()
    position = _check_dataset(pairs, documents)
    hybrid = engine_config.resolve(mode=engine_config.MODE_HYBRID)
    default_key = _default_preset_key()

    def weights_of(preset):
        if preset.mode == engine_config.MODE_HYBRID:
            return hybrid.alpha, hybrid.beta
        if preset.mode == engine_config.MODE_TFIDF:
            return 1.0, 0.0
        return 0.0, 1.0

    pair_rows = []
    for pair in pairs:
        # SBERT does not depend on the variant, so it is kept from the first
        # call; each call is needed for its own variant's TF-IDF cosines.
        tfidf, sbert = {}, None
        for variant in engine_config.VARIANTS:
            components = similarity_engine.component_scores(
                query_title=pair.title,
                query_background=pair.background,
                query_problem=pair.problem_statement,
                documents=documents,
                variant=variant,
            )
            tfidf[variant] = components['tfidf']
            if sbert is None:
                sbert = components['sbert']

        anchor = position[pair.anchor_id]
        by_config = {}
        for preset in engine_config.PRESETS:
            alpha, beta = weights_of(preset)
            lexical = tfidf[preset.variant] if preset.variant else np.zeros_like(sbert)
            totals = hybrid_score(lexical, sbert, alpha, beta)
            score = float(totals[anchor])
            by_config[preset.key] = {
                'score': score,
                # 1 = the anchor ranked first. Ties count in the anchor's favour.
                'rank': int(np.sum(totals > score)) + 1,
                'band': interpret_score(score)['label'],
            }
        pair_rows.append({
            'pair_id': pair.pair_id,
            'scenario': pair.scenario,
            'anchor_id': pair.anchor_id,
            'anchor_title': documents[anchor].title,
            'tfidf': {v: float(tfidf[v][anchor]) for v in engine_config.VARIANTS},
            'sbert': float(sbert[anchor]),
            'by_config': by_config,
        })

    config_rows = []
    for preset in engine_config.PRESETS:
        alpha, beta = weights_of(preset)
        scored = [(r['scenario'], r['by_config'][preset.key]['score']) for r in pair_rows]
        ranks = [r['by_config'][preset.key]['rank'] for r in pair_rows]
        config_rows.append({
            'key': preset.key,
            'label': preset.label,
            'alpha': alpha,
            'beta': beta,
            'is_default': preset.key == default_key,
            **_summarise(scored, ranks),
        })

    return {
        'weights': {'alpha': hybrid.alpha, 'beta': hybrid.beta},
        'default': default_key,
        # Reported, not acted on, as for the weight splits.
        'widest_gap': _best(config_rows, 'separation_gap', key='key'),
        'widest_technique_gap': _best(config_rows, 'technique_gap', key='key'),
        'widest_worst_case_gap': _best(config_rows, 'worst_case_gap', key='key'),
        'counts': {s: sum(1 for p in pairs if p.scenario == s) for s in SCENARIOS},
        'configurations': config_rows,
        'pairs': pair_rows,
    }


def _check_dataset(pairs, documents) -> dict[int, int]:
    """
    Validate the pairs against the archive.

    Returns each archive id's position in ``documents``.
    """
    unknown = sorted({p.scenario for p in pairs} - set(SCENARIOS))
    if unknown:
        raise ValueError(
            f'Unknown scenario {", ".join(unknown)}; use one of {", ".join(SCENARIOS)}.'
        )
    position = {doc.id: i for i, doc in enumerate(documents)}
    missing = sorted({p.anchor_id for p in pairs if p.anchor_id not in position})
    if missing:
        raise ValueError(
            'These anchor ids are not in the archive: '
            + ', '.join(str(m) for m in missing)
        )
    return position


def _default_preset_key() -> str | None:
    cfg = engine_config.resolve()
    preset = engine_config.preset_for(cfg.mode, cfg.variant)
    return preset.key if preset else None


def _is_default_split(alpha: float, beta: float) -> bool:
    cfg = engine_config.resolve(mode=engine_config.MODE_HYBRID)
    return abs(cfg.alpha - alpha) < 1e-9 and abs(cfg.beta - beta) < 1e-9


def _difference(first, second):
    return first - second if first is not None and second is not None else None


def _gaps(means: dict) -> dict:
    """
    The separation, technique, lexical and worst-case gaps from scenario means.

    The worst-case gap is min(P - C, L - T) when the dataset has technique
    pairs, and the older min(P - C, L - C) when it does not.
    """
    gap = _difference(means[SCENARIO_PARAPHRASE], means[SCENARIO_CONTROL])
    technique_gap = _difference(means[SCENARIO_LEXICAL], means[SCENARIO_TECHNIQUE])
    lexical_gap = _difference(means[SCENARIO_LEXICAL], means[SCENARIO_CONTROL])
    # The paraphrase gap alone is linear in the weights, so it always peaks at a
    # corner (all SBERT or all TF-IDF); requiring a second, opposing ability as
    # well is what can favour a blend.
    if means[SCENARIO_TECHNIQUE] is not None:
        second = technique_gap
    else:
        second = lexical_gap
    worst_case = min(gap, second) if gap is not None and second is not None else None
    return {
        'separation_gap': gap,
        'technique_gap': technique_gap,
        'lexical_gap': lexical_gap,
        'worst_case_gap': worst_case,
    }


def _label_f1(scored) -> dict:
    """
    Precision, recall and F1 against the scenario labels.

    Lexical and paraphrase pairs are duplicates; technique and control pairs are
    not. A score at or above :data:`DUPLICATE_THRESHOLD` is a "duplicate" call.
    """
    tp = fp = fn = tn = 0
    for scenario, score in scored:
        actual = scenario in DUPLICATE_SCENARIOS
        called = score >= DUPLICATE_THRESHOLD
        if actual and called:
            tp += 1
        elif called:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall else (0.0 if tp + fp + fn else None)
    )
    return {
        'threshold': DUPLICATE_THRESHOLD,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'precision': precision, 'recall': recall, 'f1': f1,
    }


def _summarise(scored, ranks) -> dict:
    """Scenario means, gaps, mean anchor rank and F1 for one configuration or split."""
    means = {}
    for scenario in SCENARIOS:
        values = [score for s, score in scored if s == scenario]
        means[scenario] = float(np.mean(values)) if values else None
    return {
        'mean_score': means,
        **_gaps(means),
        'mean_anchor_rank': float(np.mean(ranks)) if ranks else None,
        'label_f1': _label_f1(scored),
    }


def _crossing_weight(pair_rows) -> dict:
    """
    The TF-IDF weight alpha* at which P - C equals L - T.

    Both gaps are linear in alpha, so they are fixed by their values at
    alpha = 1 (TF-IDF only) and alpha = 0 (SBERT only), computed here from each
    pair's component cosines whatever splits were requested. alpha* is reported
    only when it lies strictly between 0 and 1. ``maximising_alpha`` is the
    weight in [0, 1] with the widest worst-case gap: alpha* itself when the two
    gaps slope in opposite directions, otherwise an end (0 or 1), which is then
    also given as ``best_end``.
    """
    def gaps_at(component):
        means = {}
        for scenario in SCENARIOS:
            values = [r[component] for r in pair_rows if r['scenario'] == scenario]
            means[scenario] = float(np.mean(values)) if values else None
        return _gaps(means)

    tfidf, sbert = gaps_at('tfidf'), gaps_at('sbert')
    needed = (tfidf['separation_gap'], tfidf['technique_gap'],
              sbert['separation_gap'], sbert['technique_gap'])
    empty = {'alpha': None, 'beta': None, 'maximising_alpha': None,
             'worst_case_gap': None, 'best_end': None}
    if any(v is None for v in needed):
        return empty

    pc_t, lt_t, pc_s, lt_s = needed
    # Gap(alpha) = alpha * Gap(TF-IDF only) + (1 - alpha) * Gap(SBERT only).
    lead_s = pc_s - lt_s       # how far P - C exceeds L - T under SBERT only
    lead_t = lt_t - pc_t       # how far L - T exceeds P - C under TF-IDF only
    denominator = lead_s + lead_t
    crossing = lead_s / denominator if abs(denominator) > 1e-12 else None
    if crossing is not None and not 0.0 < crossing < 1.0:
        crossing = None

    def worst_at(a):
        return min(a * pc_t + (1 - a) * pc_s, a * lt_t + (1 - a) * lt_s)

    candidates = [0.0, 1.0] + ([crossing] if crossing is not None else [])
    best = max(candidates, key=worst_at)
    return {
        'alpha': crossing,
        'beta': 1.0 - crossing if crossing is not None else None,
        'maximising_alpha': best,
        'worst_case_gap': worst_at(best),
        'best_end': best if best in (0.0, 1.0) else None,
    }


def _best(rows, field, *, key='label') -> list[str]:
    """The ``key`` of every row tied for the highest value of ``field``."""
    values = [row[field] for row in rows if row[field] is not None]
    if not values:
        return []
    top = max(values)
    return [
        row[key] for row in rows
        if row[field] is not None and abs(row[field] - top) < 1e-12
    ]

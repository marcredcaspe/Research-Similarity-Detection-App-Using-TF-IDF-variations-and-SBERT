/*
 * Score presentation.
 *
 * The central design decision: a percentage is never shown on its own.
 *
 * The previous UI rendered the score in a ring labelled "match", which invites
 * the one reading that is actually wrong -- that 62% means "62% plagiarised". The
 * score is a weighted cosine between vector representations: a measure of topical
 * similarity, not of copied text. Every score here is paired with its band label and
 * the action that band implies, both supplied by the backend so the interface and
 * the engine cannot drift apart.
 */

import { useState } from 'react'

import { Badge, Icon } from './ui'

/* ── Score ring ──────────────────────────────────────────────────────── */

export function ScoreRing({ value, band, size = 92, label = 'similarity' }) {
  const percent = Math.max(0, Math.min(100, Number(value) || 0))
  const radius = (size - 10) / 2
  const circumference = 2 * Math.PI * radius
  const offset = circumference * (1 - percent / 100)

  return (
    <div
      className="score-ring"
      /* The circumference is published as a variable so the draw-on keyframe
       * in app.css can start the arc from empty. It gives only a `from`; the
       * `to` is the offset set below, so the figure lives in one place. */
      style={{
        '--ring-size': `${size}px`,
        '--band-color': bandColor(band),
        '--ring-circumference': circumference,
      }}
    >
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="var(--border)"
          strokeWidth="5"
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="var(--band-color)"
          strokeWidth="5"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          /* Start the arc at 12 o'clock rather than 3. */
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
          className="score-ring__arc"
        />
      </svg>
      <div className="score-ring__label">
        <strong className="tabular">{percent.toFixed(1)}%</strong>
        <span>{label}</span>
      </div>
    </div>
  )
}

function bandColor(band) {
  return `var(--band-${band || 'minimal'}, var(--brand))`
}

/* ── Interpretation ──────────────────────────────────────────────────── */

export function BandBadge({ interpretation }) {
  if (!interpretation) return null
  return (
    <span
      className="band-badge"
      style={{ '--band-color': bandColor(interpretation.band) }}
    >
      <span className="band-badge__dot" />
      {interpretation.label}
    </span>
  )
}

/**
 * The band label plus its guidance.
 *
 * Shown for the top result, where the interpretation actually drives a decision.
 */
export function InterpretationPanel({ interpretation }) {
  if (!interpretation) return null
  return (
    <div
      className="interpretation"
      style={{ '--band-color': bandColor(interpretation.band) }}
    >
      <div className="interpretation__head">
        <Icon name="gauge" size={16} />
        <strong>{interpretation.label}</strong>
      </div>
      <p>{interpretation.guidance}</p>
    </div>
  )
}

/** The band scale, so a reader can see where a score sits among the thresholds. */
export function ScoreScale({ bands, activeBand }) {
  if (!bands?.length) return null
  /* The backend lists bands highest-threshold first; ascending reads better as
   * a scale. */
  const ascending = [...bands].reverse()

  return (
    <div className="score-scale">
      <p className="eyebrow">How to read this score</p>
      <p className="score-scale__note muted">
        A measure of topical similarity, not of copied text.
      </p>
      <ul>
        {ascending.map((entry) => (
          <li
            key={entry.band}
            className={entry.band === activeBand ? 'is-active' : ''}
            style={{ '--band-color': bandColor(entry.band) }}
          >
            <span className="score-scale__dot" />
            <span className="score-scale__range tabular">
              {Math.round(entry.threshold * 100)}%+
            </span>
            <span className="score-scale__label">{entry.label}</span>
            <span className="score-scale__guidance muted">{entry.guidance}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

/* ── Score breakdown ─────────────────────────────────────────────────── */

/**
 * Component score bars.
 *
 * Only the components that actually ran are shown. In `tfidf` mode there is no
 * SBERT score to display, and inventing a zero for it would misrepresent the
 * calculation.
 */
export function ComponentScores({ scores, engine }) {
  const rows = []
  if (engine.uses_tfidf && scores.tfidf_score !== undefined) {
    rows.push({
      key: 'tfidf',
      label: 'Lexical · TF-IDF',
      detail: `${engine.tfidf_variant} variant`,
      value: scores.tfidf_score,
      weight: engine.uses_sbert ? scores.tfidf_weight_alpha : null,
    })
  }
  if (engine.uses_sbert && scores.sbert_score !== undefined) {
    rows.push({
      key: 'sbert',
      label: 'Semantic · SBERT',
      detail: engine.sbert_model,
      value: scores.sbert_score,
      weight: engine.uses_tfidf ? scores.sbert_weight_beta : null,
    })
  }
  if (!rows.length) return null

  return (
    <div className="component-scores">
      {rows.map((row) => (
        <div key={row.key} className="component-scores__row">
          <div className="component-scores__meta">
            <strong>{row.label}</strong>
            <span className="muted">{row.detail}</span>
          </div>
          <div className="component-scores__bar">
            <div
              className={`component-scores__fill component-scores__fill--${row.key}`}
              style={{ width: `${Math.max(0, Math.min(100, row.value * 100))}%` }}
            />
          </div>
          <div className="component-scores__value tabular">
            <strong>{(row.value * 100).toFixed(1)}%</strong>
            {row.weight != null && (
              <span className="muted">weight {row.weight}</span>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}

/* ── Step-by-step calculation ────────────────────────────────────────── */

/**
 * `full` is the administrator's view: every shared term rather than the top
 * ten, with the normalized weights that multiply to each contribution, at full
 * precision, sortable and filterable.
 */
export function CalculationBreakdown({ result, engine, full = false }) {
  const [tab, setTab] = useState(engine.uses_tfidf ? 'tfidf' : 'sbert')
  const tabs = [
    engine.uses_tfidf && result.tfidf_breakdown && { id: 'tfidf', label: 'TF-IDF calculation' },
    engine.uses_sbert && result.sbert_breakdown && { id: 'sbert', label: 'SBERT calculation' },
    { id: 'total', label: 'Final score' },
  ].filter(Boolean)

  return (
    <div className="calculation">
      <div className="calculation__tabs" role="tablist">
        {tabs.map((entry) => (
          <button
            key={entry.id}
            role="tab"
            aria-selected={tab === entry.id}
            className={tab === entry.id ? 'is-active' : ''}
            onClick={() => setTab(entry.id)}
          >
            {entry.label}
          </button>
        ))}
      </div>

      <div className="calculation__body" role="tabpanel">
        {tab === 'tfidf' && <TfidfSteps breakdown={result.tfidf_breakdown} full={full} />}
        {tab === 'sbert' && <SbertSteps breakdown={result.sbert_breakdown} />}
        {tab === 'total' && <TotalStep scores={result.scores} engine={engine} />}
      </div>
    </div>
  )
}

/* The term table's columns. `full` marks the ones only the administrator's view
 * carries; `places` is the precision there (the standard view uses `short`). */
const TERM_COLUMNS = [
  { key: 'term', label: 'Term', text: true },
  { key: 'query_raw_count', label: 'Query count' },
  { key: 'doc_raw_count', label: 'Doc count' },
  { key: 'query_tf', label: 'Query TF', places: 6, short: 3 },
  { key: 'doc_tf', label: 'Doc TF', places: 6, short: 3 },
  { key: 'document_frequency', label: 'Docs with term' },
  { key: 'idf', label: 'IDF', places: 6, short: 3 },
  { key: 'query_weight_normalized', label: 'Query weight', places: 6, full: true },
  { key: 'doc_weight_normalized', label: 'Doc weight', places: 6, full: true },
  { key: 'contribution', label: 'Contribution', places: 6, short: 4 },
  { key: 'share', label: 'Share of score', full: true },
]

function TfidfSteps({ breakdown, full = false }) {
  const [sort, setSort] = useState({ key: 'contribution', descending: true })
  const [filter, setFilter] = useState('')
  if (!breakdown) return null
  const { variant, term_frequency: tf, inverse_document_frequency: idf,
    tfidf_weights: weights, cosine_similarity: cosine } = breakdown

  /* Document frequency comes from the IDF section; joining it onto the weight
   * rows lets one table show the whole per-term calculation. */
  const dfByTerm = Object.fromEntries(
    (idf?.terms ?? []).map((entry) => [entry.term, entry.document_frequency]),
  )
  const columns = TERM_COLUMNS.filter((column) => full || !column.full)
  const cosineScore = cosine?.cosine_score || 0
  const allRows = (weights?.terms ?? []).map((row) => ({
    ...row,
    document_frequency: dfByTerm[row.term],
    share: cosineScore ? row.contribution / cosineScore : 0,
  }))
  const needle = filter.trim().toLowerCase()
  const rows = (needle ? allRows.filter((row) => row.term.includes(needle)) : allRows)
  if (full) {
    rows.sort((a, b) => {
      const order = sort.key === 'term'
        ? a.term.localeCompare(b.term)
        : (a[sort.key] ?? 0) - (b[sort.key] ?? 0)
      return sort.descending ? -order : order
    })
  }

  function cell(row, column) {
    const value = row[column.key]
    if (value === undefined || value === null) return '—'
    if (column.key === 'share') return `${(value * 100).toFixed(2)}%`
    const places = full ? column.places : column.short
    return places ? value.toFixed(places) : value
  }

  function sortBy(key) {
    setSort((current) => ({
      key,
      descending: current.key === key ? !current.descending : key !== 'term',
    }))
  }

  const sharedCount = tf?.shared_term_count ?? allRows.length
  const allListed = cosine?.shown_term_count !== undefined && cosine.shown_term_count >= sharedCount

  return (
    <div className="steps">
      <Step
        number="1"
        title="Term frequency"
        formula={variant?.tf_formula}
        description={`${variant?.label}. ${variant?.rationale ?? ''}`}
      >
        <dl className="stat-pairs">
          <Pair label="Query terms" value={tf?.query_token_count} />
          <Pair label="Document terms" value={tf?.doc_token_count} />
          <Pair label="Shared terms" value={tf?.shared_term_count} />
        </dl>
      </Step>

      <Step
        number="2"
        title="Inverse document frequency"
        formula={variant?.idf_formula}
        description={idf?.description}
      >
        <p className="muted">
          Computed across {idf?.total_documents} archived studies.
        </p>
      </Step>

      <Step
        number="3"
        title="Weights and per-term contribution"
        formula={weights?.formula}
        description={weights?.description}
      >
        {full && allRows.length > 0 && (
          <div className="term-table__tools">
            <input
              type="search"
              className="input input--sm"
              placeholder="Filter terms"
              aria-label="Filter shared terms"
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
            />
            <span className="muted tabular">
              {needle ? `${rows.length} of ${allRows.length}` : allRows.length} shared terms
            </span>
          </div>
        )}
        {/* The table scrolls inside a fixed-height frame, both ways, so listing
          * every shared term never makes the card taller. The header row stays
          * in view while the rows scroll beneath it. */}
        <div className={`term-table-frame ${full ? 'term-table-frame--full' : ''}`}>
          <table className="term-table">
            <thead>
              <tr>
                {columns.map((column) => (
                  <th
                    key={column.key}
                    scope="col"
                    aria-sort={
                      full && sort.key === column.key
                        ? (sort.descending ? 'descending' : 'ascending')
                        : undefined
                    }
                  >
                    {full ? (
                      <button
                        type="button"
                        className="term-table__sort"
                        onClick={() => sortBy(column.key)}
                      >
                        {column.label}
                        {sort.key === column.key && (sort.descending ? ' ↓' : ' ↑')}
                      </button>
                    ) : column.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.term}>
                  {columns.map((column) => (column.text ? (
                    <th key={column.key} scope="row">{row.term}</th>
                  ) : (
                    <td
                      key={column.key}
                      className={`tabular ${column.key === 'contribution' ? 'term-table__contribution' : ''}`}
                    >
                      {cell(row, column)}
                    </td>
                  )))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!weights?.terms?.length && (
          <p className="muted">
            No terms are shared between the query and this study.
          </p>
        )}
      </Step>

      <Step
        number="4"
        title="Cosine similarity"
        formula={cosine?.formula}
        description={cosine?.description}
      >
        <dl className="stat-pairs">
          <Pair label="Query magnitude" value={cosine?.query_magnitude} />
          <Pair label="Document magnitude" value={cosine?.doc_magnitude} />
          <Pair label="Dot product" value={cosine?.dot_product} />
          <Pair label="Cosine score" value={cosine?.cosine_score} emphasis />
        </dl>
        {/* Both vectors are unit length, so the listed terms should sum to the
         * cosine. Showing the residual makes that verifiable by hand. */}
        {cosine?.top_terms_explain !== undefined && (allListed ? (
          <p className="muted steps__note">
            All {sharedCount} shared terms are listed above. Their contributions sum
            to {cosine.top_terms_explain.toFixed(6)}, the cosine score, with{' '}
            {Math.abs(cosine.remaining_terms_explain).toFixed(6)} left over.
          </p>
        ) : (
          <p className="muted steps__note">
            The terms listed above account for {cosine.top_terms_explain.toFixed(4)} of
            this score; the remaining {cosine.remaining_terms_explain.toFixed(4)} comes
            from shared terms outside the top ten.
          </p>
        ))}
      </Step>
    </div>
  )
}

function SbertSteps({ breakdown }) {
  if (!breakdown) return null
  const { wordpiece_tokenization: wp, embedding_generation: embedding,
    cosine_similarity: cosine, angular_distance: angular } = breakdown

  return (
    <div className="steps">
      <Step number="1" title="WordPiece tokenisation" description={wp?.description}>
        {wp?.available === false ? (
          <p className="muted">{wp.note}</p>
        ) : (
          <>
            <p className="muted">
              Query: {wp?.query_token_count} subword tokens · Document:{' '}
              {wp?.doc_token_count} subword tokens
            </p>
            <div className="token-chips">
              {(wp?.query_wordpiece_tokens ?? []).map((token, index) => (
                <code key={`${token}-${index}`}>{token}</code>
              ))}
            </div>
          </>
        )}
      </Step>

      <Step number="2" title="Embedding generation" description={embedding?.description}>
        <dl className="stat-pairs">
          <Pair label="Model" value={embedding?.model_name} />
          <Pair label="Dimensions" value={embedding?.embedding_dimension} />
          <Pair label="Query norm" value={embedding?.query_vector_norm} />
          <Pair label="Document norm" value={embedding?.doc_vector_norm} />
        </dl>
        <p className="muted steps__note">
          First 8 of {embedding?.embedding_dimension} dimensions:{' '}
          <code>[{(embedding?.query_vector_sample ?? []).join(', ')}, …]</code>
        </p>
      </Step>

      <Step
        number="3"
        title="Cosine similarity"
        formula={cosine?.formula}
        description={cosine?.description}
      >
        <dl className="stat-pairs">
          <Pair label="Dot product" value={cosine?.dot_product} />
          <Pair label="Cosine score" value={cosine?.cosine_score} emphasis />
        </dl>
      </Step>

      <Step
        number="4"
        title="Angular distance"
        formula={angular?.formula}
        description={angular?.description}
      >
        <dl className="stat-pairs">
          <Pair label="Radians" value={angular?.angular_distance_radians} />
          <Pair label="Degrees" value={angular?.angular_distance_degrees} />
          <Pair label="Angular similarity" value={angular?.angular_similarity} />
        </dl>
      </Step>
    </div>
  )
}

function TotalStep({ scores, engine }) {
  return (
    <div className="steps">
      <Step
        number="="
        title="Final score"
        formula={engine.formula}
        description={
          engine.uses_tfidf && engine.uses_sbert
            ? 'The two component scores are combined using the configured weights.'
            : 'A single component is active, so its cosine is the final score.'
        }
      >
        {scores.computation && (
          <p className="formula-result tabular">{scores.computation}</p>
        )}
        <dl className="stat-pairs">
          {scores.tfidf_score !== undefined && (
            <Pair label="TF-IDF cosine" value={scores.tfidf_score} />
          )}
          {scores.sbert_score !== undefined && (
            <Pair label="SBERT cosine" value={scores.sbert_score} />
          )}
          <Pair label="Final score" value={scores.total_score} emphasis />
        </dl>
        {scores.interpretation && (
          <InterpretationPanel interpretation={scores.interpretation} />
        )}
      </Step>
    </div>
  )
}

function Step({ number, title, formula, description, children }) {
  return (
    <section className="step">
      <div className="step__marker" aria-hidden="true">
        {number}
      </div>
      <div className="step__content">
        <h4>{title}</h4>
        {formula && <code className="step__formula">{formula}</code>}
        {description && <p className="muted">{description}</p>}
        {children}
      </div>
    </section>
  )
}

function Pair({ label, value, emphasis }) {
  if (value === undefined || value === null) return null
  return (
    <div className={`stat-pairs__item ${emphasis ? 'is-emphasis' : ''}`}>
      <dt>{label}</dt>
      <dd className="tabular">{value}</dd>
    </div>
  )
}

/* ── Engine status ───────────────────────────────────────────────────────
 *
 * Read-only by design: mode and variant are chosen in the backend's settings.py.
 * The interface's job is to state which configuration produced the numbers, so a
 * screenshot of a result is self-explanatory.
 */
/**
 * Picks a scoring combination: for the next comparison on the analyse screen,
 * and for how the archive is sorted into research domains on the archive
 * screen. Both use the same seven presets.
 *
 * The options come from the server rather than being listed here, so the
 * selector cannot offer a combination the engine does not implement.
 *
 * Grouped into a select rather than laid out as seven buttons: the choice is
 * made once and then left alone, so it does not warrant the space a button row
 * would take from the form it sits beside.
 *
 * Only administrators may switch. Everyone else gets `locked`, which states the
 * method in use without offering a control; the server refuses a non-default
 * method from those accounts in any case.
 */
export function EngineSelector({
  presets, value, onChange, disabled, components,
  label = 'Scoring method', id = 'engine-preset', locked = false,
}) {
  if (!presets?.length) return null

  const selected = presets.find((p) => p.key === value)
  const sbertOffline = components?.sbert && !components.sbert.available

  if (locked) {
    return (
      <div className="engine-selector engine-selector--locked">
        <span className="eyebrow">{label}</span>
        <p className="engine-selector__fixed">{selected?.label ?? '—'}</p>
        <p className="engine-selector__hint muted">
          Set by an administrator.
        </p>
      </div>
    )
  }

  const groups = [
    { label: 'Hybrid (TF-IDF + SBERT)', items: presets.filter((p) => p.mode === 'hybrid') },
    { label: 'Lexical only (TF-IDF)', items: presets.filter((p) => p.mode === 'tfidf') },
    { label: 'Semantic only', items: presets.filter((p) => p.mode === 'sbert') },
  ].filter((g) => g.items.length)

  return (
    <div className="engine-selector">
      <label htmlFor={id} className="eyebrow">
        {label}
      </label>

      <div className="select">
        <select
          id={id}
          className="input"
          value={value}
          disabled={disabled}
          onChange={(event) => onChange(event.target.value)}
        >
          {groups.map((group) => (
            <optgroup key={group.label} label={group.label}>
              {group.items.map((preset) => (
                <option key={preset.key} value={preset.key}>
                  {preset.label}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
        <Icon name="chevron" size={14} className="select__chevron" />
      </div>

      {/* A combination that needs SBERT while SBERT is offline will silently
        * fall back to lexical scoring, so say so before the run rather than
        * only afterwards in the results. */}
      {sbertOffline && selected?.uses_sbert && (
        <p className="engine-selector__warning">
          {selected.mode === 'sbert'
            ? 'Semantic scoring unavailable. This method cannot run.'
            : 'Semantic scoring unavailable. This will use word matching only.'}
        </p>
      )}
    </div>
  )
}

export function EngineStatus({ engine, components, compact = false }) {
  if (!engine) return null
  const sbertOffline = components?.sbert && !components.sbert.available

  return (
    <div className={`engine-status ${compact ? 'engine-status--compact' : ''}`}>
      <div className="engine-status__row">
        <Badge tone="brand">{engine.mode_label ?? engine.mode}</Badge>
        {engine.uses_tfidf && (
          <Badge tone="neutral">{engine.tfidf_variant} TF-IDF</Badge>
        )}
        {engine.degraded && <Badge tone="warning">Degraded</Badge>}
      </div>
      <code className="engine-status__formula">{engine.formula}</code>
      {sbertOffline && !compact && (
        <p className="engine-status__note">
          Semantic scoring unavailable. Word matching only.
        </p>
      )}
    </div>
  )
}

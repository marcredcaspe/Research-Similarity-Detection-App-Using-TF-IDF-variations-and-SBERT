/*
 * Research field components.
 *
 * Two things: the domain distribution chart shown on the archive screen, and
 * the classification readout shown after an analysis.
 *
 * The chart is also the archive's filter. Keeping a separate row of filter
 * chips alongside it would give the same control twice, so selecting a bar is
 * how the list is narrowed.
 *
 * Field colours come from the taxonomy on the server, so the chart, the record
 * badges and the documentation cannot drift apart on what colour a field is.
 */

/* ── Domain distribution ─────────────────────────────────────────────── */

export function DomainChart({ domains, total, selected, onSelect, loading }) {
  if (loading) {
    return (
      <div className="domain-chart" aria-hidden="true">
        {Array.from({ length: 6 }, (_, i) => (
          <div className="domain-chart__row is-loading" key={i}>
            <span className="domain-chart__label" />
            <span className="domain-chart__track" />
          </div>
        ))}
      </div>
    )
  }

  const rows = (domains ?? []).filter((d) => d.count)
  if (!rows.length) return null

  // Bars are scaled against the largest domain rather than the whole archive.
  // Against the total, the smallest fields would be a sliver two pixels wide
  // and unreadable; against the peak, the comparison between them stays legible.
  const peak = Math.max(...rows.map((r) => r.count))

  return (
    <div className="domain-chart">
      <button
        className={`domain-chart__row domain-chart__row--all ${selected ? '' : 'is-active'}`}
        onClick={() => onSelect('')}
        aria-pressed={!selected}
      >
        <span className="domain-chart__label">All domains</span>
        <span className="domain-chart__track" aria-hidden="true">
          <span className="domain-chart__fill" style={{ width: '100%' }} />
        </span>
        <span className="domain-chart__value tabular">{total}</span>
      </button>

      {rows.map((row) => {
        const active = selected === row.key
        return (
          <button
            key={row.key}
            className={`domain-chart__row ${active ? 'is-active' : ''}`}
            style={{ '--field': row.accent }}
            onClick={() => onSelect(active ? '' : row.key)}
            aria-pressed={active}
            title={`${row.count} of ${total} studies (${row.percentage}%)`}
          >
            <span className="domain-chart__label">{row.label}</span>
            <span className="domain-chart__track" aria-hidden="true">
              <span
                className="domain-chart__fill"
                style={{ width: `${Math.max(3, (row.count / peak) * 100)}%` }}
              />
            </span>
            <span className="domain-chart__value tabular">
              {row.count}
              <small>{row.percentage}%</small>
            </span>
          </button>
        )
      })}
    </div>
  )
}

/* ── Classification of a submitted proposal ──────────────────────────── */

/* `plain` drops the affinity percentages, which are the classifier's own
 * scores rather than anything a student acts on. */
export function ProposalClassification({ classification, plain = false }) {
  if (!classification) return null
  const { domain, technique } = classification

  return (
    <div className="proposal-class">
      <p className="eyebrow">Your proposal reads as</p>
      <div className="proposal-class__row">
        <ClassChip
          label={domain.label}
          confidence={plain ? null : domain.confidence}
          caption="research domain"
        />
        <ClassChip
          label={technique.label}
          confidence={plain ? null : technique.confidence}
          caption="technique"
        />
      </div>
      {domain.matched_anchors?.length > 0 && (
        <p className="proposal-class__terms muted">
          Matched on: {domain.matched_anchors.slice(0, 8).join(', ')}
        </p>
      )}
      {/* A small margin means the proposal sits between two domains. Saying so
        * is more useful than presenting a single label as settled. */}
      {domain.margin < 0.08 && (
        <p className="proposal-class__caveat">
          Also close to other fields.
        </p>
      )}
    </div>
  )
}

function ClassChip({ label, confidence, caption }) {
  return (
    <div className="class-chip">
      <strong>{label}</strong>
      <span className="muted">
        {caption}
        {confidence != null && <> &middot; {Math.round(confidence * 100)}% affinity</>}
      </span>
    </div>
  )
}

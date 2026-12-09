/*
 * Comparison history.
 *
 * Each entry records the mode and TF-IDF variant that produced it. That matters
 * now that both are configurable: without them a stored score is uninterpretable,
 * since the same query yields different numbers under different settings.
 */

import { useCallback } from 'react'
import { useNavigate } from 'react-router-dom'

import { similarity } from '../api/endpoints'
import { PageHeader } from '../components/AppShell'
import { useAuth } from '../context/AuthContext'
import { usePaginatedResource } from '../hooks/usePaginatedResource'
import {
  Badge,
  Button,
  Card,
  EmptyState,
  Feedback,
  LoadingState,
  Pagination,
  formatDateTime,
  truncate,
} from '../components/ui'

export function HistoryPage() {
  const navigate = useNavigate()
  // The scoring method is staff detail; a student's entries are all scored the
  // same way, so naming it on each one tells them nothing.
  const { role } = useAuth()
  const showMethod = role !== 'student'

  const fetcher = useCallback(
    ({ page, pageSize }) => similarity.history({ page, pageSize }),
    [],
  )
  const resource = usePaginatedResource(fetcher, { pageSize: 10 })

  if (resource.loading) return <LoadingState label="Loading history…" />

  if (resource.error) {
    return <Feedback tone="error">{resource.error}</Feedback>
  }

  if (!resource.items.length) {
    return (
      <EmptyState
        icon="history"
        title="No comparisons yet"
        description="Comparisons you run will appear here."
        action={<Button onClick={() => navigate('/analyse')}>Run an analysis</Button>}
      />
    )
  }

  return (
    <div className="history">
      {/* Every other content page carries a heading; this one did not, which
        * left the top nav as the only thing saying where you were. */}
      <PageHeader
        title="Comparison history"
      />

      {resource.items.map((entry) => (
        <Card key={entry.id} className="history__item" as="article">
          <div className="history__head">
            <div>
              <h3>{entry.query_title}</h3>
              <p className="muted">
                {/* No author line: every entry here is the reader's own, so
                  * naming them on each row would state the obvious. */}
                {formatDateTime(entry.created_at)} · {entry.documents_compared}{' '}
                studies compared
              </p>
            </div>
            {showMethod && (
              <div className="history__config">
                <Badge tone="brand">{entry.mode}</Badge>
                {entry.tfidf_variant && entry.mode !== 'sbert' && (
                  <Badge tone="neutral">{entry.tfidf_variant}</Badge>
                )}
                {entry.degraded && <Badge tone="warning">degraded</Badge>}
              </div>
            )}
          </div>

          {entry.results_json?.length > 0 ? (
            <ol className="history__results">
              {entry.results_json.slice(0, 5).map((item) => (
                <li key={`${entry.id}-${item.research_id}`}>
                  <span
                    className="history__band"
                    style={{
                      '--band-color': `var(--band-${item.band}, var(--brand))`,
                    }}
                    aria-hidden="true"
                  />
                  <span className="history__score tabular">
                    {item.total_percentage?.toFixed(1)}%
                  </span>
                  <span className="history__title">{truncate(item.title, 90)}</span>
                </li>
              ))}
            </ol>
          ) : (
            <p className="muted">No matches were returned for this comparison.</p>
          )}
        </Card>
      ))}

      <Pagination
        page={resource.page}
        numPages={resource.numPages}
        count={resource.count}
        onChange={resource.setPage}
        label="comparisons"
      />
    </div>
  )
}

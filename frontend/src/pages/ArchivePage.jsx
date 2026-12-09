/*
 * The research archive: a paginated, searchable list of indexed studies.
 */

import { useCallback, useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'

import { describeError } from '../api/client'
import { archive } from '../api/endpoints'
import { useAuth } from '../context/AuthContext'
import { useEngineConfig } from '../hooks/useEngineConfig'
import { useTrends } from '../hooks/useTrends'
import { PageHeader } from '../components/AppShell'
import { EngineSelector } from '../components/ScoreDisplay'
import { DomainChart } from '../components/Trends'
import { usePaginatedResource } from '../hooks/usePaginatedResource'
import {
  Button,
  Card,
  EmptyState,
  Feedback,
  Icon,
  Pagination,
  Skeleton,
  TextInput,
  Toast,
  formatDate,
  truncate,
  useConfirm,
} from '../components/ui'

//: Characters of an abstract shown before "Show full abstract".
const ABSTRACT_PREVIEW = 300

export function ArchivePage() {
  // Faculty and administrators manage the archive; students read it.
  const { canManageArchive, isAdmin } = useAuth()
  const { engine, components, presets } = useEngineConfig()
  /* The domain and the classification method live in the URL, so the filtered
   * view stays shareable and the browser's back button steps through changes. */
  const [params, setParams] = useSearchParams()
  const domain = params.get('domain') ?? ''
  /* The classification method sorts the archive into domains the way the
   * scoring method on the analyse screen scores a comparison. Empty, or the
   * configured default, means the labels stored on each record; any other
   * preset is a preview computed for this viewer and saved nowhere. Only an
   * administrator may switch; for anyone else a `method` in the URL is
   * ignored, as the server would refuse it. */
  const method = isAdmin ? (params.get('method') ?? '') : ''
  const preset = method && method !== engine?.preset ? method : ''
  const {
    domains,
    archive: archiveStats,
    method: activeMethod,
    loading: trendsLoading,
    error: trendsError,
  } = useTrends(preset)
  const [searchInput, setSearchInput] = useState('')
  const [search, setSearch] = useState('')
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const { confirm, dialog } = useConfirm()
  // Ids of the studies whose full abstract is open. Every role can expand one.
  const [expanded, setExpanded] = useState(() => new Set())

  const toggleAbstract = (id) =>
    setExpanded((current) => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })

  /* The search runs only when the user asks for it (Search button or Enter),
   * not while typing. */
  const runSearch = (event) => {
    event?.preventDefault()
    setSearch(searchInput.trim())
    // Fold the chart away so the matching studies are in view at once.
    if (searchInput.trim()) setChartOpen(false)
  }

  const clearSearch = () => {
    setSearchInput('')
    setSearch('')
    setChartOpen(true)
  }

  /* The domain chart is tall; it can be folded so the studies below it are in
   * view, and folds itself when a search is run. */
  const [chartOpen, setChartOpen] = useState(true)

  const fetcher = useCallback(
    ({ page, pageSize }) => archive.list({ page, pageSize, search, domain, preset }),
    [search, domain, preset],
  )

  const resource = usePaginatedResource(fetcher, {
    pageSize: 12,
    deps: [search, domain, preset],
  })
  const { setPage } = resource

  /* A new search or filter returns to page one; a narrow result set would
   * otherwise land on a page that no longer exists. */
  useEffect(() => setPage(1), [search, domain, preset, setPage])

  const selectDomain = (key) => {
    const next = new URLSearchParams(params)
    if (key) next.set('domain', key)
    else next.delete('domain')
    setParams(next, { replace: true })
  }

  /* Choosing the default drops the parameter, so the plain archive URL always
   * means the stored labels. */
  const selectMethod = (key) => {
    const next = new URLSearchParams(params)
    if (key && key !== engine?.preset) next.set('method', key)
    else next.delete('method')
    setParams(next, { replace: true })
  }

  const defaultLabel = presets.find((p) => p.key === engine?.preset)?.label

  const activeDomain = domains?.find((d) => d.key === domain)

  async function remove(item) {
    const confirmed = await confirm({
      title: 'Remove this study?',
      detail: item.title,
      message: 'It will be moved to the recycle bin and no longer used in comparisons. You can restore it from the recycle bin for 30 days.',
      confirmLabel: 'Remove',
    })
    if (!confirmed) return

    setNotice('')
    setError('')
    try {
      await archive.remove(item.id)
      setNotice('The study was moved to the recycle bin.')
      resource.reload()
    } catch (caught) {
      setError(describeError(caught, 'The record could not be removed.'))
    }
  }

  return (
    <div className="page archive">
      {dialog}
      <PageHeader
        title="Research archive"
        description={activeDomain ? activeDomain.label : undefined}
      />

      <div className="archive__toolbar">
        <form className="archive__search" role="search" onSubmit={runSearch}>
          <div className="search">
            <Icon name="search" size={16} className="search__icon" />
            <TextInput
              type="search"
              value={searchInput}
              onChange={(event) => {
                setSearchInput(event.target.value)
                // The browser's own clear (×) empties the box; show everything again.
                if (!event.target.value) setSearch('')
              }}
              placeholder="Search titles…"
              aria-label="Search the archive by title"
            />
          </div>
          <Button type="submit" variant="secondary">Search</Button>
        </form>
        {canManageArchive && (
          <div className="archive__toolbar-actions">
            <Link to="/archive/bin" className="btn btn--ghost btn--md">
              <Icon name="trash" size={16} />
              <span>Recycle bin</span>
            </Link>
            <Link to="/archive/new" className="btn btn--primary btn--md">
              <Icon name="add" size={16} />
              <span>Add research</span>
            </Link>
          </div>
        )}
      </div>

      {/* The one chart in the system. It shows how the archive is distributed
        * across research domains and is simultaneously the filter, so a reader
        * can go from a share straight to the studies behind it. */}
      <Card className={`archive__chart ${chartOpen ? '' : 'is-collapsed'}`}>
        <div className="panel__head">
          <h2>Research domains</h2>
          {trendsLoading && (
            <span className="muted">
              {preset ? 'classifying the archive…' : 'loading…'}
            </span>
          )}
          <button
            type="button"
            className="archive__chart-toggle"
            aria-expanded={chartOpen}
            aria-controls="archive-chart-body"
            onClick={() => setChartOpen((open) => !open)}
          >
            {chartOpen ? 'Hide chart' : 'Show chart'}
            <Icon name="chevron" size={14} className="archive__chart-chevron" />
          </button>
        </div>

        {chartOpen && (
        <div id="archive-chart-body" className="archive__chart-body">
        {/* Only administrators can switch the classification method, so only they
          * see it; for everyone else the chart simply uses the saved domains. */}
        {isAdmin && (
          <div className="archive__method">
            <EngineSelector
              id="classification-preset"
              label="Classification method"
              presets={presets}
              value={method || engine?.preset || ''}
              onChange={selectMethod}
              disabled={trendsLoading}
              components={components}
              engine={engine}
            />
            {preset && activeMethod && !activeMethod.stored && (
              <p className="archive__method-note muted">
                Preview for you only. The saved domains
                {defaultLabel ? ` use ${defaultLabel}` : ' are unchanged'}.
              </p>
            )}
          </div>
        )}

        <Feedback tone="warning">{activeMethod?.warnings?.join(' ')}</Feedback>
        <Feedback tone="error">{trendsError}</Feedback>

        <DomainChart
          domains={domains}
          total={archiveStats?.total ?? 0}
          selected={domain}
          onSelect={selectDomain}
          loading={trendsLoading}
        />
        </div>
        )}
      </Card>

      {/* Only the count. Index coverage is a maintenance figure and lives on
        * the engine-health panel, where the person who can act on it is. */}
      <div className="archive__stats">
        <Stat
          label={search || domain ? 'Matching' : 'Studies'}
          value={resource.count}
        />
      </div>

      {/* Shown on screen rather than above the list, where it was out of view
        * after removing a study further down the page. */}
      <Toast onDismiss={() => setNotice('')}>{notice}</Toast>
      <Feedback tone="error" onDismiss={() => setError('')}>
        {error || resource.error}
      </Feedback>

      {resource.loading ? (
        <div className="archive__list">
          {Array.from({ length: 4 }, (_, index) => (
            <Card key={index}>
              <Skeleton lines={3} />
            </Card>
          ))}
        </div>
      ) : resource.items.length === 0 ? (
        <EmptyState
          icon="archive"
          title={search ? 'No studies match that search' : 'The archive is empty'}
          description={
            search
              ? 'Try a shorter or more general term.'
              : 'No studies have been added yet.'
          }
          action={
            search ? (
              <Button variant="ghost" onClick={clearSearch}>
                Clear search
              </Button>
            ) : null
          }
        />
      ) : (
        <div className="archive__list">
          {resource.items.map((item) => (
            <Card key={item.id} className="archive__item" as="article">
              <div className="archive__item-head">
                <h3>{item.title}</h3>
                <div className="archive__item-tags">
                  {item.research_domain && item.domain_label && (
                    <span
                      className="field-chip"
                      style={{ '--field': item.domain_accent }}
                    >
                      {item.domain_label}
                    </span>
                  )}
                </div>
              </div>
              <p className="muted">
                {expanded.has(item.id) ? item.abstract : truncate(item.abstract, ABSTRACT_PREVIEW)}
              </p>
              {item.abstract.length > ABSTRACT_PREVIEW && (
                <button
                  type="button"
                  className="archive__more"
                  aria-expanded={expanded.has(item.id)}
                  onClick={() => toggleAbstract(item.id)}
                >
                  {expanded.has(item.id) ? 'Show less' : 'Show full abstract'}
                </button>
              )}
              {/* Faculty and administrators see who added a record; only
                * administrators also see when. Students see neither. */}
              {canManageArchive && (
                <footer className="archive__item-foot">
                  <span className="muted">
                    {[
                      `Added by ${item.added_by_email}`,
                      isAdmin && formatDate(item.created_at),
                      item.token_count ? `${item.token_count} tokens` : '',
                    ].filter(Boolean).join(' · ')}
                  </span>
                  <div className="archive__item-actions">
                    <Link to={`/archive/${item.id}/edit`} className="archive__edit">
                      <Icon name="edit" size={14} />
                      Edit
                    </Link>
                    <button className="archive__remove" onClick={() => remove(item)}>
                      <Icon name="trash" size={14} />
                      Remove
                    </button>
                  </div>
                </footer>
              )}
            </Card>
          ))}
        </div>
      )}

      <Pagination
        page={resource.page}
        numPages={resource.numPages}
        count={resource.count}
        onChange={resource.setPage}
        label="records"
      />
    </div>
  )
}

function Stat({ label, value, tone = 'default' }) {
  return (
    <div className={`stat stat--${tone}`}>
      <strong className="tabular">{value ?? '—'}</strong>
      <span>{label}</span>
    </div>
  )
}

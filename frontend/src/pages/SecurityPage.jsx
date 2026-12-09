/*
 * Security overview: login monitoring. Administrators only.
 *
 * The counters come from the server's whole-collection summary, not from the
 * current page. The previous version derived them with
 * `logs.filter(x => x.success).length` over page one, so with pagination on, the
 * totals were capped at the page size and simply wrong.
 */

import { useCallback, useState } from 'react'

import { admin } from '../api/endpoints'
import { useEngineConfig } from '../hooks/useEngineConfig'
import { usePaginatedResource } from '../hooks/usePaginatedResource'
import { PageHeader } from '../components/AppShell'
import {
  Badge,
  Card,
  EmptyState,
  Feedback,
  Icon,
  LoadingState,
  Pagination,
  SectionHeading,
  formatDateTime,
  truncate,
} from '../components/ui'

const FILTERS = [
  { value: undefined, label: 'All attempts' },
  { value: 'true', label: 'Successful' },
  { value: 'false', label: 'Failed' },
]

export function SecurityPage() {
  const [filter, setFilter] = useState(undefined)
  const { indexHealth } = useEngineConfig()

  const fetcher = useCallback(
    ({ page, pageSize }) => admin.loginLogs({ page, pageSize, success: filter }),
    [filter],
  )
  const resource = usePaginatedResource(fetcher, { pageSize: 25, deps: [filter] })

  const summary = resource.extra

  return (
    <div className="security">
      <PageHeader
        title="Security"
      />

      <div className="security__cards">
        <MetricCard
          icon="shield"
          label="Recorded attempts"
          value={summary?.total_attempts}
          note="Successful and failed."
        />
        <MetricCard
          icon="check"
          label="Successful"
          value={summary?.successful}
          tone="success"
          note="Completed sign-ins."
        />
        <MetricCard
          icon="alert"
          label="Failed"
          value={summary?.failed}
          tone={summary?.failed > 0 ? 'warning' : 'default'}
          note="Rate limited per address."
        />
        <MetricCard
          icon="users"
          label="Distinct emails"
          value={summary?.distinct_emails}
          note="Including unknown addresses."
        />
      </div>

      <Card>
        <SectionHeading
          title="Access log"
          description="Sign-in attempts are rate limited, and an account locks after five failed attempts in a row."
          actions={
            <div className="security__filters" role="group" aria-label="Filter attempts">
              {FILTERS.map((entry) => (
                <button
                  key={entry.label}
                  className={filter === entry.value ? 'is-active' : ''}
                  aria-pressed={filter === entry.value}
                  onClick={() => setFilter(entry.value)}
                >
                  {entry.label}
                </button>
              ))}
            </div>
          }
        />

        <Feedback tone="error">{resource.error}</Feedback>

        {resource.loading ? (
          <LoadingState label="Loading the access log…" />
        ) : resource.items.length === 0 ? (
          <EmptyState
            icon="shield"
            title="No sign-ins yet"
            description="Attempts appear here as soon as someone signs in."
          />
        ) : (
          <div className="scroll-x">
            <table className="log-table">
              <caption className="sr-only">Login attempts</caption>
              <thead>
                <tr>
                  <th scope="col">Outcome</th>
                  <th scope="col">Email attempted</th>
                  <th scope="col">IP address</th>
                  <th scope="col">When</th>
                  <th scope="col">Client</th>
                </tr>
              </thead>
              <tbody>
                {resource.items.map((log) => (
                  <tr key={log.id}>
                    <td>
                      <Badge tone={log.success ? 'success' : 'danger'}>
                        {log.success ? 'Signed in' : 'Denied'}
                      </Badge>
                    </td>
                    <th scope="row">{log.email_attempted}</th>
                    <td className="tabular">{log.ip_address}</td>
                    <td className="muted">{formatDateTime(log.login_time)}</td>
                    <td className="muted log-table__agent" title={log.user_agent}>
                      {truncate(log.user_agent, 46) || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <Pagination
          page={resource.page}
          numPages={resource.numPages}
          count={resource.count}
          onChange={resource.setPage}
          label="attempts"
        />
      </Card>

      <AccountActivity />

      {indexHealth && (
        <Card>
          <SectionHeading
            title="Index coverage"
            description="Records without an index are processed on every comparison."
          />
          <div className="security__health">
            <HealthRow
              label="Total archive records"
              value={indexHealth.total_records}
            />
            <HealthRow
              label="With a stored token index"
              value={indexHealth.lexically_indexed}
              total={indexHealth.total_records}
            />
            <HealthRow
              label="With a stored SBERT embedding"
              value={indexHealth.semantically_indexed}
              total={indexHealth.total_records}
            />
          </div>
          {indexHealth.hint && <Feedback tone="warning">{indexHealth.hint}</Feedback>}
        </Card>
      )}
    </div>
  )
}

/* Which badge colour each kind of account change gets. */
const ACTION_TONES = {
  registered: 'neutral',
  created: 'success',
  updated: 'neutral',
  role_changed: 'brand',
  enabled: 'success',
  disabled: 'warning',
  deleted: 'danger',
  locked: 'danger',
  unlocked: 'success',
}

const ACTION_FILTERS = [
  { value: '', label: 'All changes' },
  { value: 'created', label: 'Added' },
  { value: 'role_changed', label: 'Role changes' },
  { value: 'disabled', label: 'Disabled' },
  { value: 'deleted', label: 'Deleted' },
  { value: 'locked', label: 'Locked' },
]

/*
 * Account activity: who added, changed, disabled, deleted, locked or unlocked
 * which account, and when. Added after the ISO evaluation asked that the
 * security log cover account changes, not only sign-ins.
 */
function AccountActivity() {
  const [action, setAction] = useState('')
  const fetcher = useCallback(
    ({ page, pageSize }) => admin.auditLogs({ page, pageSize, action }),
    [action],
  )
  const resource = usePaginatedResource(fetcher, { pageSize: 15, deps: [action] })

  return (
    <Card>
      <SectionHeading
        title="Account activity"
        description="Accounts added, updated, deleted, locked and unlocked, and by whom."
        actions={
          <div className="security__filters" role="group" aria-label="Filter account changes">
            {ACTION_FILTERS.map((entry) => (
              <button
                key={entry.value}
                className={action === entry.value ? 'is-active' : ''}
                aria-pressed={action === entry.value}
                onClick={() => setAction(entry.value)}
              >
                {entry.label}
              </button>
            ))}
          </div>
        }
      />

      <Feedback tone="error">{resource.error}</Feedback>

      {resource.loading ? (
        <LoadingState label="Loading account activity…" />
      ) : resource.items.length === 0 ? (
        <EmptyState
          icon="users"
          title="No account changes yet"
          description="Changes appear here as soon as an account is added, edited or removed."
        />
      ) : (
        <div className="scroll-x">
          <table className="log-table">
            <caption className="sr-only">Account changes</caption>
            <thead>
              <tr>
                <th scope="col">Change</th>
                <th scope="col">Account</th>
                <th scope="col">Details</th>
                <th scope="col">By</th>
                <th scope="col">When</th>
              </tr>
            </thead>
            <tbody>
              {resource.items.map((entry) => (
                <tr key={entry.id}>
                  <td>
                    <Badge tone={ACTION_TONES[entry.action] ?? 'neutral'}>
                      {entry.action_label}
                    </Badge>
                  </td>
                  <th scope="row">{entry.target_email}</th>
                  <td className="muted">{entry.detail || '—'}</td>
                  <td>{entry.actor_email || 'System'}</td>
                  <td className="muted">{formatDateTime(entry.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <Pagination
        page={resource.page}
        numPages={resource.numPages}
        count={resource.count}
        onChange={resource.setPage}
        label="changes"
      />
    </Card>
  )
}

function MetricCard({ icon, label, value, note, tone = 'default' }) {
  return (
    <Card className={`metric metric--${tone}`}>
      <span className="metric__icon">
        <Icon name={icon} size={17} />
      </span>
      <p className="eyebrow">{label}</p>
      <strong className="tabular">{value ?? '—'}</strong>
      <span className="muted">{note}</span>
    </Card>
  )
}

function HealthRow({ label, value, total }) {
  const percent = total ? Math.round((value / total) * 100) : null
  return (
    <div className="health-row">
      <span>{label}</span>
      <div className="health-row__bar">
        <div
          className="health-row__fill"
          style={{ width: `${percent ?? 100}%` }}
          data-complete={percent === 100 ? 'true' : 'false'}
        />
      </div>
      <strong className="tabular">
        {value}
        {total ? ` / ${total}` : ''}
      </strong>
    </div>
  )
}

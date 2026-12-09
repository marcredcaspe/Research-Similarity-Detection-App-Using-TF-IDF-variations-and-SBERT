/*
 * Recycle bin: studies removed from the archive. Faculty and administrators.
 *
 * Removing a study moves it here instead of deleting it, so a mistaken removal
 * can be undone. Items are deleted for good after the retention period, or at
 * once with "Delete permanently".
 */

import { useCallback, useState } from 'react'
import { Link } from 'react-router-dom'

import { describeError } from '../api/client'
import { archive } from '../api/endpoints'
import { PageHeader } from '../components/AppShell'
import { usePaginatedResource } from '../hooks/usePaginatedResource'
import {
  Button,
  Card,
  EmptyState,
  Feedback,
  Icon,
  Pagination,
  Skeleton,
  Toast,
  formatDate,
  truncate,
  useConfirm,
} from '../components/ui'

export function RecycleBinPage() {
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const [busyId, setBusyId] = useState(null)
  const { confirm, dialog } = useConfirm()

  const fetcher = useCallback(
    ({ page, pageSize }) => archive.bin({ page, pageSize }),
    [],
  )
  const resource = usePaginatedResource(fetcher, { pageSize: 12 })
  // Matches RECYCLE_BIN_DAYS on the server.
  const retention = 30

  async function restore(item) {
    setBusyId(item.id)
    setError('')
    try {
      await archive.restore(item.id)
      setNotice(`"${truncate(item.title, 60)}" was restored to the archive.`)
      resource.reload()
    } catch (caught) {
      setError(describeError(caught, 'The study could not be restored.'))
    } finally {
      setBusyId(null)
    }
  }

  async function purge(item) {
    const confirmed = await confirm({
      title: 'Delete this study permanently?',
      detail: item.title,
      message: 'It will be removed from the recycle bin and cannot be restored.',
      confirmLabel: 'Delete permanently',
    })
    if (!confirmed) return
    setBusyId(item.id)
    setError('')
    try {
      await archive.purge(item.id)
      setNotice('The study was deleted permanently.')
      resource.reload()
    } catch (caught) {
      setError(describeError(caught, 'The study could not be deleted.'))
    } finally {
      setBusyId(null)
    }
  }

  return (
    <div className="page bin">
      {dialog}
      <PageHeader
        title="Recycle bin"
        description={`Removed studies stay here for ${retention} days, then are deleted permanently.`}
        actions={
          <Link to="/archive" className="btn btn--ghost btn--md">
            <span>Back to the archive</span>
          </Link>
        }
      />

      <Toast onDismiss={() => setNotice('')}>{notice}</Toast>
      <Feedback tone="error" onDismiss={() => setError('')}>
        {error || resource.error}
      </Feedback>

      {resource.loading ? (
        <div className="archive__list">
          {Array.from({ length: 3 }, (_, index) => (
            <Card key={index}>
              <Skeleton lines={3} />
            </Card>
          ))}
        </div>
      ) : resource.items.length === 0 ? (
        <EmptyState
          icon="trash"
          title="The recycle bin is empty"
          description="Studies you remove from the archive appear here and can be restored."
        />
      ) : (
        <div className="archive__list">
          {resource.items.map((item) => (
            <Card key={item.id} className="archive__item" as="article">
              <div className="archive__item-head">
                <h3>{item.title}</h3>
              </div>
              <p className="muted">{truncate(item.abstract, 240)}</p>
              <footer className="archive__item-foot">
                <span className="muted">
                  Removed by {item.deleted_by_email} · {formatDate(item.deleted_at)} ·
                  deleted permanently on {formatDate(item.expires_at)}
                </span>
                <div className="archive__item-actions">
                  <Button
                    variant="secondary"
                    size="sm"
                    icon="refresh"
                    loading={busyId === item.id}
                    onClick={() => restore(item)}
                  >
                    Restore
                  </Button>
                  <button
                    className="archive__remove"
                    disabled={busyId === item.id}
                    onClick={() => purge(item)}
                  >
                    <Icon name="trash" size={14} />
                    Delete permanently
                  </button>
                </div>
              </footer>
            </Card>
          ))}
        </div>
      )}

      <Pagination
        page={resource.page}
        numPages={resource.numPages}
        count={resource.count}
        onChange={resource.setPage}
        label="removed studies"
      />
    </div>
  )
}

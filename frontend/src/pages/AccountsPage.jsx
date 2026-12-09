/*
 * Account management. Administrators only.
 *
 * Note the safeguards the server enforces and this UI mirrors: an administrator
 * cannot change their own role, deactivate themselves, delete themselves, or
 * remove the last active administrator. Those checks previously returned 500
 * rather than 403 because they raised a non-existent exception class, so the
 * protections did not actually work.
 */

import { useCallback, useState } from 'react'

import { describeError } from '../api/client'
import { admin } from '../api/endpoints'
import { initialsOf, useAuth } from '../context/AuthContext'
import { usePaginatedResource } from '../hooks/usePaginatedResource'
import { PageHeader } from '../components/AppShell'
import {
  Badge,
  Button,
  Card,
  Feedback,
  Field,
  Icon,
  LoadingState,
  Pagination,
  SectionHeading,
  Select,
  TextInput,
  Toast,
  PASSWORD_HINT,
  formatDateTime,
  useAsyncForm,
  useConfirm,
} from '../components/ui'

const ROLES = [
  { value: 'student', label: 'Student' },
  { value: 'faculty', label: 'Faculty' },
  { value: 'admin', label: 'Administrator' },
]

export function AccountsPage() {
  const { user: currentUser } = useAuth()
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const [busyId, setBusyId] = useState(null)
  const { confirm, dialog } = useConfirm()

  const fetcher = useCallback(
    ({ page, pageSize }) => admin.users({ page, pageSize }),
    [],
  )
  const resource = usePaginatedResource(fetcher, { pageSize: 25 })

  const createForm = useAsyncForm()
  const submitCreate = createForm.handle(
    (values) =>
      admin.createUser({
        email: values.email,
        username: values.username,
        password: values.password,
        role: values.role,
      }),
    {
      successMessage: (created) =>
        `${created.username} was created as ${created.role}.`,
    },
  )

  const handleCreate = async (event) => {
    const created = await submitCreate(event)
    if (created) resource.reload()
  }

  async function mutate(account, changes, describe) {
    setBusyId(account.id)
    setNotice('')
    setError('')
    try {
      const saved = await admin.updateUser(account.id, changes)
      setNotice(describe(saved))
      resource.reload()
    } catch (caught) {
      // A 403 here is the server refusing on a safeguard; its message explains
      // which one, so it is shown verbatim.
      setError(describeError(caught, 'The account could not be updated.'))
    } finally {
      setBusyId(null)
    }
  }

  async function unlock(account) {
    setBusyId(account.id)
    setNotice('')
    setError('')
    try {
      await admin.unlockUser(account.id)
      setNotice(`${account.email} was unlocked and can sign in again.`)
      resource.reload()
    } catch (caught) {
      setError(describeError(caught, 'The account could not be unlocked.'))
    } finally {
      setBusyId(null)
    }
  }

  async function remove(account) {
    const confirmed = await confirm({
      title: 'Delete this account?',
      detail: account.email,
      message: 'The person will no longer be able to sign in. This cannot be undone.',
      confirmLabel: 'Delete',
    })
    if (!confirmed) return

    setBusyId(account.id)
    setNotice('')
    setError('')
    try {
      await admin.deleteUser(account.id)
      setNotice(`${account.email} was deleted.`)
      resource.reload()
    } catch (caught) {
      setError(describeError(caught, 'The account could not be deleted.'))
    } finally {
      setBusyId(null)
    }
  }

  return (
    <div className="accounts">
      {dialog}
      {/* An h1 for the panels' h2s to sit under; the page started its
        * heading hierarchy at level two. */}
      <PageHeader
        title="Accounts"
      />

      <Card className="accounts__create">
        <SectionHeading
          title="Create a user"
          description="Students can also register themselves."
        />

        <form ref={createForm.formRef} onSubmit={handleCreate} className="accounts__form" noValidate>
          <Field label="Full name" htmlFor="new-user-name" required error={createForm.errors.username}>
            <TextInput
              id="new-user-name"
              name="username"
              placeholder="Juan Dela Cruz"
              required
              error={createForm.errors.username}
            />
          </Field>

          <Field label="Email address" htmlFor="new-user-email" required error={createForm.errors.email}>
            <TextInput
              id="new-user-email"
              name="email"
              type="email"
              placeholder="name@ccis.edu"
              required
              error={createForm.errors.email}
            />
          </Field>

          <Field
            label="Temporary password"
            htmlFor="new-user-password"
            required
            error={createForm.errors.password}
            hint={PASSWORD_HINT}
          >
            <TextInput
              id="new-user-password"
              name="password"
              type="password"
              autoComplete="new-password"
              minLength={8}
              required
              error={createForm.errors.password}
            />
          </Field>

          <Field label="Role" htmlFor="new-user-role" required error={createForm.errors.role}>
            <Select id="new-user-role" name="role" defaultValue="faculty">
              {ROLES.map((role) => (
                <option key={role.value} value={role.value}>
                  {role.label}
                </option>
              ))}
            </Select>
          </Field>

          <div className="accounts__form-submit">
            <Button type="submit" loading={createForm.submitting} icon="add">
              Create account
            </Button>
          </div>
        </form>

        <Feedback tone="error">{createForm.error}</Feedback>
        <Feedback tone="success" onDismiss={createForm.reset}>
          {createForm.success}
        </Feedback>
      </Card>

      <Card className="accounts__directory">
        <SectionHeading
          eyebrow="Directory"
          title={`${resource.count} account${resource.count === 1 ? '' : 's'}`}
          description="Changes apply immediately."
        />

        <Toast onDismiss={() => setNotice('')}>{notice}</Toast>
        <Feedback tone="error" onDismiss={() => setError('')}>
          {error || resource.error}
        </Feedback>

        {resource.loading ? (
          <LoadingState label="Loading accounts…" />
        ) : (
          /* A real table, not a grid of divs: screen readers announce the row
           * and column relationships, which a div layout cannot convey. */
          <div className="scroll-x">
            <table className="user-table">
              <caption className="sr-only">
                User accounts with role, status and management controls
              </caption>
              <thead>
                <tr>
                  <th scope="col">Account</th>
                  <th scope="col">Role</th>
                  <th scope="col">Status</th>
                  <th scope="col">Last signed in</th>
                  <th scope="col">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {resource.items.map((account) => {
                  const isSelf = account.id === currentUser?.id
                  const busy = busyId === account.id
                  return (
                    <tr key={account.id} className={busy ? 'is-busy' : ''}>
                      <th scope="row">
                        <span className="user-table__identity">
                          <span className="avatar avatar--sm" aria-hidden="true">
                            {initialsOf(account.username, account.email)}
                          </span>
                          <span>
                            <strong>
                              {account.username}
                              {isSelf && <Badge tone="brand">You</Badge>}
                            </strong>
                            <small className="muted">{account.email}</small>
                          </span>
                        </span>
                      </th>

                      <td>
                        <Select
                          value={account.role}
                          /* Disabled on your own row: the server refuses this
                           * change, so offering it would only produce an error. */
                          disabled={busy || isSelf}
                          aria-label={`Role for ${account.email}`}
                          onChange={(event) =>
                            mutate(
                              account,
                              { role: event.target.value },
                              (saved) =>
                                `${saved.username} is now ${saved.role_label ?? saved.role}.`,
                            )
                          }
                        >
                          {ROLES.map((role) => (
                            <option key={role.value} value={role.value}>
                              {role.label}
                            </option>
                          ))}
                        </Select>
                      </td>

                      <td>
                        <button
                          className={`status-toggle ${account.is_active ? 'is-active' : ''}`}
                          disabled={busy || isSelf}
                          onClick={() =>
                            mutate(
                              account,
                              { is_active: !account.is_active },
                              (saved) =>
                                `${saved.username} is now ${saved.is_active ? 'active' : 'disabled'}.`,
                            )
                          }
                        >
                          <span className="status-toggle__dot" aria-hidden="true" />
                          {account.is_active ? 'Active' : 'Disabled'}
                        </button>
                        {/* Locked by repeated failed sign-ins; lifts on its own,
                          * or at once here. */}
                        {account.is_locked && (
                          <span className="user-table__lock">
                            <Badge tone="danger">
                              Locked until {formatDateTime(account.locked_until)}
                            </Badge>
                            <button
                              className="user-table__unlock"
                              disabled={busy}
                              onClick={() => unlock(account)}
                            >
                              <Icon name="unlock" size={13} />
                              Unlock
                            </button>
                          </span>
                        )}
                      </td>

                      <td className="muted user-table__date">
                        {formatDateTime(account.last_login)}
                      </td>

                      <td>
                        <button
                          className="user-table__delete"
                          disabled={busy || isSelf}
                          onClick={() => remove(account)}
                        >
                          <Icon name="trash" size={14} />
                          <span className="sr-only">Delete {account.email}</span>
                        </button>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}

        <Pagination
          page={resource.page}
          numPages={resource.numPages}
          count={resource.count}
          onChange={resource.setPage}
          label="accounts"
        />

        <p className="accounts__note muted">
          You cannot change or remove your own account, and at least one active
          administrator must remain.
        </p>
      </Card>
    </div>
  )
}

/*
 * Shared UI primitives.
 *
 * Two things here exist specifically to fix audit findings:
 *
 * - `useAsyncForm` captures the form element *before* awaiting. The previous code
 *   called `event.currentTarget.reset()` after an `await`, by which point React
 *   has nulled `currentTarget` -- so a successful save threw a TypeError that the
 *   catch block reported to the user as a failure (finding E1).
 *
 * - `Feedback` distinguishes success from error. The old app funnelled both
 *   through one `notice` string, so failures were rendered in success styling.
 */

import { useCallback, useEffect, useId, useRef, useState } from 'react'

import { describeError, fieldErrors } from '../api/client'

/* ── Icons ───────────────────────────────────────────────────────────────
 *
 * Inline SVG rather than the previous bare glyphs (⌁ ▤ ＋ ☻ ◈), which rendered
 * inconsistently across platforms and were read aloud by screen readers as
 * meaningless characters. Every icon is aria-hidden; its control supplies the
 * accessible name.
 */

const iconPaths = {
  analyse: 'M3 17l6-6 4 4 7-7M14 8h7v7',
  archive: 'M3 7h18M5 7v12a2 2 0 002 2h10a2 2 0 002-2V7M9 11h6',
  add: 'M12 5v14M5 12h14',
  users: 'M16 19v-2a4 4 0 00-4-4H6a4 4 0 00-4 4v2M9 9a3 3 0 100-6 3 3 0 000 6M22 19v-2a4 4 0 00-3-3.87M16 3.13A4 4 0 0119 7a4 4 0 01-3 3.87',
  shield: 'M12 2l8 4v6c0 5-3.4 8.9-8 10-4.6-1.1-8-5-8-10V6l8-4z',
  history: 'M12 8v4l3 2M3.05 11a9 9 0 111.6 6M3 21v-5h5',
  logout: 'M9 21H5a2 2 0 01-2-2V5a2 2 0 012-2h4M16 17l5-5-5-5M21 12H9',
  chevron: 'M6 9l6 6 6-6',
  close: 'M18 6L6 18M6 6l12 12',
  menu: 'M4 7h16M4 12h16M4 17h16',
  trend: 'M3 17l6-6 4 4 8-8M21 7v6h-6',
  layers: 'M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5',
  search: 'M11 19a8 8 0 100-16 8 8 0 000 16zM21 21l-4.3-4.3',
  check: 'M20 6L9 17l-5-5',
  alert: 'M12 9v4m0 4h.01M10.3 3.9L1.8 18a2 2 0 001.7 3h17a2 2 0 001.7-3L14.7 3.9a2 2 0 00-3.4 0z',
  info: 'M12 16v-4m0-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z',
  spark: 'M12 3l2.1 6.3L20.5 12l-6.4 2.7L12 21l-2.1-6.3L3.5 12l6.4-2.7L12 3z',
  trash: 'M3 6h18M8 6V4a1 1 0 011-1h6a1 1 0 011 1v2M19 6l-1 14a2 2 0 01-2 2H8a2 2 0 01-2-2L5 6',
  gauge: 'M12 14a2 2 0 100-4 2 2 0 000 4zM13.4 10.6L19 5M3 18a9 9 0 1118 0',
  doc: 'M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8l-6-6zM14 2v6h6M9 15h6',
  edit: 'M12 20h9M16.5 3.5a2.1 2.1 0 013 3L7 19l-4 1 1-4 12.5-12.5z',
  refresh: 'M3 12a9 9 0 0115.5-6.2L21 8M21 3v5h-5M21 12a9 9 0 01-15.5 6.2L3 16M3 21v-5h5',
  help: 'M12 21a9 9 0 100-18 9 9 0 000 18zM9.1 9a3 3 0 015.8 1c0 2-3 3-3 3M12 17h.01',
  unlock: 'M5 11h14v10H5zM8 11V7a4 4 0 017.7-1.5',
  arrowLeft: 'M19 12H5M12 19l-7-7 7-7',
  arrowRight: 'M5 12h14M12 5l7 7-7 7',
}

export function Icon({ name, size = 18, className = '' }) {
  const path = iconPaths[name]
  if (!path) return null
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      <path d={path} />
    </svg>
  )
}

/* ── Buttons ─────────────────────────────────────────────────────────── */

export function Button({
  variant = 'primary',
  size = 'md',
  loading = false,
  icon,
  children,
  className = '',
  ...props
}) {
  return (
    <button
      className={`btn btn--${variant} btn--${size} ${className}`}
      // A loading button must stay disabled: the old forms could be submitted
      // repeatedly while a request was in flight.
      disabled={loading || props.disabled}
      {...props}
    >
      {loading ? <Spinner size={size === 'sm' ? 13 : 15} /> : icon && <Icon name={icon} size={size === 'sm' ? 14 : 16} />}
      <span>{children}</span>
    </button>
  )
}

/* ── Confirmation dialog ─────────────────────────────────────────────── */

/*
 * A themed replacement for window.confirm. Usage:
 *
 *   const { confirm, dialog } = useConfirm()
 *   if (!(await confirm({ title, message, confirmLabel }))) return
 *   ...
 *   return <>{dialog} ...page... </>
 *
 * Cancel has focus when it opens, so Enter on a destructive dialog does not
 * delete anything by accident; Esc and a click outside also cancel.
 */
export function useConfirm() {
  const [request, setRequest] = useState(null)

  const confirm = useCallback(
    (options) => new Promise((resolve) => setRequest({ ...options, resolve })),
    [],
  )

  const close = useCallback(
    (answer) => {
      request?.resolve(answer)
      setRequest(null)
    },
    [request],
  )

  const dialog = request ? <ConfirmDialog {...request} onClose={close} /> : null
  return { confirm, dialog }
}

function ConfirmDialog({
  title,
  message,
  detail,
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  tone = 'danger',
  onClose,
}) {
  const titleId = useId()
  const textId = useId()
  const cancelRef = useRef(null)

  useEffect(() => {
    cancelRef.current?.focus()
    const onKey = (event) => {
      if (event.key === 'Escape') onClose(false)
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div
      className="confirm-overlay"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose(false)
      }}
    >
      <div
        className={`confirm confirm--${tone}`}
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={textId}
      >
        <div className="confirm__icon" aria-hidden="true">
          <Icon name={tone === 'danger' ? 'trash' : 'alert'} size={20} />
        </div>
        <div className="confirm__body">
          <h2 id={titleId} className="confirm__title">{title}</h2>
          <div id={textId} className="confirm__text">
            {detail && <p className="confirm__detail">{detail}</p>}
            {message && <p className="muted">{message}</p>}
          </div>
          <div className="confirm__actions">
            <Button ref={cancelRef} variant="ghost" onClick={() => onClose(false)}>
              {cancelLabel}
            </Button>
            <Button
              variant={tone === 'danger' ? 'danger' : 'primary'}
              icon={tone === 'danger' ? 'trash' : undefined}
              onClick={() => onClose(true)}
            >
              {confirmLabel}
            </Button>
          </div>
        </div>
      </div>
    </div>
  )
}

export function Spinner({ size = 16 }) {
  return (
    <svg
      className="spinner"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      <circle
        cx="12"
        cy="12"
        r="9"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeDasharray="44"
        strokeDashoffset="14"
        opacity="0.9"
      />
    </svg>
  )
}

/* ── Feedback ────────────────────────────────────────────────────────── */

const feedbackIcons = {
  success: 'check',
  error: 'alert',
  warning: 'alert',
  info: 'info',
}

export function Feedback({ tone = 'info', children, onDismiss, className = '' }) {
  if (!children) return null
  return (
    <div
      className={`feedback feedback--${tone} ${className}`}
      /* Errors interrupt; confirmations wait for a pause in speech. */
      role={tone === 'error' ? 'alert' : 'status'}
      aria-live={tone === 'error' ? 'assertive' : 'polite'}
    >
      <Icon name={feedbackIcons[tone]} size={16} />
      <p>{children}</p>
      {onDismiss && (
        <button className="feedback__close" onClick={onDismiss}>
          <Icon name="close" size={14} />
          <span className="sr-only">Dismiss message</span>
        </button>
      )}
    </div>
  )
}

/*
 * A success message that appears on screen where the user is, rather than at
 * the top of a long list, and closes itself after a few seconds.
 */
export function Toast({ children, onDismiss, duration = 5000 }) {
  const dismiss = useRef(onDismiss)
  dismiss.current = onDismiss

  useEffect(() => {
    if (!children) return undefined
    const timer = setTimeout(() => dismiss.current?.(), duration)
    return () => clearTimeout(timer)
  }, [children, duration])

  if (!children) return null
  return (
    <div className="toast">
      <Feedback tone="success" onDismiss={onDismiss}>
        {children}
      </Feedback>
    </div>
  )
}

/** Shown under every password field that creates an account. */
export const PASSWORD_HINT =
  'At least 8 characters, not only numbers, not a common password, and not too similar to the name or email.'

/* ── Form fields ─────────────────────────────────────────────────────── */

/* `required` is accepted for callers' readability but draws nothing: the input's
 * own `required` attribute tells assistive technology, and the validation message
 * appears if the field is left empty. */
export function Field({
  label,
  hint,
  error,
  children,
  htmlFor,
  counter,
}) {
  return (
    <div className={`field ${error ? 'field--error' : ''}`}>
      <div className="field__head">
        <label htmlFor={htmlFor}>{label}</label>
        {counter && <span className="field__counter tabular">{counter}</span>}
      </div>
      {children}
      {/* aria-live so a validation message is announced when it appears. */}
      {(error || hint) && (
        <p className={`field__note ${error ? 'field__note--error' : ''}`} aria-live="polite">
          {error || hint}
        </p>
      )}
    </div>
  )
}

export function TextInput({ id, error, ...props }) {
  const generated = useId()
  return (
    <input
      id={id || generated}
      className="input"
      aria-invalid={error ? 'true' : undefined}
      {...props}
    />
  )
}

export function TextArea({ id, error, rows = 4, ...props }) {
  const generated = useId()
  return (
    <textarea
      id={id || generated}
      className="input input--area"
      rows={rows}
      aria-invalid={error ? 'true' : undefined}
      {...props}
    />
  )
}

export function Select({ id, children, ...props }) {
  const generated = useId()
  return (
    <div className="select">
      <select id={id || generated} className="input" {...props}>
        {children}
      </select>
      <Icon name="chevron" size={14} className="select__chevron" />
    </div>
  )
}

/* ── Async form handling ─────────────────────────────────────────────── */

/**
 * Wire up a form that submits asynchronously.
 *
 * Returns `{ formRef, submitting, error, errors, success, handle, reset }`.
 *
 * The crash this fixes: React nulls `event.currentTarget` as soon as the handler
 * yields, so this pattern throws after every successful save --
 *
 *     const created = await request(...)
 *     event.currentTarget.reset()   // TypeError: currentTarget is null
 *
 * and because it threw inside the try block, the catch reported failure for an
 * operation that had already succeeded. Holding the form in a ref sidesteps the
 * event object's lifetime entirely.
 */
export function useAsyncForm() {
  const formRef = useRef(null)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const [errors, setErrors] = useState({})
  const [success, setSuccess] = useState('')

  const handle = useCallback(
    (action, { successMessage, resetOnSuccess = true } = {}) =>
      async (event) => {
        event.preventDefault()
        setSubmitting(true)
        setError('')
        setErrors({})
        setSuccess('')

        // Read the values now, while the event is still live.
        const values = Object.fromEntries(new FormData(event.currentTarget))

        try {
          const result = await action(values)
          if (resetOnSuccess) formRef.current?.reset()
          if (successMessage) {
            setSuccess(
              typeof successMessage === 'function'
                ? successMessage(result)
                : successMessage,
            )
          }
          return result
        } catch (caught) {
          setError(describeError(caught))
          setErrors(fieldErrors(caught))
          return undefined
        } finally {
          setSubmitting(false)
        }
      },
    [],
  )

  const reset = useCallback(() => {
    setError('')
    setErrors({})
    setSuccess('')
  }, [])

  return { formRef, submitting, error, errors, success, handle, reset }
}

/* ── Layout and state primitives ─────────────────────────────────────── */

export function Card({ children, className = '', as: Tag = 'section', ...props }) {
  return (
    <Tag className={`card ${className}`} {...props}>
      {children}
    </Tag>
  )
}

export function SectionHeading({ eyebrow, title, description, actions }) {
  return (
    <div className="section-heading">
      <div>
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <h2>{title}</h2>
        {description && <p className="muted">{description}</p>}
      </div>
      {actions && <div className="section-heading__actions">{actions}</div>}
    </div>
  )
}

export function Badge({ tone = 'neutral', children, className = '' }) {
  return <span className={`badge badge--${tone} ${className}`}>{children}</span>
}

/** Placeholder blocks shown while data loads, sized like the real content. */
export function Skeleton({ lines = 3, className = '' }) {
  return (
    <div className={`skeleton ${className}`} aria-hidden="true">
      {Array.from({ length: lines }, (_, index) => (
        <div key={index} className="skeleton__line" />
      ))}
    </div>
  )
}

export function LoadingState({ label = 'Loading…' }) {
  return (
    <div className="loading-state" role="status">
      <Spinner size={20} />
      <p>{label}</p>
    </div>
  )
}

export function EmptyState({ icon = 'doc', title, description, action }) {
  return (
    <div className="empty-state">
      <div className="empty-state__icon">
        <Icon name={icon} size={22} />
      </div>
      <h3>{title}</h3>
      {description && <p className="muted">{description}</p>}
      {action}
    </div>
  )
}

/* ── Pagination ──────────────────────────────────────────────────────────
 *
 * The archive is ~115 records against a page size of 20. The previous frontend
 * rendered page one only and displayed its length as the total, so the
 * "indexed research records" figure on screen was simply wrong (audit D2).
 */
export function Pagination({ page, numPages, count, onChange, label = 'items' }) {
  /* Callers pass the plural ('records', 'comparisons'); a count of one gets the
   * singular back, so the summary does not read "1 comparisons". Dropping the
   * final 's' covers every label in use; an irregular plural would need the
   * singular passed in alongside. */
  const noun = count === 1 ? label.replace(/s$/, '') : label

  if (!numPages || numPages <= 1) {
    return count ? (
      <p className="pagination__summary tabular">
        {count} {noun}
      </p>
    ) : null
  }

  return (
    <nav className="pagination" aria-label="Pagination">
      <p className="pagination__summary tabular">
        Page {page} of {numPages} · {count} {noun}
      </p>
      <div className="pagination__controls">
        <Button
          variant="ghost"
          size="sm"
          onClick={() => onChange(page - 1)}
          disabled={page <= 1}
        >
          Previous
        </Button>
        <Button
          variant="ghost"
          size="sm"
          onClick={() => onChange(page + 1)}
          disabled={page >= numPages}
        >
          Next
        </Button>
      </div>
    </nav>
  )
}

/* ── Formatting ──────────────────────────────────────────────────────── */

export function formatDateTime(value) {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return '—'
  return date.toLocaleString(undefined, {
    dateStyle: 'medium',
    timeStyle: 'short',
  })
}

export function formatDate(value) {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return '—'
  return date.toLocaleDateString(undefined, { dateStyle: 'medium' })
}

export function truncate(text, limit = 220) {
  if (!text) return ''
  return text.length > limit ? `${text.slice(0, limit).trimEnd()}…` : text
}

/*
 * Bulk import: paste or drop a list of studies, check the preview, save.
 *
 * The preview is the point of the screen. An import that reports what it did
 * only after writing is hard to trust with sixty records, so every row is
 * parsed, validated and shown — with its problems named — before anything is
 * sent. Rows that cannot be saved are visible in advance rather than appearing
 * as errors afterwards.
 */

import { useMemo, useRef, useState } from 'react'

import { archive } from '../api/endpoints'
import { MIN_ABSTRACT, MIN_TITLE, parseRecords } from '../lib/parseRecords'
import { Badge, Button, Feedback, Icon, TextArea, truncate } from './ui'

const MAX_ROWS = 100
const MAX_FILE_BYTES = 5 * 1024 * 1024

/*
 * Turn a chosen file's bytes into text, or null when it is not a text file.
 *
 * Handles the encodings Windows editors save in: UTF-8 (with or without a
 * BOM), UTF-16 ("Unicode" in Notepad) and the older ANSI code page, so names
 * such as "Cabañete" survive instead of turning into "Caba�ete". Word, PDF and
 * other binary files are refused rather than shown as unreadable characters.
 */
function decodeTextFile(bytes) {
  const starts = (...sig) => sig.every((b, i) => bytes[i] === b)
  if (starts(0xff, 0xfe)) return new TextDecoder('utf-16le').decode(bytes)
  if (starts(0xfe, 0xff)) return new TextDecoder('utf-16be').decode(bytes)

  // Word (.docx, a ZIP), PDF and old Word (.doc) files, by their signatures.
  if (starts(0x50, 0x4b) || starts(0x25, 0x50, 0x44, 0x46) || starts(0xd0, 0xcf, 0x11, 0xe0)) {
    return null
  }
  // A NUL byte never appears in a real text file outside UTF-16.
  if (bytes.subarray(0, 8192).includes(0)) return null

  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    // Not valid UTF-8: an older Windows (ANSI) file.
    return new TextDecoder('windows-1252').decode(bytes)
  }
}

const SAMPLE = `A Machine Learning Approach to Crop Yield Forecasting
2024
This study develops a predictive model that estimates rice yield from rainfall, soil moisture and historical harvest records collected across three municipalities.

Inventory Management System for a University Supply Office Using Barcode Scanning
This study developed a web-based inventory system that records incoming and outgoing items through barcode scanning and sends low-stock alerts to staff.`

export function BulkAdd({ onImported }) {
  const [text, setText] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState('')
  const fileRef = useRef(null)

  const { rows } = useMemo(() => parseRecords(text), [text])
  const valid = rows.filter((row) => !row.problems.length)
  const rejected = rows.length - valid.length
  const overCapacity = valid.length > MAX_ROWS

  const readFile = async (file) => {
    if (!file) return
    setSummary(null)
    setError('')
    if (file.size > MAX_FILE_BYTES) {
      setError('This file is too large. Use a plain text file under 5 MB.')
      return
    }
    const content = decodeTextFile(new Uint8Array(await file.arrayBuffer()))
    if (content === null) {
      setError(
        `"${file.name}" is not a plain text file. Save it as .txt first ` +
          '(in Word: File > Save As > Plain Text), or paste the text instead.',
      )
      return
    }
    setText(content)
  }

  const submit = async () => {
    setSubmitting(true)
    setError('')
    setSummary(null)
    try {
      const payload = valid.map(({ title, abstract, publication_year }) => ({
        title,
        abstract,
        publication_year,
      }))
      const result = await archive.bulkCreate(payload)
      setSummary(result)
      if (result.created) {
        setText('')
        onImported?.(result)
      }
    } catch (err) {
      setError(
        err?.response?.data?.detail ??
          'The import could not be completed. Nothing was saved.',
      )
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="bulk">
      <ol className="bulk__formats">
        <li>Put the <strong>title</strong> of each study on its own line.</li>
        <li>
          Optionally, put the <strong>year</strong> (four digits, e.g. 2026) on
          the next line by itself.
        </li>
        <li>
          Paste the <strong>abstract</strong> underneath; it may run over several
          lines.
        </li>
        <li>Leave <strong>one blank line</strong> between studies.</li>
      </ol>

      <div className="bulk__input">
        <TextArea
          id="bulk-text"
          rows={10}
          value={text}
          spellCheck={false}
          placeholder={SAMPLE}
          onChange={(event) => {
            setText(event.target.value)
            setSummary(null)
          }}
          aria-label="Studies to import"
        />
        <div className="bulk__tools">
          <input
            ref={fileRef}
            type="file"
            accept=".txt,text/plain"
            className="sr-only"
            onChange={(event) => {
              readFile(event.target.files?.[0])
              // Cleared so choosing the same file again still loads it.
              event.target.value = ''
            }}
          />
          <Button
            variant="ghost"
            icon="doc"
            onClick={() => fileRef.current?.click()}
          >
            Open a file
          </Button>
          <span className="bulk__beta">
            <Badge tone="warning">Beta</Badge>
            <span className="muted">
              Only .txt files using the format instructed above are accepted in
              file uploads.
            </span>
          </span>
          {text && (
            <Button variant="ghost" onClick={() => { setText(''); setSummary(null) }}>
              Clear
            </Button>
          )}
        </div>
      </div>

      {rows.length > 0 && (
        <>
          <div className="bulk__summary">
            <span>
              <strong>{rows.length}</strong>{' '}
              {rows.length === 1 ? 'study' : 'studies'} found.
            </span>
            {rejected > 0 && (
              <span className="bulk__summary-warn">
                {rejected} cannot be saved yet
              </span>
            )}
          </div>

          <div className="scroll-x">
            <table className="bulk__table">
              <caption className="sr-only">
                Studies read from the pasted text, with any problems found
              </caption>
              <thead>
                <tr>
                  <th scope="col">#</th>
                  <th scope="col">Title</th>
                  <th scope="col">Abstract</th>
                  <th scope="col">Year</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr
                    key={row.row}
                    className={row.problems.length ? 'bulk__row--blocked' : ''}
                  >
                    <td>{row.row}</td>
                    <td>{truncate(row.title, 70) || <em>missing</em>}</td>
                    <td className="bulk__count">
                      {row.abstract.length} chars
                    </td>
                    <td>{row.publication_year ?? '—'}</td>
                    <td>
                      {row.problems.length ? (
                        <span className="bulk__problem">
                          {row.problems.join(' ')}
                        </span>
                      ) : (
                        <span className="bulk__ready">
                          <Icon name="check" size={13} /> Ready
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {overCapacity && (
        <Feedback tone="warning">
          {valid.length} studies are ready, but at most {MAX_ROWS} can be
          imported at once. Import the first {MAX_ROWS}, then paste the rest.
        </Feedback>
      )}

      <Feedback tone="error">{error}</Feedback>

      {summary && (
        <div className="bulk__result">
          <Feedback tone={summary.created ? 'success' : 'warning'}>
            {summary.created} saved and indexed
            {summary.duplicate ? `, ${summary.duplicate} already archived` : ''}
            {summary.invalid ? `, ${summary.invalid} rejected` : ''}
            {summary.failed ? `, ${summary.failed} failed` : ''}.
          </Feedback>
          {summary.results.some((item) => item.status !== 'created') && (
            <ul className="bulk__rejects">
              {summary.results
                .filter((item) => item.status !== 'created')
                .map((item) => (
                  <li key={item.row}>
                    <strong>Row {item.row}</strong>{' '}
                    {truncate(item.title, 60) || '(no title)'} —{' '}
                    {item.detail ??
                      Object.values(item.errors ?? {}).flat().join(' ')}
                  </li>
                ))}
            </ul>
          )}
        </div>
      )}

      <div className="bulk__actions">
        <Button
          icon="add"
          onClick={submit}
          loading={submitting}
          disabled={!valid.length || overCapacity || submitting}
        >
          {submitting
            ? `Saving ${valid.length}…`
            : `Save and index ${valid.length || 'nothing'}`}
        </Button>
        {rejected > 0 && (
          <span className="muted">
            Rows with a problem are skipped. A title needs {MIN_TITLE}{' '}
            characters and an abstract {MIN_ABSTRACT}.
          </span>
        )}
      </div>
    </div>
  )
}

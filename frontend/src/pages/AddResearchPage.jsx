/*
 * Add studies to the archive. Faculty and administrators only.
 *
 * One at a time, or many at once. The two share a page rather than sitting on
 * separate routes because they are the same task at different scales, and a
 * person who starts typing one title and realises they have forty should not
 * have to go looking for the other screen.
 */

import { Link } from 'react-router-dom'
import { useState } from 'react'

import { archive } from '../api/endpoints'
import { PageHeader } from '../components/AppShell'
import { BulkAdd } from '../components/BulkAdd'
import {
  Button,
  Card,
  Feedback,
  Field,
  TextArea,
  TextInput,
  truncate,
  useAsyncForm,
} from '../components/ui'

export function AddResearchPage() {
  const form = useAsyncForm()
  const [abstractLength, setAbstractLength] = useState(0)
  const [mode, setMode] = useState('single')

  const submit = form.handle(
    (values) =>
      archive.create({
        title: values.title,
        abstract: values.abstract,
        // Blank is sent as null, not '': the column is a nullable integer and
        // an empty string would fail validation rather than mean "unknown".
        publication_year: values.publication_year
          ? Number(values.publication_year)
          : null,
      }),
    {
      successMessage: (created) => {
        const indexing = created.indexing ?? {}
        const base =
          `"${truncate(created.title, 60)}" was saved and indexed ` +
          `(${indexing.token_count ?? 0} tokens).`
        /* A skipped embedding is not a failure -- the record is fully usable for
         * lexical scoring -- but it should be stated rather than hidden. */
        return indexing.semantic === 'skipped'
          ? `${base} Semantic indexing was skipped because SBERT is unavailable; ` +
              'the record still works for lexical scoring.'
          : base
      },
    },
  )

  /* The form resets itself on success, so the counter must follow. */
  const handleSubmit = async (event) => {
    const result = await submit(event)
    if (result) setAbstractLength(0)
  }

  const track = (event) => setAbstractLength(event.target.value.length)

  return (
    <Card className="add-research">
      <PageHeader
        title="Add to the archive"
      />

      <div className="add-research__modes" role="tablist" aria-label="How to add">
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'single'}
          className={`add-research__mode ${mode === 'single' ? 'is-active' : ''}`}
          onClick={() => setMode('single')}
        >
          One study
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'bulk'}
          className={`add-research__mode ${mode === 'bulk' ? 'is-active' : ''}`}
          onClick={() => setMode('bulk')}
        >
          Several at once
        </button>
      </div>

      {mode === 'bulk' && <BulkAdd />}

      <form
        hidden={mode !== 'single'} ref={form.formRef} onSubmit={handleSubmit} className="add-research__form" noValidate>
        <Field
          label="Research title"
          htmlFor="new-title"
          required
          error={form.errors.title}
          hint="Must not duplicate an existing study."
        >
          <TextInput
            id="new-title"
            name="title"
            placeholder="The full approved research title"
            required
            minLength={10}
            error={form.errors.title}
          />
        </Field>

        <Field
          label="Year completed"
          htmlFor="new-year"
          error={form.errors.publication_year}
          hint="Optional."
        >
          <TextInput
            id="new-year"
            name="publication_year"
            type="number"
            min={1970}
            max={new Date().getFullYear() + 1}
            placeholder={String(new Date().getFullYear())}
            error={form.errors.publication_year}
          />
        </Field>

        <Field
          label="Abstract"
          htmlFor="new-abstract"
          required
          error={form.errors.abstract}
          counter={`${abstractLength} / 50 characters`}
        >
          <TextArea
            id="new-abstract"
            name="abstract"
            rows={10}
            onChange={track}
            placeholder="Paste the research abstract…"
            required
            minLength={50}
            error={form.errors.abstract}
          />
        </Field>

        <Feedback tone="error">{form.error}</Feedback>
        <Feedback tone="success" onDismiss={form.reset}>
          {form.success}
        </Feedback>

        <div className="add-research__actions">
          <Button type="submit" loading={form.submitting} icon="add">
            {form.submitting ? 'Saving and indexing…' : 'Save and index'}
          </Button>
          <Link to="/archive" className="add-research__back">
            Back to the archive
          </Link>
        </div>
      </form>
    </Card>
  )
}

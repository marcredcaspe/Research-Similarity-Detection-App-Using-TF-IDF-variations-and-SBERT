/*
 * Edit an archived study. Faculty and administrators only.
 *
 * The form is filled with the study's current title, year and abstract. Saving
 * sends the changes to the server, which re-indexes and re-classifies the study
 * so the next comparison uses the corrected text.
 */

import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'

import { archive } from '../api/endpoints'
import { describeError } from '../api/client'
import { PageHeader } from '../components/AppShell'
import {
  Button,
  Card,
  Feedback,
  Field,
  Skeleton,
  TextArea,
  TextInput,
  truncate,
  useAsyncForm,
} from '../components/ui'

export function EditResearchPage() {
  const { id } = useParams()
  const navigate = useNavigate()
  const form = useAsyncForm()
  const [study, setStudy] = useState(null)
  const [loadError, setLoadError] = useState('')
  const [abstractLength, setAbstractLength] = useState(0)

  useEffect(() => {
    let active = true
    archive
      .get(id)
      .then((data) => {
        if (!active) return
        setStudy(data)
        setAbstractLength(data.abstract?.length ?? 0)
      })
      .catch((caught) => {
        if (active) setLoadError(describeError(caught, 'This study could not be loaded.'))
      })
    return () => {
      active = false
    }
  }, [id])

  const submit = form.handle(
    (values) =>
      archive.update(id, {
        title: values.title,
        abstract: values.abstract,
        // Blank is sent as null, not '': the column is a nullable integer.
        publication_year: values.publication_year
          ? Number(values.publication_year)
          : null,
      }),
    {
      // Keep the edited values on screen after saving.
      resetOnSuccess: false,
      successMessage: (saved) =>
        `"${truncate(saved.title, 60)}" was updated, re-indexed and re-classified.`,
    },
  )

  return (
    <Card className="add-research">
      <PageHeader
        title="Edit a study"
        description="Saving re-indexes and re-classifies the study, so the next comparison uses the new text."
      />

      {loadError && <Feedback tone="error">{loadError}</Feedback>}

      {!study && !loadError && <Skeleton lines={6} />}

      {study && (
        <form
          ref={form.formRef}
          onSubmit={submit}
          className="add-research__form"
          noValidate
        >
          <Field
            label="Research title"
            htmlFor="edit-title"
            required
            error={form.errors.title}
            hint="Must not duplicate another study."
          >
            <TextInput
              id="edit-title"
              name="title"
              defaultValue={study.title}
              required
              minLength={10}
              error={form.errors.title}
            />
          </Field>

          <Field
            label="Year completed"
            htmlFor="edit-year"
            error={form.errors.publication_year}
            hint="Optional."
          >
            <TextInput
              id="edit-year"
              name="publication_year"
              type="number"
              min={1970}
              max={new Date().getFullYear() + 1}
              defaultValue={study.publication_year ?? ''}
              error={form.errors.publication_year}
            />
          </Field>

          <Field
            label="Abstract"
            htmlFor="edit-abstract"
            required
            error={form.errors.abstract}
            counter={`${abstractLength} / 50 characters`}
          >
            <TextArea
              id="edit-abstract"
              name="abstract"
              rows={12}
              defaultValue={study.abstract}
              onChange={(event) => setAbstractLength(event.target.value.length)}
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
            <Button type="submit" loading={form.submitting} icon="check">
              {form.submitting ? 'Saving and re-indexing…' : 'Save changes'}
            </Button>
            <Button type="button" variant="ghost" onClick={() => navigate(-1)}>
              Cancel
            </Button>
            <Link to="/archive" className="add-research__back">
              Back to the archive
            </Link>
          </div>
        </form>
      )}
    </Card>
  )
}

/*
 * The similarity analysis screen: the application's main workflow.
 */

import { useEffect, useRef, useState } from 'react'

import { describeError, fieldErrors } from '../api/client'
import { similarity } from '../api/endpoints'
import {
  Badge,
  Button,
  Card,
  Feedback,
  Field,
  Icon,
  SectionHeading,
  Skeleton,
  TextArea,
  TextInput,
  truncate,
} from '../components/ui'
import {
  BandBadge,
  CalculationBreakdown,
  ComponentScores,
  EngineSelector,
  EngineStatus,
  InterpretationPanel,
  ScoreRing,
  ScoreScale,
} from '../components/ScoreDisplay'
import { ProposalClassification } from '../components/Trends'
import { PageHeader } from '../components/AppShell'
import { useAuth } from '../context/AuthContext'
import { useEngineConfig } from '../hooks/useEngineConfig'

const EXAMPLE = {
  title: 'A Web-Based Student Risk Prediction System Using Machine Learning',
  background:
    'Academic institutions need an early warning system that identifies students at risk of failing based on engagement, attendance, and assessment records.',
  problem_statement:
    'How can a secure web application predict academic risk and help faculty provide timely interventions?',
}

const EMPTY = { title: '', background: '', problem_statement: '' }

/* The three weight splits compared in the sensitivity analysis (Section 3.6.2.2),
 * as the TF-IDF weight α; SBERT takes β = 1 − α. */
const SPLITS = [0.6, 0.5, 0.4]
const DEFAULT_ALPHA = 0.4
/* How many closest studies an administrator may ask for; '' is the configured
 * default. */
const RESULT_COUNTS = [5, 10, 20, 50]

const oneDecimal = (value) => (Math.round(value * 10) / 10).toFixed(1)
/* S_total is linear in the weights, so any split can be read off one run. */
const splitScore = (scores, alpha) => alpha * scores.tfidf_score + (1 - alpha) * scores.sbert_score

export function AnalysePage() {
  const { engine, components, presets, scoreBands } = useEngineConfig()
  // Only administrators choose the scoring method; everyone else runs the
  // configured default. Students see the verdict without the workings: the
  // server sends them no calculation data, and this screen shows them none.
  const { isAdmin, role } = useAuth()
  const plain = role === 'student'
  const [form, setForm] = useState(EMPTY)
  /* The chosen scoring combination. Empty until the configuration arrives, at
   * which point it is seeded from whatever the backend has configured, so the
   * selector opens on the active default rather than on an arbitrary option. */
  const [preset, setPreset] = useState('')
  const [results, setResults] = useState(null)
  const [expanded, setExpanded] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [errors, setErrors] = useState({})
  /* Administrator research tools: the weight split, and an anchor study to
   * report wherever it ranks. */
  const [alpha, setAlpha] = useState(DEFAULT_ALPHA)
  const [anchorId, setAnchorId] = useState('')
  const [topK, setTopK] = useState('')

  useEffect(() => {
    if (!preset && engine?.preset) setPreset(engine.preset)
  }, [engine, preset])

  const selectedPreset = presets.find((p) => p.key === preset)
  const hybridSelected = selectedPreset?.mode === 'hybrid'

  /* The meter and the method selector describe one thing: TF-IDF only is
   * α = 1.0, SBERT only is α = 0.0, and a hybrid is anything between. Choosing a
   * single-model method moves the meter to its end; moving the meter away from
   * a single-model method switches to the hybrid of the same TF-IDF variant. */
  function choosePreset(key) {
    const next = presets.find((p) => p.key === key)
    setPreset(key)
    if (next?.mode === 'tfidf') setAlpha(1)
    else if (next?.mode === 'sbert') setAlpha(0)
    else if (next?.mode === 'hybrid' && !hybridSelected) setAlpha(DEFAULT_ALPHA)
  }

  function chooseAlpha(value) {
    setAlpha(value)
    if (selectedPreset && selectedPreset.mode !== 'hybrid') {
      const variant = selectedPreset.variant ?? 'raw'
      const hybrid = presets.find((p) => p.mode === 'hybrid' && p.variant === variant)
      if (hybrid) setPreset(hybrid.key)
    }
  }

  const update = (event) =>
    setForm((prev) => ({ ...prev, [event.target.name]: event.target.value }))

  /* The settings the results on screen were produced with, and a counter so a
   * slow earlier response can never overwrite a newer one. */
  const lastRun = useRef(null)
  const sequence = useRef(0)

  async function runAnalysis({ scroll }) {
    const id = ++sequence.current
    const settings = { alpha: oneDecimal(alpha), preset, topK }
    setLoading(true)
    setError('')
    setErrors({})

    try {
      const payload = { ...form, preset: isAdmin ? preset : '' }
      if (isAdmin) {
        if (hybridSelected) payload.tfidf_weight = Number(settings.alpha)
        if (anchorId) payload.anchor_id = Number(anchorId)
        if (topK) payload.top_k = Number(topK)
      }
      const data = await similarity.compare(payload)
      if (id !== sequence.current) return
      lastRun.current = settings
      setResults(data)
      if (scroll) {
        // Open the top result by default: it is the one that matters.
        setExpanded(data.results?.[0]?.research_id ?? null)
        // Scrolling the results into view is what a reader expects after a
        // submission that replaces the content below the fold.
        requestAnimationFrame(() =>
          document
            .getElementById('analysis-results')
            ?.scrollIntoView({ behavior: 'smooth', block: 'start' }),
        )
      } else {
        // A re-run from the meter keeps the reader where they are.
        setExpanded((open) =>
          data.results?.some((r) => r.research_id === open)
            ? open
            : (data.results?.[0]?.research_id ?? null),
        )
      }
    } catch (caught) {
      if (id !== sequence.current) return
      setError(describeError(caught, 'The analysis could not be completed.'))
      setErrors(fieldErrors(caught))
      setResults(null)
    } finally {
      if (id === sequence.current) setLoading(false)
    }
  }

  function analyse(event) {
    event.preventDefault()
    runAnalysis({ scroll: true })
  }

  /* Once results are on screen, changing the weights or the method re-runs the
   * analysis, so the numbers always match the settings shown. Debounced, so
   * dragging the meter sends one request when it settles, not one per step. */
  useEffect(() => {
    if (!isAdmin || !results || !lastRun.current) return undefined
    const last = lastRun.current
    if (last.alpha === oneDecimal(alpha) && last.preset === preset && last.topK === topK) {
      return undefined
    }
    const timer = setTimeout(() => runAnalysis({ scroll: false }), 400)
    return () => clearTimeout(timer)
    // runAnalysis is recreated every render; only the settings should trigger.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [alpha, preset, topK])

  const activeEngine = results?.engine ?? engine

  return (
    <div className="page analyse">
      <PageHeader
        title="Assess research similarity"
        actions={plain ? null : (
          <div className="analyse__engine-card">
            <EngineSelector
              presets={presets}
              value={preset}
              onChange={choosePreset}
              components={components}
              engine={activeEngine}
              locked={!isAdmin}
            />
          </div>
        )}
      />

      <Card as="form" className="analyse__form" onSubmit={analyse} noValidate>
        <Field
          label="Proposed research title"
          htmlFor="query-title"
          error={errors.title}
          required
        >
          <TextInput
            id="query-title"
            name="title"
            value={form.title}
            onChange={update}
            placeholder="e.g. A Predictive Analytics System for Student Retention"
            required
            minLength={10}
            error={errors.title}
          />
        </Field>

        <div className="analyse__grid">
          <Field
            label="Background and context"
            htmlFor="query-background"
            error={errors.background}
          >
            <TextArea
              id="query-background"
              name="background"
              value={form.background}
              onChange={update}
              rows={5}
              placeholder="Who is affected, in what setting, and why it matters."
              error={errors.background}
            />
          </Field>

          <Field
            label="Problem statement"
            htmlFor="query-problem"
            error={errors.problem_statement}
          >
            <TextArea
              id="query-problem"
              name="problem_statement"
              value={form.problem_statement}
              onChange={update}
              rows={5}
              placeholder="The specific question or gap the study resolves."
              error={errors.problem_statement}
            />
          </Field>
        </div>

        {isAdmin && (
          <ResearchTools
            alpha={alpha}
            setAlpha={chooseAlpha}
            anchorId={anchorId}
            setAnchorId={setAnchorId}
            mode={selectedPreset?.mode}
            topK={topK}
            setTopK={setTopK}
            defaultTopK={engine?.top_k}
            updating={loading && Boolean(results)}
            error={errors.anchor_id || errors.tfidf_weight || errors.top_k}
          />
        )}

        <Feedback tone="error">{error}</Feedback>

        <div className="analyse__footer">
          <p className="muted">
            A background and problem statement give a more accurate match than a
            title alone.
          </p>
          <div className="analyse__actions">
            {/* The sample proposal is an administrator convenience for demonstrations;
                students and faculty enter their own proposals. */}
            {isAdmin && (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={() => setForm(EXAMPLE)}
                disabled={loading}
              >
                Load example
              </Button>
            )}
            {(form.title || form.background || form.problem_statement) && (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={() => {
                  setForm(EMPTY)
                  setResults(null)
                  setError('')
                }}
                disabled={loading}
              >
                Clear
              </Button>
            )}
            <Button type="submit" loading={loading} icon="spark">
              {loading ? 'Calculating…' : 'Run similarity analysis'}
            </Button>
          </div>
        </div>
      </Card>

      {loading && !results && (
        <Card className="analyse__loading">
          <p className="muted">Scoring against the archive…</p>
          <Skeleton lines={4} />
        </Card>
      )}

      {results && (
        <>
          <ProposalClassification classification={results.classification} plain={plain} />
          <Results
            data={results}
            expanded={expanded}
            setExpanded={setExpanded}
            scoreBands={scoreBands}
            researchView={isAdmin}
            plain={plain}
          />
        </>
      )}
    </div>
  )
}

/* ── Results ─────────────────────────────────────────────────────────── */

/* ── Administrator research tools ────────────────────────────────────── */

function ResearchTools({
  alpha, setAlpha, anchorId, setAnchorId, mode, topK, setTopK, defaultTopK, updating, error,
}) {
  const beta = 1 - alpha
  const fixed = mode === 'tfidf' ? 'TF-IDF only' : mode === 'sbert' ? 'SBERT only' : null
  return (
    <section className="research-tools" aria-labelledby="research-tools-title">
      <div className="research-tools__head">
        <h3 id="research-tools-title">Research tools</h3>
        <span className="muted">{updating ? 'Updating results…' : 'Administrator only'}</span>
      </div>

      <div className="research-tools__grid">
        <div className="weight-meter">
          <label htmlFor="weight-alpha" className="eyebrow">Weighting coefficients</label>
          <input
            id="weight-alpha"
            type="range"
            min="0"
            max="1"
            step="0.1"
            value={alpha}
            onChange={(event) => setAlpha(Number(event.target.value))}
            aria-valuetext={`TF-IDF ${oneDecimal(alpha)}, SBERT ${oneDecimal(beta)}`}
          />
          <div className="weight-meter__readout tabular">
            <span>TF-IDF α = <strong>{oneDecimal(alpha)}</strong></span>
            <span>SBERT β = <strong>{oneDecimal(beta)}</strong></span>
          </div>
          <div className="weight-meter__splits" role="group" aria-label="Weight splits">
            {SPLITS.map((split) => (
              <button
                key={split}
                type="button"
                className={`split-chip ${oneDecimal(split) === oneDecimal(alpha) ? 'is-active' : ''}`}
                onClick={() => setAlpha(split)}
                aria-pressed={oneDecimal(split) === oneDecimal(alpha)}
              >
                {oneDecimal(split)} / {oneDecimal(1 - split)}
              </button>
            ))}
          </div>
          <p className="research-tools__note muted">
            {fixed
              ? `${fixed} is the end of the meter. Moving it switches to the hybrid of the same method.`
              : 'α = 1.0 is TF-IDF only and α = 0.0 is SBERT only. Changing the meter updates the results, '
                + 'and every result shows its score under all three splits.'}
          </p>
        </div>

        <Field
          label="Anchor study ID (optional)"
          htmlFor="anchor-id"
          hint="This archived study is reported with its rank and scores even if it is not in the top results."
          error={error}
        >
          <TextInput
            id="anchor-id"
            type="number"
            min="1"
            inputMode="numeric"
            value={anchorId}
            onChange={(event) => setAnchorId(event.target.value.replace(/\D/g, ''))}
            placeholder="e.g. 106"
          />
        </Field>

        <Field
          label="Results to show"
          htmlFor="result-count"
          hint="How many of the closest studies to list, each with its full calculation."
        >
          <div className="select">
            <select
              id="result-count"
              className="input"
              value={topK}
              onChange={(event) => setTopK(event.target.value)}
            >
              <option value="">Default{defaultTopK ? ` (${defaultTopK})` : ''}</option>
              {RESULT_COUNTS.filter((count) => count !== defaultTopK).map((count) => (
                <option key={count} value={String(count)}>{count}</option>
              ))}
            </select>
            <Icon name="chevron" size={14} className="select__chevron" />
          </div>
        </Field>
      </div>
    </section>
  )
}

/* The final score under each of the three splits, read off one run. */
function SplitScores({ scores, alpha }) {
  return (
    <dl className="stat-pairs split-scores">
      {SPLITS.map((split) => (
        <div
          key={split}
          className={`stat-pairs__item ${oneDecimal(split) === oneDecimal(alpha) ? 'is-emphasis' : ''}`}
        >
          <dt>α {oneDecimal(split)} / β {oneDecimal(1 - split)}</dt>
          <dd className="tabular">{(splitScore(scores, split) * 100).toFixed(2)}%</dd>
        </div>
      ))}
    </dl>
  )
}

const ROW_HEADER = [
  'anchor_id', 'rank', 'tfidf_cosine', 'sbert_cosine', 'final_score', 'band',
  ...SPLITS.map((split) => `S_${oneDecimal(split)}_${oneDecimal(1 - split)}`),
]

function rowFor(item, hybrid) {
  const s = item.scores
  const four = (value) => (value === undefined ? '' : value.toFixed(4))
  return [
    item.research_id, item.rank, four(s.tfidf_score), four(s.sbert_score), four(s.total_score),
    s.interpretation?.label ?? '',
    ...SPLITS.map((split) => (hybrid ? four(splitScore(s, split)) : '')),
  ]
}

/* The anchor of a test pair: its scores and rank, wherever it placed. */
function AnchorPanel({ item, engine, total }) {
  const [open, setOpen] = useState(false)
  const [copied, setCopied] = useState('')
  const hybrid = engine.uses_tfidf && engine.uses_sbert
  const alpha = engine.weights?.tfidf ?? DEFAULT_ALPHA

  async function copy(kind) {
    const text = kind === 'header' ? ROW_HEADER.join('\t') : rowFor(item, hybrid).join('\t')
    try {
      await navigator.clipboard.writeText(text)
      setCopied(kind)
    } catch {
      setCopied('failed')
    }
  }

  return (
    <Card className="anchor-panel" as="section" aria-labelledby="anchor-title">
      <div className="anchor-panel__head">
        <div>
          <p className="eyebrow">Anchor study #{item.research_id}</p>
          <h3 id="anchor-title">{item.title}</h3>
        </div>
        <BandBadge interpretation={item.scores.interpretation} />
      </div>

      <dl className="stat-pairs">
        <div className="stat-pairs__item is-emphasis">
          <dt>Rank</dt>
          <dd className="tabular">{item.rank} of {total}</dd>
        </div>
        <div className="stat-pairs__item">
          <dt>Final score</dt>
          <dd className="tabular">{item.scores.total_percentage.toFixed(2)}%</dd>
        </div>
        {item.scores.tfidf_score !== undefined && (
          <div className="stat-pairs__item">
            <dt>TF-IDF cosine</dt>
            <dd className="tabular">{item.scores.tfidf_score.toFixed(4)}</dd>
          </div>
        )}
        {item.scores.sbert_score !== undefined && (
          <div className="stat-pairs__item">
            <dt>SBERT cosine</dt>
            <dd className="tabular">{item.scores.sbert_score.toFixed(4)}</dd>
          </div>
        )}
      </dl>

      {hybrid && <SplitScores scores={item.scores} alpha={alpha} />}

      <div className="anchor-panel__actions">
        <Button type="button" variant="ghost" size="sm" onClick={() => copy('row')}>
          {copied === 'row' ? 'Row copied' : 'Copy row for spreadsheet'}
        </Button>
        <Button type="button" variant="ghost" size="sm" onClick={() => copy('header')}>
          {copied === 'header' ? 'Header copied' : 'Copy column headers'}
        </Button>
        <Button type="button" variant="ghost" size="sm" onClick={() => setOpen(!open)}>
          {open ? 'Hide the calculation' : 'Show the calculation'}
        </Button>
        {copied === 'failed' && <span className="muted">Copy was blocked by the browser.</span>}
      </div>

      {open && <CalculationBreakdown result={item} engine={engine} full />}
    </Card>
  )
}

/* ── Results ─────────────────────────────────────────────────────────── */

function Results({ data, expanded, setExpanded, scoreBands, researchView, plain }) {
  const { results, engine, warnings } = data
  const top = results[0]
  const tracked = data.tracked?.[0]
  const showSplits = researchView && engine.uses_tfidf && engine.uses_sbert

  return (
    <div className="results animate-in" id="analysis-results">
      <SectionHeading
        eyebrow="Analysis results"
        title={
          results.length
            ? `Top ${results.length} closest ${results.length === 1 ? 'study' : 'studies'}`
            : 'No comparable studies found'
        }
        description={`Compared against ${data.total_documents_compared} archived studies.`}
        actions={plain ? null : <EngineStatus engine={engine} compact />}
      />

      {warnings?.map((warning, index) => (
        <Feedback key={index} tone="warning">
          {warning}
        </Feedback>
      ))}

      {top && (
        <Card className="results__headline">
          <ScoreRing
            value={top.scores.total_percentage}
            band={top.scores.interpretation?.band}
            size={112}
          />
          <div className="results__headline-body">
            <p className="eyebrow">Closest match</p>
            <h3>{top.title}</h3>
            <InterpretationPanel interpretation={top.scores.interpretation} />
          </div>
        </Card>
      )}

      {researchView && tracked && (
        <AnchorPanel item={tracked} engine={engine} total={data.total_documents_compared} />
      )}

      <div className="results__list">
        {results.map((item) => (
          <ResultCard
            key={item.research_id}
            item={item}
            engine={engine}
            showSplits={showSplits}
            plain={plain}
            full={researchView}
            open={expanded === item.research_id}
            onToggle={() =>
              setExpanded(expanded === item.research_id ? null : item.research_id)
            }
          />
        ))}
      </div>

      <Card>
        <ScoreScale
          bands={scoreBands}
          activeBand={top?.scores.interpretation?.band}
        />
      </Card>

      {!plain && <ProcessPanel data={data} full={researchView} />}
    </div>
  )
}

//: Characters of a result's abstract shown before the card is opened.
const RESULT_ABSTRACT_PREVIEW = 240

function ResultCard({ item, engine, open, onToggle, showSplits, plain, full }) {
  const panelId = `result-panel-${item.research_id}`
  /* The card head opens the full abstract, as the ISO evaluators asked that a
   * result be clickable. Only offered when there is more to show. */
  const [showAbstract, setShowAbstract] = useState(false)
  const expandable = (item.abstract?.length ?? 0) > RESULT_ABSTRACT_PREVIEW
  const toggleAbstract = () => setShowAbstract((shown) => !shown)
  const headProps = expandable
    ? {
        role: 'button',
        tabIndex: 0,
        'aria-expanded': showAbstract,
        className: 'result__head result__head--clickable',
        title: showAbstract ? 'Show less' : 'Read the full abstract',
        onClick: toggleAbstract,
        onKeyDown: (event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault()
            toggleAbstract()
          }
        },
      }
    : { className: 'result__head' }

  return (
    <Card className={`result ${open ? 'is-open' : ''}`} as="article">
      <div {...headProps}>
        <span className="result__rank tabular" aria-label={`Rank ${item.rank}`}>
          {item.rank}
        </span>

        <div className="result__summary">
          <h3>{item.title}</h3>
          <p className="muted">
            {showAbstract ? item.abstract : truncate(item.abstract, RESULT_ABSTRACT_PREVIEW)}
          </p>
          {expandable && (
            <span className="result__more">
              {showAbstract ? 'Show less' : 'Read the full abstract'}
            </span>
          )}
          <BandBadge interpretation={item.scores.interpretation} />
        </div>

        <div className="result__score">
          <strong className="tabular">
            {item.scores.total_percentage.toFixed(1)}%
          </strong>
          <span className="muted">similarity</span>
        </div>
      </div>

      {plain ? (
        <CommonTerms terms={item.common_terms} />
      ) : (
        <ComponentScores scores={item.scores} engine={engine} />
      )}

      {showSplits && <SplitScores scores={item.scores} alpha={engine.weights?.tfidf ?? DEFAULT_ALPHA} />}

      {!plain && (
        <>
          <button
            className="result__toggle"
            onClick={onToggle}
            aria-expanded={open}
            aria-controls={panelId}
          >
            {open ? 'Hide the calculation' : 'Show how this score was calculated'}
            <Icon name="chevron" size={15} className="result__toggle-icon" />
          </button>

          {open && (
            <div id={panelId}>
              <CalculationBreakdown result={item} engine={engine} full={full} />
            </div>
          )}
        </>
      )}
    </Card>
  )
}

/* Why a study matched, for a student: the words the two texts share, most
 * influential first, with no numbers attached. */
function CommonTerms({ terms }) {
  if (!terms?.length) return null
  return (
    <div className="common-terms">
      <p className="eyebrow">Words in common</p>
      <div className="token-chips">
        {terms.map((term) => <code key={term}>{term}</code>)}
      </div>
    </div>
  )
}

/* ── Preprocessing and sanitisation disclosure ───────────────────────── */

function ProcessPanel({ data, full = false }) {
  const tokenLimit = full ? Infinity : 24
  const { preprocessing, sanitization } = data
  const threats = Object.entries(sanitization ?? {}).flatMap(([field, report]) =>
    (report.threats_neutralized ?? []).map((note) => ({ field, note })),
  )
  const normalisations = Object.entries(sanitization ?? {}).flatMap(([field, report]) =>
    (report.normalizations ?? []).map((note) => ({ field, note })),
  )

  return (
    <details className="process">
      <summary>
        <span>Preprocessing and safety procedure</span>
        <Icon name="chevron" size={16} />
      </summary>

      <div className="process__body">
        <div className="process__safety">
          <h4>Sanitisation gate</h4>
          {threats.length === 0 ? (
            <p className="muted">No unsafe content found.</p>
          ) : (
            <ul className="process__threats">
              {threats.map((entry, index) => (
                <li key={index}>
                  <Badge tone="danger">{entry.field}</Badge> {entry.note}
                </li>
              ))}
            </ul>
          )}
          {normalisations.length > 0 && (
            <p className="muted process__normalisations">
              Tidied:{' '}
              {normalisations.map((entry) => entry.note.toLowerCase()).join('; ')}.
            </p>
          )}
        </div>

        <div className="process__steps">
          <h4>
            Preprocessing pipeline
            <Badge tone="neutral">{preprocessing?.backend}</Badge>
          </h4>
          <p className="muted">
            {preprocessing?.token_count} terms used for word matching.
          </p>

          <ol className="process__list">
            {(preprocessing?.steps ?? []).map((step, index) => (
              <li key={step.name}>
                <span className="process__number tabular">
                  {String(index + 1).padStart(2, '0')}
                </span>
                <div>
                  <strong>{step.name}</strong>
                  <p className="muted">{step.description}</p>
                  {step.tool && <code className="process__tool">{step.tool}</code>}
                  {Array.isArray(step.result) && step.result.length > 0 && (
                    <div className={`token-chips ${full ? 'token-chips--scroll' : ''}`}>
                      {step.result.slice(0, tokenLimit).map((token, tokenIndex) => (
                        <code key={`${token}-${tokenIndex}`}>
                          {typeof token === 'string' ? token : JSON.stringify(token)}
                        </code>
                      ))}
                      {step.result.length > tokenLimit && (
                        <span className="muted">
                          +{step.result.length - tokenLimit} more
                        </span>
                      )}
                    </div>
                  )}
                  {step.changes?.length > 0 && (
                    <p className="muted process__changes">
                      Lemmatised:{' '}
                      {step.changes
                        .slice(0, full ? undefined : 8)
                        .map((change) => `${change.original} → ${change.lemmatized}`)
                        .join(', ')}
                    </p>
                  )}
                </div>
              </li>
            ))}
          </ol>

          {preprocessing?.processed_text && (
            <div className="process__output">
              <p className="eyebrow">Final token stream</p>
              <code>{preprocessing.processed_text}</code>
            </div>
          )}
        </div>
      </div>
    </details>
  )
}

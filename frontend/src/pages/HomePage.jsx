/*
 * Home.
 *
 * Copy is kept short on purpose. An earlier version explained its own design
 * decisions on screen -- why a choice was made, what it was made instead of --
 * which is reasoning that belongs in the source, not in front of someone
 * trying to check a title.
 */

import { Link, useNavigate } from 'react-router-dom'

import { useAuth } from '../context/AuthContext'
import { useEngineConfig } from '../hooks/useEngineConfig'
import { Icon } from '../components/ui'

const STAGES = [
  ['Clean', 'Markup and stray characters are removed.'],
  ['Prepare', 'Text is tokenised, stripped of common words and lemmatised.'],
  ['Score', 'Both measures run across the whole archive.'],
  ['Rank', 'Results come back with their workings.'],
]

/* The same process for a student, without the vocabulary of how it is done. */
const PLAIN_STAGES = [
  ['Tidy', 'Your text is cleaned up so only the words that matter are compared.'],
  ['Compare', 'It is checked against every study in the archive.'],
  ['Rank', 'The closest studies come back first, with what to do next.'],
]

const VARIANTS = [
  ['Raw', ''],
  ['Logarithmic', 'Repetition counts for less.'],
  ['Augmented', 'Ignores document length.'],
]

const SEMANTIC = [
  ['Paraphrase', 'The same idea in different words.'],
  ['Synonyms', 'Attrition and dropout, forecasting and prediction.'],
  ['Context', 'Meaning that depends on surrounding words.'],
]

export function HomePage() {
  const navigate = useNavigate()
  const { engine, components } = useEngineConfig()
  // Students get the idea without the method names, formulas or model details.
  const { role, canManageArchive } = useAuth()
  const plain = role === 'student'
  const semanticOffline = components?.sbert && !components.sbert.available
  const hybrid = Boolean(engine?.uses_tfidf && engine?.uses_sbert)

  return (
    <div className="home">
      <section className="hero">
        <div className="hero__photo" aria-hidden="true" />
        <div className="hero__glow" aria-hidden="true" />

        <div className="hero__content">
          <h1 className="hero__title">
            Research
            <br />
            Similarity Engine
          </h1>

          <div className="hero__actions">
            <button
              className="btn btn--primary btn--lg"
              onClick={() => navigate('/analyse')}
            >
              <span>Analyse a proposal</span>
            </button>
            <Link to="/archive" className="btn btn--glass btn--lg">
              <span>Browse the archive</span>
              <Icon name="chevron" size={15} className="btn__chevron" />
            </Link>
            {/* Faculty and administrators add studies; give them the shortcut here. */}
            {canManageArchive && (
              <Link to="/archive/new" className="btn btn--glass btn--lg">
                <Icon name="add" size={15} />
                <span>Add research</span>
              </Link>
            )}
          </div>
        </div>

        <div className="hero__horizon" aria-hidden="true" />
      </section>

      <section className="section">
        <div className="section__head">
          <h2>How a score is produced</h2>
          <p className="section__lede muted">
            Two measures run on every comparison. One matches words, the other
            matches meaning.
          </p>
        </div>

        {/* Laid out as a sum -- TF-IDF + SBERT = Hybrid -- because that is
         * what the third card is. The operators are dropped when a preset
         * runs only one of the two measures, since there is no sum to show. */}
        <div className={`method__grid${hybrid ? ' method__grid--sum' : ''}`}>
          <article className="method__card method__card--tfidf">
            <h3>{plain ? 'Words' : 'TF-IDF'}</h3>
            <p className="muted">
              Compares the words two texts share, weighting rare terms above
              common ones.
            </p>
          </article>

          {hybrid && (
            <div className="method__op" aria-hidden="true">
              +
            </div>
          )}

          <article className="method__card method__card--sbert">
            <h3>{plain ? 'Meaning' : 'SBERT'}</h3>
            <p className="muted">
              Compares meaning, so two studies can match without sharing
              vocabulary.
            </p>
          </article>

          {hybrid && (
            <div className="method__op" aria-hidden="true">
              =
            </div>
          )}

          <article className="method__card method__card--combined">
            <h3>{plain ? 'Your score' : hybrid ? 'Hybrid' : (engine?.preset_short_label ?? 'Hybrid')}</h3>
            <p className="muted">
              {plain
                ? 'One percentage showing how closely a study resembles yours.'
                : hybrid
                  ? `${Math.round(engine.weights.tfidf * 100)}% words, ${Math.round(engine.weights.sbert * 100)}% meaning.`
                  : 'The measure currently in use.'}
            </p>
          </article>
        </div>
      </section>

      <section className="section detail">
        <div className="section__head">
          <h2>Background</h2>
        </div>
        <div className="prose">
          <p>
            The college finishes new studies every year. Checking a proposal
            against all of them by hand means reading titles and trusting your
            memory, which misses the case that matters most: work covering the
            same ground in different words.
          </p>
          <p>
            {plain
              ? 'This compares your proposal against every archived study and shows '
                + 'which ones come closest, so you can refine your topic before '
                + 'committing to it.'
              : 'This compares a proposal against every archived study and shows the '
                + 'terms and figures behind each result, so a claim about similarity '
                + 'can be examined rather than taken on trust.'}
          </p>
        </div>

        <div className="section__head detail__subhead">
          <h3>The process</h3>
        </div>
        <ol className="stages">
          {(plain ? PLAIN_STAGES : STAGES).map(([title, body], index) => (
            <li key={title}>
              <span className="stages__num tabular" aria-hidden="true">
                {index + 1}
              </span>
              <div>
                <h4>{title}</h4>
                <p className="muted">{body}</p>
              </div>
            </li>
          ))}
        </ol>

        {!plain && (
          <>
            <div className="section__head detail__subhead">
              <h3>The two measures</h3>
            </div>

            <div className="feature-grid">
              <article className="feature feature--tfidf">
                <h4>TF-IDF</h4>
                <p className="muted">
                  Scores a word by how often it appears in a study, set against how
                  rare it is across the archive. A word in almost every study tells
                  you little; a word in three tells you a lot. Studies are then
                  compared by the angle between their weighted word vectors.
                </p>

                <h5>Three ways to count terms</h5>
                <ul className="feature__list">
                  {VARIANTS.map(([name, body]) => (
                    <li key={name}>
                      <strong>{name}</strong>
                      {body && <span className="muted">{body}</span>}
                    </li>
                  ))}
                </ul>

                <p className="feature__limit">
                  It matches words, not meaning, so a rewritten title can slip past
                  it.
                </p>
              </article>

              <article className="feature feature--sbert">
                <h4>SBERT</h4>
                <p className="muted">
                  Turns a passage into a single vector using a sentence transformer
                  (<code>all-MiniLM-L6-v2</code>, 384 dimensions). Passages that
                  describe the same thing land near each other whatever words they
                  use.
                </p>

                <h5>What it catches</h5>
                <ul className="feature__list">
                  {SEMANTIC.map(([name, body]) => (
                    <li key={name}>
                      <strong>{name}</strong>
                      <span className="muted">{body}</span>
                    </li>
                  ))}
                </ul>

                <p className="feature__limit">
                  It can blur the exact wording that separates two close studies.
                </p>
              </article>
            </div>

            <p className="detail__note muted">
              The two fail in opposite directions, which is why both run. On this
              archive a dropout-prediction proposal matches a maternal health study
              on words alone; adding meaning moves the right study to the top.
            </p>
          </>
        )}

        {semanticOffline && (
          <p className="detail__warning">
            {plain
              ? 'Part of the check is unavailable right now, so results may be less complete than usual.'
              : 'Semantic scoring is unavailable. Results use word matching only.'}
          </p>
        )}
      </section>
    </div>
  )
}

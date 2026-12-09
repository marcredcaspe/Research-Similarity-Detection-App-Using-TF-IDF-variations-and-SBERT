/*
 * First-sign-in tutorial.
 *
 * Each role sees only the pages and features it can use. Screenshots are
 * optional; without them, the tour presents its notes as a text-only list.
 */

import { useCallback, useEffect, useId, useRef, useState } from 'react'

import steps from '../data/tutorial.json'
import { Icon } from './ui'

export function Tutorial({ role, onClose }) {
  const pages = steps[role] ?? steps.student ?? []
  const [index, setIndex] = useState(0)
  const [hovered, setHovered] = useState(null)
  const closeRef = useRef(null)
  const titleId = useId()

  const last = index === pages.length - 1
  const go = useCallback(
    (delta) => setIndex((current) => Math.min(Math.max(current + delta, 0), pages.length - 1)),
    [pages.length],
  )

  useEffect(() => {
    closeRef.current?.focus()
  }, [])

  useEffect(() => {
    const onKey = (event) => {
      if (event.key === 'Escape') onClose()
      else if (event.key === 'ArrowRight') go(1)
      else if (event.key === 'ArrowLeft') go(-1)
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [go, onClose])

  if (!pages.length) return null
  const page = pages[index]

  return (
    <div className="tutorial-overlay">
      <div
        className="tutorial"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
      >
        <header className="tutorial__head">
          <div>
            <p className="eyebrow">
              Quick tour · {index + 1} of {pages.length}
            </p>
            <h2 id={titleId}>{page.title}</h2>
            {page.intro && <p className="tutorial__intro muted">{page.intro}</p>}
          </div>
          <button
            ref={closeRef}
            type="button"
            className="tutorial__close"
            onClick={onClose}
            aria-label="Close the tutorial"
            title="Close the tutorial"
          >
            <Icon name="close" size={26} />
          </button>
        </header>

        <div className={`tutorial__body ${page.image ? '' : 'tutorial__body--text-only'}`}>
          {page.image && (
            <figure className="tutorial__shot">
              <img src={`/tutorial/${page.image}`} alt={`Screenshot of the ${page.title} page`} />
              {page.markers.map((marker, n) => (
                <span
                  key={n}
                  className={`tutorial__marker ${hovered === n ? 'is-active' : ''}`}
                  style={{ left: `${marker.x}%`, top: `${marker.y}%` }}
                  onMouseEnter={() => setHovered(n)}
                  onMouseLeave={() => setHovered(null)}
                  aria-hidden="true"
                >
                  {n + 1}
                </span>
              ))}
            </figure>
          )}

          <ol className="tutorial__notes">
            {page.markers.map((marker, n) => (
              <li
                key={n}
                className={hovered === n ? 'is-active' : ''}
                onMouseEnter={() => setHovered(n)}
                onMouseLeave={() => setHovered(null)}
              >
                <span className="tutorial__num" aria-hidden="true">{n + 1}</span>
                <div>
                  <strong>{marker.label}</strong>
                  <p>{marker.text}</p>
                </div>
              </li>
            ))}
          </ol>
        </div>

        <footer className="tutorial__foot">
          <button
            type="button"
            className="tutorial__arrow"
            onClick={() => go(-1)}
            disabled={index === 0}
            aria-label="Previous page"
          >
            <Icon name="arrowLeft" size={22} />
          </button>

          <div className="tutorial__dots" role="tablist" aria-label="Tutorial pages">
            {pages.map((p, n) => (
              <button
                key={`${p.title}-${n}`}
                type="button"
                role="tab"
                aria-selected={n === index}
                aria-label={`${n + 1}. ${p.title}`}
                className={n === index ? 'is-active' : ''}
                onClick={() => setIndex(n)}
              />
            ))}
          </div>

          {last ? (
            <button type="button" className="btn btn--primary btn--md" onClick={onClose}>
              <span>Finish</span>
            </button>
          ) : (
            <button
              type="button"
              className="tutorial__arrow tutorial__arrow--next"
              onClick={() => go(1)}
              aria-label="Next page"
            >
              <Icon name="arrowRight" size={22} />
            </button>
          )}
        </footer>
      </div>
    </div>
  )
}

/*
 * Research trend statistics, fetched once per classification method and shared.
 *
 * Several screens need the domain list -- the home statistics, the archive
 * filter chips, the trends page -- so each request is cached in a module-scoped
 * map of promises, keyed by preset, rather than repeated per mount. Switching
 * back to a method already viewed is then instant.
 */

import { useEffect, useState } from 'react'

import { describeError } from '../api/client'
import { similarity } from '../api/endpoints'

const cached = new Map()

/** Discard every cached method after a change that alters the statistics. */
export function invalidateTrends() {
  cached.clear()
}

/**
 * @param {string} preset Classification method key. Empty uses the stored
 *   labels, which the configured default engine assigned.
 */
export function useTrends(preset = '') {
  const [state, setState] = useState({
    loading: !cached.has(preset),
    domains: [],
    techniques: [],
    archive: null,
    method: null,
    error: '',
  })

  useEffect(() => {
    let active = true
    setState((prev) => ({ ...prev, loading: true, error: '' }))

    // terms:false skips the distinctive-vocabulary calculation, which costs
    // a TF-IDF fit and which nothing on screen uses any more.
    if (!cached.has(preset)) {
      cached.set(preset, similarity.trends({ terms: false, preset }))
    }

    cached
      .get(preset)
      .then((data) => {
        if (!active) return
        setState({
          loading: false,
          domains: data.domains ?? [],
          techniques: data.techniques ?? [],
          archive: data.archive ?? null,
          method: data.method ?? null,
          error: '',
        })
      })
      .catch((caught) => {
        // Drop the cache so a later mount retries.
        cached.delete(preset)
        if (!active) return
        setState((prev) => ({
          ...prev,
          loading: false,
          domains: [],
          error: describeError(caught, 'The research domains could not be loaded.'),
        }))
      })

    return () => {
      active = false
    }
  }, [preset])

  return state
}

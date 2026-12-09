/*
 * The active engine configuration, fetched once and shared.
 *
 * Every screen that displays a score needs to say which mode and TF-IDF variant
 * produced it, so the result is fetched once at shell level and cached in a
 * module-scoped promise rather than re-requested per page.
 */

import { useEffect, useState } from 'react'

import { similarity } from '../api/endpoints'

let cached = null

/** Discard the cache, so a settings change is picked up without a full reload. */
export function invalidateEngineConfig() {
  cached = null
}

export function useEngineConfig() {
  const [state, setState] = useState({
    loading: !cached,
    engine: null,
    components: null,
    presets: [],
    variants: [],
    scoreBands: [],
    indexHealth: null,
    error: '',
  })

  useEffect(() => {
    let active = true

    cached ??= similarity.engineConfig()

    cached
      .then((data) => {
        if (!active) return
        setState({
          loading: false,
          engine: data.active,
          components: data.components,
          presets: data.presets ?? [],
          variants: data.variants ?? [],
          scoreBands: data.score_bands ?? [],
          indexHealth: data.index_health ?? null,
          error: '',
        })
      })
      .catch(() => {
        if (!active) return
        // A failure here is not worth blocking the UI over: the engine metadata
        // is descriptive, and every response also carries its own `engine`
        // block. Drop the cache so a later mount retries.
        cached = null
        setState((prev) => ({ ...prev, loading: false, error: 'unavailable' }))
      })

    return () => {
      active = false
    }
  }, [])

  return state
}

/*
 * HTTP client.
 *
 * The important piece here is the 401 refresh interceptor.
 *
 * The backend issues a 2-hour access token and a 7-day refresh token, and
 * exposes /api/auth/token/refresh/. The previous frontend never called it and
 * had no 401 handling at all: after two hours every action failed with a raw
 * error toast while the stale session sat in localStorage, so the app looked
 * broken with no way back except manually signing out.
 *
 * Now a 401 triggers one refresh attempt and the original request is replayed.
 * Concurrent 401s share a single in-flight refresh -- without that, five parallel
 * requests would fire five refreshes, and because the backend rotates and
 * blacklists refresh tokens, four of them would be rejected and the user would be
 * signed out mid-session.
 */

import axios from 'axios'

/* Same-origin by default: Vite proxies /api to Django in development, so there
 * is no absolute backend URL to keep in sync and no CORS preflight. */
export const API_BASE = import.meta.env.VITE_API_URL || '/api'

const STORAGE_KEY = 'ccis.session.v2'

/* ── Session storage ─────────────────────────────────────────────────────
 *
 * Tokens live in localStorage. This is a deliberate, documented trade-off: it
 * is readable by injected script, but the alternative (an httpOnly cookie)
 * requires CSRF handling the JWT setup does not have. The bounded access-token
 * lifetime and revocable refresh token are the mitigation.
 */

export function readSession() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw)
    // Reject a malformed or partial record rather than letting a missing token
    // surface later as an unexplained 401 loop.
    if (!parsed?.tokens?.access || !parsed?.user) return null
    return parsed
  } catch {
    // Corrupt JSON: discard it so the app starts from a clean signed-out state.
    localStorage.removeItem(STORAGE_KEY)
    return null
  }
}

export function writeSession(session) {
  if (session) {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(session))
  } else {
    localStorage.removeItem(STORAGE_KEY)
  }
}

function currentAccess() {
  return readSession()?.tokens?.access ?? null
}

function currentRefresh() {
  return readSession()?.tokens?.refresh ?? null
}

/* ── Client ──────────────────────────────────────────────────────────── */

export const api = axios.create({
  baseURL: API_BASE,
  headers: { 'Content-Type': 'application/json' },
  timeout: 120_000, // a cold SBERT model load on first request is slow
})

api.interceptors.request.use((config) => {
  const token = currentAccess()
  if (token && !config.skipAuth) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

/* Subscribers waiting on an in-flight refresh. */
let refreshInFlight = null
const sessionExpiredHandlers = new Set()

/** Register a callback invoked when the session cannot be recovered. */
export function onSessionExpired(handler) {
  sessionExpiredHandlers.add(handler)
  return () => sessionExpiredHandlers.delete(handler)
}

function notifySessionExpired() {
  writeSession(null)
  sessionExpiredHandlers.forEach((handler) => handler())
}

async function refreshAccessToken() {
  const refresh = currentRefresh()
  if (!refresh) throw new Error('No refresh token available.')

  /* skipAuth matters: sending the expired access token on the refresh call
   * would have it rejected before the refresh token is even examined. */
  const { data } = await api.post(
    '/auth/token/refresh/',
    { refresh },
    { skipAuth: true, _isRefresh: true },
  )

  const session = readSession()
  if (!session) throw new Error('Session disappeared during refresh.')

  const next = {
    ...session,
    tokens: {
      access: data.access,
      // ROTATE_REFRESH_TOKENS is on, so the response carries a new refresh
      // token. Failing to store it would leave the old one blacklisted and the
      // next refresh would fail.
      refresh: data.refresh ?? refresh,
    },
  }
  writeSession(next)
  return next.tokens.access
}

api.interceptors.response.use(
  (response) => response,
  async (error) => {
    const { config, response } = error

    if (!response || response.status !== 401 || !config) {
      return Promise.reject(error)
    }

    /* Never try to refresh a failed refresh, and never retry twice -- either
     * would loop. */
    if (config._isRefresh || config._retried || config.skipAuth) {
      if (config._isRefresh) notifySessionExpired()
      return Promise.reject(error)
    }

    if (!currentRefresh()) {
      notifySessionExpired()
      return Promise.reject(error)
    }

    /* Share one refresh across every request that got a 401 at the same time. */
    refreshInFlight ??= refreshAccessToken().finally(() => {
      refreshInFlight = null
    })

    try {
      const token = await refreshInFlight
      config._retried = true
      config.headers = { ...config.headers, Authorization: `Bearer ${token}` }
      return api(config)
    } catch {
      notifySessionExpired()
      return Promise.reject(error)
    }
  },
)

/* ── Error normalisation ─────────────────────────────────────────────── */

/**
 * Turn any axios failure into a single readable sentence.
 *
 * DRF returns errors in several shapes -- `{detail}`, `{field: [messages]}`, a
 * bare string, a list -- and the engine adds `{code, detail, context}`. The old
 * client did `Object.values(data).flat().join(' ')`, which rendered nested
 * objects as "[object Object]".
 */
export function describeError(error, fallback = 'Something went wrong.') {
  if (!error) return fallback

  if (error.code === 'ECONNABORTED') {
    return 'The request timed out. The first analysis after a restart can be slow while the model loads.'
  }

  const data = error.response?.data
  if (!data) {
    if (error.request) {
      return 'Cannot reach the server. Confirm the Django backend is running on port 8000.'
    }
    return error.message || fallback
  }

  if (typeof data === 'string') return data
  if (typeof data.detail === 'string') return data.detail

  const parts = []
  const walk = (value, key) => {
    if (value == null) return
    if (typeof value === 'string') {
      parts.push(key && key !== 'detail' ? `${humanise(key)}: ${value}` : value)
    } else if (Array.isArray(value)) {
      value.forEach((item) => walk(item, key))
    } else if (typeof value === 'object') {
      Object.entries(value).forEach(([childKey, child]) => walk(child, childKey))
    }
  }
  Object.entries(data).forEach(([key, value]) => {
    // `code` and `context` are machine-readable companions to `detail`; showing
    // them would only add noise to the sentence.
    if (key === 'code' || key === 'context') return
    walk(value, key)
  })

  return parts.length ? parts.join(' ') : fallback
}

function humanise(key) {
  const text = key.replace(/_/g, ' ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** Field-level errors, for rendering messages beside the inputs they concern. */
export function fieldErrors(error) {
  const data = error?.response?.data
  if (!data || typeof data !== 'object' || Array.isArray(data)) return {}

  return Object.fromEntries(
    Object.entries(data)
      .filter(([key]) => !['detail', 'code', 'context', 'component'].includes(key))
      .map(([key, value]) => [
        key,
        Array.isArray(value) ? value.join(' ') : String(value),
      ]),
  )
}

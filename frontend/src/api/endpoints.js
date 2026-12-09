/*
 * Every backend call the app makes, in one place.
 *
 * Keeping the URL strings here rather than scattered through components means a
 * route change is a one-line edit, and it makes the app's full API surface
 * readable at a glance.
 */

import { api } from './client'

/* ── Authentication ──────────────────────────────────────────────────── */

export const auth = {
  login: (credentials) =>
    api.post('/auth/login/', credentials, { skipAuth: true }).then((r) => r.data),

  register: (payload) =>
    api
      .post(
        '/auth/register/',
        { ...payload, password_confirm: payload.password_confirm ?? payload.password },
        { skipAuth: true },
      )
      .then((r) => r.data),

  /* Revokes the refresh token server-side. The previous app had no logout
   * endpoint, so signing out only deleted the local copy and left the refresh
   * token usable for its full seven days. */
  logout: (refresh) => api.post('/auth/logout/', { refresh }).then((r) => r.data),

  profile: () => api.get('/auth/profile/').then((r) => r.data),

  /* Records that the first-sign-in tutorial was closed, on the account. */
  tutorialSeen: () => api.post('/auth/tutorial/seen/').then((r) => r.data),
}

/* ── Archive ─────────────────────────────────────────────────────────── */

export const archive = {
  /* `preset` shows and filters each study's fields as that classification
   * method would assign them. Omitted, the stored labels are used. */
  list: ({
    page = 1, pageSize = 12, search = '', domain = '', technique = '', preset = '',
  } = {}) =>
    api
      .get('/research/', {
        params: {
          page,
          page_size: pageSize,
          ...(search ? { search } : {}),
          ...(domain ? { domain } : {}),
          ...(technique ? { technique } : {}),
          ...(preset ? { preset } : {}),
        },
      })
      .then((r) => r.data),

  get: (id) => api.get(`/research/${id}/`).then((r) => r.data),

  create: (payload) => api.post('/research/create/', payload).then((r) => r.data),

  /* Many studies in one request. Rows are independent server-side: a row
   * that is malformed or already archived is reported and skipped rather
   * than failing the batch, so the response is a per-row result list. */
  bulkCreate: (records) =>
    api.post('/research/bulk-create/', { records }).then((r) => r.data),

  update: (id, payload) =>
    api.patch(`/research/${id}/update/`, payload).then((r) => r.data),

  /* Moves the study to the recycle bin; it can be restored from there. */
  remove: (id) => api.delete(`/research/${id}/delete/`).then((r) => r.data),

  bin: ({ page = 1, pageSize = 12 } = {}) =>
    api.get('/research/bin/', { params: { page, page_size: pageSize } }).then((r) => r.data),

  restore: (id) => api.post(`/research/bin/${id}/restore/`).then((r) => r.data),

  purge: (id) => api.delete(`/research/bin/${id}/purge/`).then((r) => r.data),
}

/* ── Similarity ──────────────────────────────────────────────────────── */

export const similarity = {
  /* `preset` selects the scoring combination for this one comparison, using a
   * key from engineConfig().presets. Omitting it uses whatever
   * SIMILARITY_ENGINE in the backend's settings.py specifies.
   *
   * Whichever combination runs is recorded on the log row, so stored history
   * stays interpretable even though the choice now varies per request. */
  compare: ({ preset, ...payload }) =>
    api
      .post('/research/compare/', { ...payload, ...(preset ? { preset } : {}) })
      .then((r) => r.data),

  engineConfig: () => api.get('/research/engine/').then((r) => r.data),

  /* Research trend statistics: archive composition by domain and technique,
   * the cross-tab between them, and proposals measured against existing
   * coverage. Cached server-side, keyed on the archive's state.
   *
   * `preset` counts the fields as that classification method would assign
   * them, without changing the stored labels. Omitted, the stored labels are
   * counted. */
  trends: ({ terms = true, preset = '' } = {}) =>
    api
      .get('/research/trends/', {
        params: {
          ...(terms ? {} : { terms: 'false' }),
          ...(preset ? { preset } : {}),
        },
      })
      .then((r) => r.data),

  history: ({ page = 1, pageSize = 10 } = {}) =>
    api
      .get('/research/logs/', { params: { page, page_size: pageSize } })
      .then((r) => r.data),
}

/* ── Administration ──────────────────────────────────────────────────── */

export const admin = {
  users: ({ page = 1, pageSize = 25 } = {}) =>
    api
      .get('/auth/users/', { params: { page, page_size: pageSize } })
      .then((r) => r.data),

  createUser: (payload) =>
    api
      .post('/auth/users/create/', {
        ...payload,
        password_confirm: payload.password_confirm ?? payload.password,
      })
      .then((r) => r.data),

  updateUser: (id, payload) =>
    api.patch(`/auth/users/${id}/`, payload).then((r) => r.data),

  deleteUser: (id) => api.delete(`/auth/users/${id}/`).then((r) => r.data),

  /* Lifts a sign-in lockout before it expires. */
  unlockUser: (id) => api.post(`/auth/users/${id}/unlock/`).then((r) => r.data),

  /* Account changes: created, role changed, disabled, deleted, locked… */
  auditLogs: ({ page = 1, pageSize = 25, action = '' } = {}) =>
    api
      .get('/auth/audit-logs/', {
        params: { page, page_size: pageSize, ...(action ? { action } : {}) },
      })
      .then((r) => r.data),

  loginLogs: ({ page = 1, pageSize = 25, success } = {}) =>
    api
      .get('/auth/login-logs/', {
        params: {
          page,
          page_size: pageSize,
          ...(success === undefined ? {} : { success }),
        },
      })
      .then((r) => r.data),
}

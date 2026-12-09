/*
 * Fetch a paginated endpoint, with page state.
 *
 * Shared by the archive, account directory, history and security log so all four
 * handle loading, errors and paging identically -- and so none of them repeats the
 * `data.results || data` guesswork the previous frontend used, which silently
 * rendered page one as if it were the whole collection.
 */

import { useCallback, useEffect, useState } from 'react'

import { describeError } from '../api/client'

export function usePaginatedResource(fetcher, { pageSize = 12, deps = [] } = {}) {
  const [page, setPage] = useState(1)
  const [state, setState] = useState({
    items: [],
    count: 0,
    numPages: 1,
    extra: null,
    loading: true,
    error: '',
  })

  const load = useCallback(
    async (targetPage = page) => {
      setState((prev) => ({ ...prev, loading: true, error: '' }))
      try {
        const data = await fetcher({ page: targetPage, pageSize })
        setState({
          items: data.results ?? [],
          count: data.count ?? (data.results?.length ?? 0),
          numPages: data.num_pages ?? 1,
          // Endpoints such as the login log attach a whole-collection summary
          // alongside the page.
          extra: data.summary ?? null,
          loading: false,
          error: '',
        })
      } catch (caught) {
        setState((prev) => ({
          ...prev,
          loading: false,
          error: describeError(caught, 'Could not load this list.'),
        }))
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [page, pageSize, ...deps],
  )

  useEffect(() => {
    load(page)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page, ...deps])

  /* Clamp: deleting the only row on the last page would otherwise leave the
   * view on a page that no longer exists, showing an empty list. */
  const changePage = useCallback(
    (next) => setPage(Math.max(1, next)),
    [],
  )

  useEffect(() => {
    if (!state.loading && page > state.numPages && state.numPages >= 1) {
      setPage(state.numPages)
    }
  }, [state.loading, state.numPages, page])

  return { ...state, page, setPage: changePage, reload: load }
}

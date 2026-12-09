/*
 * Authentication state.
 *
 * Holds the session, exposes the role predicates the UI branches on, and listens
 * for the client's "session expired" signal so an unrecoverable 401 becomes a
 * clean sign-out with an explanation rather than a wall of failing requests.
 */

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from 'react'

import { onSessionExpired, readSession, writeSession } from '../api/client'
import { auth as authApi } from '../api/endpoints'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [session, setSession] = useState(readSession)
  const [expiryNotice, setExpiryNotice] = useState('')

  const persist = useCallback((next) => {
    writeSession(next)
    setSession(next)
  }, [])

  /* The client signals here when a refresh fails, i.e. the refresh token is
   * expired or revoked and the session genuinely cannot continue. */
  useEffect(
    () =>
      onSessionExpired(() => {
        setSession(null)
        setExpiryNotice('Your session expired. Please sign in again.')
      }),
    [],
  )

  /**
   * Re-read the account from the server and reconcile the cached copy.
   *
   * The role decides what the interface offers, and it was previously taken
   * from a localStorage snapshot written at sign-in and then trusted
   * indefinitely. An administrator promoting a student to faculty had no effect
   * on that person's browser until they signed out and back in -- and a demoted
   * account kept being shown controls it could no longer use. The server always
   * enforced correctly, so this was never a way in; it was a stale interface
   * offering actions destined to fail.
   */
  const revalidate = useCallback(async () => {
    if (!readSession()) return
    let fresh
    try {
      fresh = await authApi.profile()
    } catch {
      // A 401 is already handled by the client's refresh interceptor. Anything
      // else is transient, and the cached role is the best available answer.
      return
    }

    // A deactivated account cannot do anything, so end the session rather than
    // leaving someone in an interface whose every request will be rejected.
    if (fresh.is_active === false) {
      persist(null)
      setExpiryNotice('This account has been deactivated. Contact an administrator.')
      return
    }

    setSession((prev) => {
      if (!prev) return prev
      // Compare only what the interface branches on. Re-writing state on every
      // poll would re-render the whole tree for nothing.
      if (
        prev.user?.role === fresh.role
        && prev.user?.is_active === fresh.is_active
        && prev.user?.tutorial_seen === fresh.tutorial_seen
      ) {
        return prev
      }
      const next = { ...prev, user: fresh }
      writeSession(next)
      return next
    })
  }, [persist])

  /*
   * Revalidate on load, and again whenever the tab regains focus -- which is
   * when a role changed in another window is most likely to have gone stale.
   */
  useEffect(() => {
    revalidate()
    const onVisible = () => {
      if (document.visibilityState === 'visible') revalidate()
    }
    document.addEventListener('visibilitychange', onVisible)
    window.addEventListener('focus', onVisible)
    return () => {
      document.removeEventListener('visibilitychange', onVisible)
      window.removeEventListener('focus', onVisible)
    }
  }, [revalidate])

  const login = useCallback(
    async (credentials) => {
      const data = await authApi.login(credentials)
      persist(data)
      setExpiryNotice('')
      return data
    },
    [persist],
  )

  const register = useCallback(
    async (payload) => {
      const data = await authApi.register(payload)
      persist(data)
      setExpiryNotice('')
      return data
    },
    [persist],
  )

  const logout = useCallback(async () => {
    const refresh = session?.tokens?.refresh
    /* Clear locally first, so the UI responds immediately and a network failure
     * cannot trap the user in a signed-in state. The server call is
     * best-effort revocation on top of that. */
    persist(null)
    setExpiryNotice('')
    if (refresh) {
      try {
        await authApi.logout(refresh)
      } catch {
        // Already-expired or already-revoked tokens are not worth reporting:
        // the user asked to sign out and they are signed out.
      }
    }
  }, [persist, session])

  /* Closing the first-sign-in tutorial records it on the account, so it does
   * not open again on any device. The local copy is updated at once so the
   * tutorial closes even if the request is slow or fails. */
  const markTutorialSeen = useCallback(async () => {
    setSession((prev) => {
      if (!prev?.user || prev.user.tutorial_seen) return prev
      const next = { ...prev, user: { ...prev.user, tutorial_seen: true } }
      writeSession(next)
      return next
    })
    try {
      await authApi.tutorialSeen()
    } catch {
      // Not worth interrupting the user; it will simply show again next time.
    }
  }, [])

  const value = useMemo(() => {
    const user = session?.user ?? null
    const role = user?.role ?? null
    return {
      session,
      user,
      role,
      isAuthenticated: Boolean(session),
      canManageArchive: role === 'faculty' || role === 'admin',
      isAdmin: role === 'admin',
      expiryNotice,
      dismissExpiryNotice: () => setExpiryNotice(''),
      login,
      register,
      logout,
      revalidate,
      markTutorialSeen,
    }
  }, [session, expiryNotice, login, register, logout, revalidate, markTutorialSeen])

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const context = useContext(AuthContext)
  if (!context) {
    throw new Error('useAuth must be used inside an AuthProvider.')
  }
  return context
}

/**
 * Initials for an avatar.
 *
 * The previous code did `user.username[0].toUpperCase()`, which threw on an
 * empty display name and blanked the entire application shell (audit E4).
 */
export function initialsOf(name, email) {
  const source = (name || '').trim() || (email || '').trim()
  if (!source) return '?'

  const words = source.split(/\s+/).filter(Boolean)
  if (words.length >= 2) {
    return (words[0][0] + words[words.length - 1][0]).toUpperCase()
  }
  return source.slice(0, 2).toUpperCase()
}

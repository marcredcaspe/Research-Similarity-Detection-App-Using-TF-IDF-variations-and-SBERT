/*
 * Routing and top-level composition.
 *
 * Replaces the previous single 92-line file in which every screen was a
 * one-line expression component and navigation was a `useState` tab index.
 * Real routes mean linkable pages, a working back button, and a reload that
 * keeps the user where they were.
 */

import { Component } from 'react'
import {
  Navigate,
  Route,
  BrowserRouter as Router,
  Routes,
  useLocation,
} from 'react-router-dom'

import { AppShell, RouteError } from './components/AppShell'
import { AuthProvider, useAuth } from './context/AuthContext'
import { AccountsPage } from './pages/AccountsPage'
import { AddResearchPage } from './pages/AddResearchPage'
import { AnalysePage } from './pages/AnalysePage'
import { ArchivePage } from './pages/ArchivePage'
import { AuthPage } from './pages/AuthPage'
import { EditResearchPage } from './pages/EditResearchPage'
import { HistoryPage } from './pages/HistoryPage'
import { HomePage } from './pages/HomePage'
import { RecycleBinPage } from './pages/RecycleBinPage'
import { SecurityPage } from './pages/SecurityPage'

/**
 * Error boundary.
 *
 * The previous app had none, so one render error blanked the entire page with no
 * message and no way to recover -- the `username[0]` crash on an empty display
 * name did exactly that.
 */
class ErrorBoundary extends Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }

  static getDerivedStateFromError(error) {
    return { error }
  }

  componentDidCatch(error, info) {
    // Kept in the console so the component stack is available when debugging.
    console.error('Unhandled render error:', error, info)
  }

  render() {
    if (this.state.error) {
      return (
        <RouteError
          error={this.state.error}
          onReset={() => this.setState({ error: null })}
        />
      )
    }
    return this.props.children
  }
}

/** Gate that redirects unauthenticated visitors to the sign-in screen. */
function RequireAuth({ children }) {
  const { isAuthenticated } = useAuth()
  const location = useLocation()

  if (!isAuthenticated) {
    /* `replace` keeps the protected URL out of history, so the back button does
     * not bounce the user between a page they cannot see and the login form. */
    return <Navigate to="/sign-in" replace state={{ from: location.pathname }} />
  }
  return children
}

/** Gate for role-restricted routes. */
function RequireRole({ allow, children }) {
  const { role } = useAuth()
  if (!allow.includes(role)) {
    return <Navigate to="/home" replace />
  }
  return children
}

function SignInRoute() {
  const { isAuthenticated } = useAuth()
  const location = useLocation()

  if (isAuthenticated) {
    return <Navigate to={location.state?.from || '/home'} replace />
  }
  return <AuthPage />
}

export default function App() {
  return (
    <ErrorBoundary>
      <Router>
        <AuthProvider>
          <Routes>
            <Route path="/sign-in" element={<SignInRoute />} />

            <Route
              element={
                <RequireAuth>
                  <AppShell />
                </RequireAuth>
              }
            >
              <Route path="/home" element={<HomePage />} />
              <Route path="/analyse" element={<AnalysePage />} />
              <Route path="/archive" element={<ArchivePage />} />
              <Route path="/history" element={<HistoryPage />} />

              <Route
                path="/archive/new"
                element={
                  <RequireRole allow={['faculty', 'admin']}>
                    <AddResearchPage />
                  </RequireRole>
                }
              />
              <Route
                path="/archive/:id/edit"
                element={
                  <RequireRole allow={['faculty', 'admin']}>
                    <EditResearchPage />
                  </RequireRole>
                }
              />
              <Route
                path="/archive/bin"
                element={
                  <RequireRole allow={['faculty', 'admin']}>
                    <RecycleBinPage />
                  </RequireRole>
                }
              />
              <Route
                path="/accounts"
                element={
                  <RequireRole allow={['admin']}>
                    <AccountsPage />
                  </RequireRole>
                }
              />
              <Route
                path="/security"
                element={
                  <RequireRole allow={['admin']}>
                    <SecurityPage />
                  </RequireRole>
                }
              />
            </Route>

            {/* Anything unrecognised lands on the home screen. */}
            <Route path="*" element={<Navigate to="/home" replace />} />
          </Routes>
        </AuthProvider>
      </Router>
    </ErrorBoundary>
  )
}

/*
 * Application shell: a top navigation bar over an atmospheric background.
 *
 * Replaces the previous left sidebar. The bar floats over the page on a
 * translucent, blurred ground so the backdrop stays visible beneath it, which is
 * what gives the layout its depth.
 *
 * Navigation uses real routes, so pages are linkable, the browser back button
 * works, and a reload keeps the user where they were.
 */

import { useEffect, useRef, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'

import { initialsOf, useAuth } from '../context/AuthContext'
import { BrandMark } from './BrandMark'
import { Tutorial } from './Tutorial'
import { Icon } from './ui'

/* History is a primary destination, not an account setting: every signed-in
 * user has one and it is the second thing people look for after running a
 * comparison. Burying it in the avatar menu cost a click and hid it behind a
 * control that looks like it holds profile and sign-out. */
const PRIMARY_NAV = [
  { to: '/home', label: 'Home' },
  { to: '/analyse', label: 'Analyse' },
  { to: '/archive', label: 'Archive' },
  { to: '/history', label: 'My history' },
]

/* Each role's own features sit in the top bar beside the shared ones, so a
 * Faculty or Administrator account can see what it can do without opening the
 * avatar menu (asked for in the ISO evaluation). */
const ACCOUNT_NAV = [
  { to: '/archive/new', label: 'Add research', icon: 'add', requires: 'faculty' },
  { to: '/accounts', label: 'Accounts', icon: 'users', requires: 'admin' },
  { to: '/security', label: 'Security', icon: 'shield', requires: 'admin' },
]

/* Archive stays highlighted on its own sub-pages (editing a study, the recycle
 * bin), except Add research, which has its own link. */
function isNavActive(to, pathname) {
  if (to === '/archive') {
    return pathname.startsWith('/archive') && pathname !== '/archive/new'
  }
  return pathname === to || pathname.startsWith(`${to}/`)
}

export function AppShell() {
  const { user, role, canManageArchive, isAdmin, logout, markTutorialSeen } = useAuth()
  const location = useLocation()
  const [menuOpen, setMenuOpen] = useState(false)
  const [navOpen, setNavOpen] = useState(false)
  const [scrolled, setScrolled] = useState(false)
  // Opens by itself until the account has closed it once; the help button
  // reopens it at any time.
  const [tutorialOpen, setTutorialOpen] = useState(() => user?.tutorial_seen === false)
  const menuRef = useRef(null)

  const closeTutorial = () => {
    setTutorialOpen(false)
    markTutorialSeen()
  }

  /* Close both menus on navigation, or they stay open over the new page. */
  useEffect(() => {
    setMenuOpen(false)
    setNavOpen(false)
  }, [location.pathname])

  /* The bar gains a solid ground once the page scrolls under it; over the hero
   * it stays fully transparent so the glow reads. */
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  /* Dismiss the account menu on an outside click or Escape -- a menu that can
   * only be closed by re-clicking its trigger is a trap for keyboard users. */
  useEffect(() => {
    if (!menuOpen) return undefined
    const onPointer = (event) => {
      if (menuRef.current && !menuRef.current.contains(event.target)) {
        setMenuOpen(false)
      }
    }
    const onKey = (event) => {
      if (event.key === 'Escape') setMenuOpen(false)
    }
    document.addEventListener('mousedown', onPointer)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onPointer)
      document.removeEventListener('keydown', onKey)
    }
  }, [menuOpen])

  const accountItems = ACCOUNT_NAV.filter((item) => {
    if (item.requires === 'admin') return isAdmin
    if (item.requires === 'faculty') return canManageArchive
    return true
  })

  /* The home page supplies its own full-bleed hero, so the shell must not add
   * the standard top padding there. */
  const isImmersive = location.pathname === '/home'

  return (
    <div className="shell">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <div className="shell__backdrop" aria-hidden="true" />

      <header className={`topnav ${scrolled ? 'is-scrolled' : ''}`}>
        <div className="topnav__inner">
          <NavLink to="/home" className="topnav__brand">
            <BrandMark />
            <span className="topnav__brand-text">
              CCI<strong>Sense</strong>
            </span>
          </NavLink>

          <nav
            className={`topnav__links ${accountItems.length > 1 ? 'topnav__links--many' : ''}`}
            aria-label="Main navigation"
          >
            {[...PRIMARY_NAV, ...accountItems].map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={() => (isNavActive(item.to, location.pathname) ? 'is-active' : '')}
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="topnav__actions">
            <button
              type="button"
              className="topnav__help"
              onClick={() => setTutorialOpen(true)}
              aria-label="Show the tutorial"
              title="Show the tutorial"
            >
              <Icon name="help" size={19} />
            </button>
            <div className="topnav__account" ref={menuRef}>
              <button
                className="topnav__avatar"
                onClick={() => setMenuOpen((open) => !open)}
                aria-expanded={menuOpen}
                aria-haspopup="menu"
              >
                <span className="avatar" aria-hidden="true">
                  {initialsOf(user?.username, user?.email)}
                </span>
                <span className="sr-only">Account menu</span>
                <Icon name="chevron" size={13} />
              </button>

              {menuOpen && (
                <div className="menu" role="menu">
                  <div className="menu__identity">
                    <strong>{user?.username || user?.email}</strong>
                    <small>{user?.email}</small>
                    <span className="role-chip">
                      <span className="role-chip__dot" aria-hidden="true" />
                      {user?.role_label ?? user?.role}
                    </span>
                  </div>
                  <div className="menu__items">
                    <button
                      type="button"
                      role="menuitem"
                      className="menu__item-button"
                      onClick={() => {
                        setMenuOpen(false)
                        setTutorialOpen(true)
                      }}
                    >
                      <Icon name="help" size={15} />
                      Show the tutorial
                    </button>
                  </div>
                  <button className="menu__signout" onClick={logout} role="menuitem">
                    <Icon name="logout" size={15} />
                    Sign out
                  </button>
                </div>
              )}
            </div>

            <button
              className="topnav__burger"
              onClick={() => setNavOpen((open) => !open)}
              aria-expanded={navOpen}
              aria-controls="mobile-nav"
            >
              <Icon name={navOpen ? 'close' : 'menu'} size={20} />
              <span className="sr-only">
                {navOpen ? 'Close navigation' : 'Open navigation'}
              </span>
            </button>
          </div>
        </div>

        {navOpen && (
          <nav className="topnav__mobile" id="mobile-nav" aria-label="Main navigation">
            {[...PRIMARY_NAV, ...accountItems].map((item) => (
              <NavLink key={item.to} to={item.to}>
                {item.label}
              </NavLink>
            ))}
            <button onClick={() => setTutorialOpen(true)}>Show the tutorial</button>
            <button onClick={logout}>Sign out</button>
          </nav>
        )}
      </header>

      {tutorialOpen && <Tutorial role={role} onClose={closeTutorial} />}

      <main
        id="main-content"
        className={`shell__main ${isImmersive ? 'shell__main--immersive' : ''}`}
      >
        <Outlet />
      </main>

      <SiteFooter className="shell__footer" />
    </div>
  )
}

/** The one footer used on every page, signed in or not. */
export function SiteFooter({ className = '' }) {
  return (
    <footer className={className}>
      <p>&copy; {new Date().getFullYear()} CCISense | All Rights Reserved</p>
    </footer>
  )
}

/**
 * Standard page header for the inner pages.
 *
 * The home page does not use it; everything else does, so the eyebrow/title
 * treatment stays consistent without each page re-implementing it.
 */
export function PageHeader({ eyebrow, title, description, actions }) {
  return (
    <header className="page-header">
      <div>
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <h1>{title}</h1>
        {description && <p className="page-header__lede muted">{description}</p>}
      </div>
      {actions && <div className="page-header__actions">{actions}</div>}
    </header>
  )
}

/**
 * Fallback rendered by the error boundary in App.jsx.
 *
 * The previous app had no boundary at all, so a single render error -- the
 * `username[0]` crash on an empty display name, for instance -- blanked the whole
 * page with no explanation and no way to recover.
 */
export function RouteError({ error, onReset }) {
  return (
    <div className="route-error">
      <div className="route-error__icon">
        <Icon name="alert" size={24} />
      </div>
      <h2>Something broke while rendering this page</h2>
      <p className="muted">{error?.message || 'An unexpected error occurred.'}</p>
      <div className="route-error__actions">
        <button className="btn btn--primary btn--md" onClick={onReset}>
          <span>Try again</span>
        </button>
        <button
          className="btn btn--ghost btn--md"
          onClick={() => window.location.assign('/home')}
        >
          <span>Back to home</span>
        </button>
      </div>
    </div>
  )
}

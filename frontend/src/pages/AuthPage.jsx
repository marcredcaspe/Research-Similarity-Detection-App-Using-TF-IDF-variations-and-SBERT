/*
 * Sign-in and student registration.
 *
 * Matches the dark, atmospheric treatment of the rest of the app: a glowing
 * horizon behind a centred card, over the same backdrop the shell uses.
 *
 * There is no institution field. The system is exclusive to CCIS, so asking
 * every student to type the one answer it can have is a question with no
 * purpose -- and a field that can be got wrong.
 */

import { useState } from 'react'

import { useAuth } from '../context/AuthContext'
import { SiteFooter } from '../components/AppShell'
import { BrandMark } from '../components/BrandMark'
import { Button, Feedback, Field, PASSWORD_HINT, TextInput, useAsyncForm } from '../components/ui'

export function AuthPage() {
  const { login, register, expiryNotice, dismissExpiryNotice } = useAuth()
  const [mode, setMode] = useState('login')
  const form = useAsyncForm()

  const isLogin = mode === 'login'

  const submit = form.handle(
    (values) =>
      isLogin
        ? login({ email: values.email, password: values.password })
        : register({
            email: values.email,
            username: values.username,
            password: values.password,
          }),
    // No reset on success: the component unmounts once signed in, and resetting
    // a form that is going away only flashes empty fields.
    { resetOnSuccess: false },
  )

  const switchMode = () => {
    setMode(isLogin ? 'register' : 'login')
    form.reset()
    dismissExpiryNotice()
  }

  return (
    <main className="auth">
      <div className="auth__backdrop" aria-hidden="true" />
      <div className="auth__glow" aria-hidden="true" />

      <div className="auth__inner">
        <header className="auth__brand">
          <BrandMark className="brand-mark brand-mark--lg" />
          <p className="eyebrow">College of Computing &amp; Information Sciences</p>
          <h1>
            Research
            <br />
            Similarity Engine
          </h1>
        </header>

        <section className="auth__card">
          <div className="auth__card-head">
            <h2>{isLogin ? 'Sign in' : 'Create your account'}</h2>
          </div>

          <Feedback tone="warning" onDismiss={dismissExpiryNotice}>
            {expiryNotice}
          </Feedback>

          <form ref={form.formRef} onSubmit={submit} className="auth__form" noValidate>
            <Field
              label="Email address"
              htmlFor="auth-email"
              error={form.errors.email}
              required
            >
              <TextInput
                id="auth-email"
                name="email"
                type="email"
                autoComplete="email"
                placeholder="name@ccis.edu"
                required
                error={form.errors.email}
              />
            </Field>

            {!isLogin && (
              <Field
                label="Your name"
                htmlFor="auth-name"
                error={form.errors.username}
                required
              >
                <TextInput
                  id="auth-name"
                  name="username"
                  autoComplete="name"
                  placeholder="Juan Dela Cruz"
                  required
                  error={form.errors.username}
                />
              </Field>
            )}

            <Field
              label="Password"
              htmlFor="auth-password"
              error={form.errors.password}
              hint={isLogin ? undefined : PASSWORD_HINT}
              required
            >
              <TextInput
                id="auth-password"
                name="password"
                type="password"
                autoComplete={isLogin ? 'current-password' : 'new-password'}
                minLength={8}
                placeholder="********"
                required
                error={form.errors.password}
              />
            </Field>

            <Feedback tone="error">{form.error}</Feedback>

            <Button type="submit" loading={form.submitting} className="auth__submit">
              {isLogin ? 'Sign in' : 'Create account'}
            </Button>
          </form>

          <button className="auth__switch" onClick={switchMode}>
            {isLogin
              ? 'New student? Create an account'
              : 'Already have an account? Sign in'}
          </button>
        </section>
      </div>

      <SiteFooter className="auth__footer" />
    </main>
  )
}

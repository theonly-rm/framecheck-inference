"use client";

import { createContext, useContext, useEffect, useState, type FormEvent, type ReactNode } from "react";
import {
  createUserWithEmailAndPassword,
  GoogleAuthProvider,
  onAuthStateChanged,
  sendPasswordResetEmail,
  signInWithEmailAndPassword,
  signInWithPopup,
  signOut as firebaseSignOut,
  updateProfile,
  type User,
} from "firebase/auth";
import { LogIn, LogOut, Mail, ShieldCheck, X } from "lucide-react";
import { getFirebaseAuth, isFirebaseConfigured, missingFirebaseEnv } from "../../lib/firebase";

type AuthContextValue = {
  user: User | null;
  loading: boolean;
  configured: boolean;
  openAuth: () => void;
  closeAuth: () => void;
  signOut: () => Promise<void>;
};

const AuthContext = createContext<AuthContextValue | null>(null);

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider.");
  return ctx;
}

function userInitial(user: User | null) {
  if (!user) return "U";
  const source = user.displayName || user.email || "U";
  return source.trim().charAt(0).toUpperCase() || "U";
}

function formatFirebaseError(err: unknown): string {
  const code = typeof err === "object" && err !== null && "code" in err ? String((err as { code: unknown }).code) : "";
  switch (code) {
    case "auth/operation-not-allowed":
      return "Enable this sign-in method in Firebase Console → Authentication → Sign-in method.";
    case "auth/unauthorized-domain":
      return "Add this domain under Firebase Console → Authentication → Settings → Authorized domains.";
    case "auth/popup-closed-by-user":
      return "Google sign-in popup was closed before completing.";
    case "auth/popup-blocked":
      return "Your browser blocked the Google sign-in popup. Allow popups and try again.";
    case "auth/invalid-credential":
    case "auth/wrong-password":
    case "auth/user-not-found":
      return "Incorrect email or password.";
    case "auth/email-already-in-use":
      return "An account with this email already exists. Switch to Sign in.";
    case "auth/weak-password":
      return "Password must be at least 6 characters.";
    default:
      return err instanceof Error ? err.message : "Authentication failed.";
  }
}

function GoogleMark() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true">
      <path fill="#4285F4" d="M23.52 12.27c0-.82-.07-1.64-.22-2.43H12v4.6h6.46a5.53 5.53 0 0 1-2.4 3.63v3.02h3.88c2.27-2.09 3.58-5.17 3.58-8.82z" />
      <path fill="#34A853" d="M12 24c3.24 0 5.96-1.07 7.95-2.91l-3.88-3.02c-1.07.72-2.45 1.15-4.07 1.15-3.13 0-5.78-2.11-6.73-4.96H1.26v3.12A12 12 0 0 0 12 24z" />
      <path fill="#FBBC05" d="M5.27 14.26A7.21 7.21 0 0 1 4.89 12c0-.78.14-1.54.38-2.26V6.62H1.26A12 12 0 0 0 0 12c0 1.94.46 3.77 1.26 5.38l4.01-3.12z" />
      <path fill="#EA4335" d="M12 4.78c1.76 0 3.35.61 4.6 1.8l3.44-3.44C17.95 1.19 15.23 0 12 0A12 12 0 0 0 1.26 6.62l4.01 3.12C6.22 6.89 8.87 4.78 12 4.78z" />
    </svg>
  );
}

export function AccountChip() {
  const { user, loading, openAuth, signOut } = useAuth();

  if (loading) {
    return <span className="account-loading">Checking session…</span>;
  }

  if (!user) {
    return (
      <button type="button" className="auth-trigger" onClick={openAuth}>
        <LogIn size={14} />
        <span>Sign in</span>
      </button>
    );
  }

  return (
    <div className="account-chip">
      {user.photoURL ? (
        <img className="avatar-img" src={user.photoURL} alt={user.displayName ?? "Account avatar"} referrerPolicy="no-referrer" />
      ) : (
        <div className="avatar">{userInitial(user)}</div>
      )}
      <span className="account-name">{user.displayName || user.email}</span>
      <button type="button" className="ghost-btn compact" onClick={() => void signOut()} title="Sign out">
        <LogOut size={14} />
        <span className="btn-label-hide-xs">Sign out</span>
      </button>
    </div>
  );
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const [authOpen, setAuthOpen] = useState(false);
  const [mode, setMode] = useState<"signin" | "signup">("signin");

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  useEffect(() => {
    const auth = getFirebaseAuth();
    if (!auth) {
      setLoading(false);
      return;
    }
    const unsubscribe = onAuthStateChanged(auth, (nextUser) => {
      setUser(nextUser);
      setLoading(false);
    });
    return () => unsubscribe();
  }, []);

  useEffect(() => {
    if (!authOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setAuthOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [authOpen]);

  function openAuth() {
    setError("");
    setNotice("");
    setAuthOpen(true);
  }

  function closeAuth() {
    setAuthOpen(false);
    setError("");
    setNotice("");
  }

  async function signOut() {
    const auth = getFirebaseAuth();
    if (auth) await firebaseSignOut(auth);
    setUser(null);
  }

  async function handleGoogle() {
    const auth = getFirebaseAuth();
    if (!auth) return;
    setError("");
    setNotice("");
    setSubmitting(true);
    try {
      const provider = new GoogleAuthProvider();
      provider.setCustomParameters({ prompt: "select_account" });
      await signInWithPopup(auth, provider);
      closeAuth();
    } catch (err) {
      setError(formatFirebaseError(err));
    } finally {
      setSubmitting(false);
    }
  }

  async function handleEmailSubmit(event: FormEvent) {
    event.preventDefault();
    const auth = getFirebaseAuth();
    if (!auth) return;
    setError("");
    setNotice("");
    setSubmitting(true);
    try {
      if (mode === "signin") {
        await signInWithEmailAndPassword(auth, email.trim(), password);
      } else {
        const cred = await createUserWithEmailAndPassword(auth, email.trim(), password);
        const trimmedName = name.trim();
        if (trimmedName) {
          await updateProfile(cred.user, { displayName: trimmedName });
        }
      }
      setPassword("");
      closeAuth();
    } catch (err) {
      setError(formatFirebaseError(err));
    } finally {
      setSubmitting(false);
    }
  }

  async function handlePasswordReset() {
    const auth = getFirebaseAuth();
    if (!auth) return;
    const targetEmail = email.trim();
    if (!targetEmail) {
      setError("Enter your email address first to receive a password reset link.");
      return;
    }
    setError("");
    setNotice("");
    setSubmitting(true);
    try {
      await sendPasswordResetEmail(auth, targetEmail);
      setNotice(`Sent a password reset link to ${targetEmail}.`);
    } catch (err) {
      setError(formatFirebaseError(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <AuthContext.Provider value={{ user, loading, configured: isFirebaseConfigured, openAuth, closeAuth, signOut }}>
      {children}
      {authOpen && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="auth-modal-title" onClick={closeAuth}>
          <div className="auth-modal" onClick={(event) => event.stopPropagation()}>
            <div className="auth-modal-head">
              <div>
                <span className="auth-kicker">
                  <ShieldCheck size={14} /> Firebase Account
                </span>
                <h2 id="auth-modal-title">{mode === "signin" ? "Sign in to Framecheck" : "Create your account"}</h2>
              </div>
              <button type="button" className="icon-btn" onClick={closeAuth} aria-label="Close sign in dialog">
                <X size={18} />
              </button>
            </div>

            {!isFirebaseConfigured && (
              <div className="notice-banner warning">
                <div>
                  <strong>Authentication is not configured on this server</strong>
                  <p>Missing environment variables: <code>{missingFirebaseEnv.join(", ")}</code></p>
                </div>
              </div>
            )}

            <button
              type="button"
              className="google-btn"
              disabled={!isFirebaseConfigured || submitting}
              onClick={() => void handleGoogle()}
            >
              <GoogleMark /> Continue with Google
            </button>

            <div className="auth-divider"><span>or continue with email</span></div>

            <div className="auth-tabs" role="tablist" aria-label="Authentication mode">
              <button
                type="button"
                role="tab"
                aria-selected={mode === "signin"}
                className={mode === "signin" ? "active" : ""}
                onClick={() => { setMode("signin"); setError(""); setNotice(""); }}
              >
                Sign in
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "signup"}
                className={mode === "signup" ? "active" : ""}
                onClick={() => { setMode("signup"); setError(""); setNotice(""); }}
              >
                Create account
              </button>
            </div>

            <form className="auth-form" onSubmit={(event) => void handleEmailSubmit(event)}>
              {mode === "signup" && (
                <label className="field-stack">
                  <span>Full name (optional)</span>
                  <input
                    type="text"
                    placeholder="Rachit Mahajan"
                    value={name}
                    onChange={(event) => setName(event.target.value)}
                    autoComplete="name"
                    disabled={!isFirebaseConfigured || submitting}
                  />
                </label>
              )}
              <label className="field-stack">
                <span>Email address</span>
                <input
                  type="email"
                  placeholder="you@example.com"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  autoComplete="email"
                  required
                  disabled={!isFirebaseConfigured || submitting}
                />
              </label>
              <label className="field-stack">
                <span>Password</span>
                <input
                  type="password"
                  placeholder="At least 6 characters"
                  minLength={6}
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  autoComplete={mode === "signin" ? "current-password" : "new-password"}
                  required
                  disabled={!isFirebaseConfigured || submitting}
                />
              </label>

              {error && <div className="auth-feedback error">{error}</div>}
              {notice && <div className="auth-feedback success">{notice}</div>}

              <button type="submit" className="primary-btn" disabled={!isFirebaseConfigured || submitting}>
                <Mail size={15} />
                <span>{submitting ? "Working…" : mode === "signin" ? "Sign in with email" : "Create account"}</span>
              </button>
            </form>

            {mode === "signin" && isFirebaseConfigured && (
              <div className="auth-footer-links">
                <button type="button" className="text-link-btn" disabled={submitting} onClick={() => void handlePasswordReset()}>
                  Forgot password?
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </AuthContext.Provider>
  );
}

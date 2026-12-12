import { type FormEvent, useState } from "react";
import { ApiError } from "../api";

export function Login({ onSignIn }: { onSignIn: (key: string) => Promise<void> }) {
  const [key, setKey] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await onSignIn(key.trim());
    } catch (e) {
      setError(
        e instanceof ApiError && e.status === 401
          ? "That API key was not accepted. Check it and try again."
          : "The MarginPilot API did not respond. Check that it is running on port 8000.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="login">
      <h1 className="wordmark wordmark--large">MarginPilot</h1>
      <p className="login-lede">
        Answers on prices, margin and demand from your sales data. Every number is traced to the tool that
        produced it, and reports wait for an approver before they go out.
      </p>
      <form className="login-form" onSubmit={submit}>
        <label htmlFor="api-key">API key</label>
        <input
          id="api-key"
          type="password"
          autoComplete="off"
          value={key}
          onChange={(e) => setKey(e.target.value)}
          autoFocus
        />
        <button className="button button--primary" disabled={!key.trim() || busy}>
          Sign in
        </button>
        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}
      </form>
    </main>
  );
}

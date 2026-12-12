import { useEffect, useMemo, useState } from "react";
import { client } from "./api";
import { Conversation } from "./components/Conversation";
import { Login } from "./components/Login";
import type { Me } from "./types";

const KEY_STORAGE = "marginpilot.key"; // session storage: the key is forgotten when the tab closes

export function App() {
  const [session, setSession] = useState<{ key: string; me: Me } | null>(null);
  const [restoring, setRestoring] = useState(() => sessionStorage.getItem(KEY_STORAGE) !== null);

  useEffect(() => {
    const key = sessionStorage.getItem(KEY_STORAGE);
    if (!key) return;
    client(key)
      .me()
      .then((me) => setSession({ key, me }))
      .catch(() => sessionStorage.removeItem(KEY_STORAGE))
      .finally(() => setRestoring(false));
  }, []);

  const api = useMemo(() => (session ? client(session.key) : null), [session]);

  async function signIn(key: string) {
    const me = await client(key).me();
    sessionStorage.setItem(KEY_STORAGE, key);
    setSession({ key, me });
  }

  function signOut() {
    sessionStorage.removeItem(KEY_STORAGE);
    setSession(null);
  }

  if (restoring) return null;
  if (!session || !api) return <Login onSignIn={signIn} />;
  return <Conversation api={api} me={session.me} onSignOut={signOut} />;
}

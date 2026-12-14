import { useEffect, useMemo, useState } from "react";
import { type Credentials, client, localUsers } from "./api";
import { Conversation } from "./components/Conversation";
import { Login } from "./components/Login";
import type { Me } from "./types";

const KEY_STORAGE = "marginpilot.key"; // session storage: the key is forgotten when the tab closes
const LOCAL_USER_STORAGE = "marginpilot.localUser";

interface Session {
  credentials: Credentials;
  me: Me;
}

export function App() {
  const [session, setSession] = useState<Session | null>(null);
  const [users, setUsers] = useState<Me[] | null>(null); // set when the API allows local sign-in
  const [restoring, setRestoring] = useState(true);

  useEffect(() => {
    void (async () => {
      const key = sessionStorage.getItem(KEY_STORAGE);
      if (key) {
        try {
          setSession({ credentials: { key }, me: await client({ key }).me() });
          return;
        } catch {
          sessionStorage.removeItem(KEY_STORAGE);
        }
      }
      const available = await localUsers().catch(() => null);
      if (available?.length) {
        const saved = available.find((u) => u.user === localStorage.getItem(LOCAL_USER_STORAGE));
        const user = saved ?? available.find((u) => u.role === "analyst") ?? available[0];
        setUsers(available);
        setSession({ credentials: { localUser: user.user }, me: user });
      }
    })().finally(() => setRestoring(false));
  }, []);

  const api = useMemo(() => (session ? client(session.credentials) : null), [session]);

  async function signIn(key: string) {
    const me = await client({ key }).me();
    sessionStorage.setItem(KEY_STORAGE, key);
    setSession({ credentials: { key }, me });
  }

  function signOut() {
    sessionStorage.removeItem(KEY_STORAGE);
    setSession(null);
  }

  function switchUser(name: string) {
    const user = users?.find((u) => u.user === name);
    if (!user) return;
    localStorage.setItem(LOCAL_USER_STORAGE, name);
    setSession({ credentials: { localUser: name }, me: user });
  }

  if (restoring) return null;
  if (!session || !api) return <Login onSignIn={signIn} />;
  return (
    <Conversation
      key={session.me.user} // a different user starts from their own conversation
      api={api}
      me={session.me}
      users={users}
      onSwitchUser={switchUser}
      onSignOut={signOut}
    />
  );
}

"""Authentication. Each API key maps to a user and a role; the role is never taken from request bodies.

Local sign-in (LOCAL_SIGN_IN=true) is for running on your own machine: a request may name one of the
configured users in the X-Local-User header instead of sending a key. Anyone who can reach the API could then
act as any configured user, so never enable it on a shared or public deployment.
"""

import secrets
from collections.abc import Callable, Mapping

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from marginpilot.config import ApiUser

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
local_user_header = APIKeyHeader(name="X-Local-User", auto_error=False)


def make_authenticator(keys: Mapping[str, ApiUser], local_sign_in: bool = False) -> Callable[..., ApiUser]:
    users = {user.user: user for user in keys.values()}

    def authenticate(
        key: str | None = Security(api_key_header), local_user: str | None = Security(local_user_header)
    ) -> ApiUser:
        if key:
            for known, user in keys.items():
                if secrets.compare_digest(key.encode(), known.encode()):
                    return user
        if local_sign_in and local_user in users:
            return users[local_user]
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key.")

    return authenticate

"""API-key authentication. Each key maps to a user and a role; the role is never taken from request bodies."""

import secrets
from collections.abc import Callable, Mapping

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from marginpilot.config import ApiUser

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def make_authenticator(keys: Mapping[str, ApiUser]) -> Callable[..., ApiUser]:
    def authenticate(key: str | None = Security(api_key_header)) -> ApiUser:
        if key:
            for known, user in keys.items():
                if secrets.compare_digest(key.encode(), known.encode()):
                    return user
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key.")

    return authenticate

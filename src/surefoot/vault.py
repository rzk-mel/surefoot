"""Keep logins encrypted.

The key lies in the keychain of the system: Keychain on macOS, the Credential
Manager on Windows, the Secret Service on Linux. Where there is none, such as
on a server, it is made from the password in SUREFOOT_LOGIN_KEY.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
from functools import lru_cache
from typing import Any

from .errors import SurefootError
from .settings import settings

PASSWORD = "SUREFOOT_LOGIN_KEY"  # noqa: S105  the name of the variable, not a password
_SERVICE, _NAME = "surefoot", "login-key"
_AGAIN = "Delete the file and log in again."


def _packages() -> tuple[Any, Any]:
    try:
        import keyring
        from cryptography.fernet import Fernet
    except ImportError:
        raise SurefootError(
            "Logins are stored encrypted. Install what that needs: pip install keyring cryptography"
        ) from None
    return keyring, Fernet


@lru_cache(maxsize=256)
def _from_password(password: str, salt: str) -> bytes:
    made = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**15, r=8, p=1, maxmem=2**26, dklen=32)
    return base64.urlsafe_b64encode(made)


@lru_cache(maxsize=1)
def _from_keychain(service: str, make: bool) -> bytes:
    keyring, fernet = _packages()
    try:
        key = keyring.get_password(service, _NAME)
        if not key and make:
            keyring.set_password(service, _NAME, fernet.generate_key().decode())
            key = keyring.get_password(service, _NAME)
    except keyring.errors.KeyringError as error:
        raise SurefootError(
            f"The keychain of this computer cannot be used ({type(error).__name__}: {error}). "
            f"Set a password of your own in the environment variable {PASSWORD} instead."
        ) from None
    if not key:
        raise SurefootError(f"The key for the stored logins is not in the keychain any more. {_AGAIN}")
    return str(key).encode()


def seal(text: str) -> str:
    """Encrypt. Also used before a login, to find out early whether it can be stored."""
    _, fernet = _packages()
    if password := os.environ.get(PASSWORD):
        salt = secrets.token_hex(16)
        about = {"by": "password", "salt": salt}
        key = _from_password(password, salt)
    elif settings().database:
        raise SurefootError(f"Other computers cannot use the keychain of this one. Set the same {PASSWORD} on all.")
    else:
        about, key = {"by": "keychain"}, _from_keychain(_SERVICE, True)
    return json.dumps({**about, "logins": fernet(key).encrypt(text.encode()).decode()})


def unseal(kept: dict[str, Any]) -> str:
    _, fernet = _packages()
    if kept["by"] == "password":
        password = os.environ.get(PASSWORD)
        if not password:
            raise SurefootError(f"The logins were stored with a password. Set {PASSWORD} to it.")
        key = _from_password(password, kept["salt"])
    else:
        key = _from_keychain(_SERVICE, False)
    from cryptography.fernet import InvalidToken

    try:
        return str(fernet(key).decrypt(kept["logins"].encode()).decode())
    except InvalidToken:
        raise SurefootError(f"The stored logins cannot be opened with this key. {_AGAIN}") from None

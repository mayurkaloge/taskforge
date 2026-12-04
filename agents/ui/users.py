from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import jwt
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "users.yaml"
ROLES = ("user", "builder", "admin")
PERMISSIONS = ("tools", "packs")
ADMIN_HAS = ("tools",)
PACK = "pack:"
MODES = ("dev", "oidc")
SESSION_COOKIE = "studio_session"
SIGNIN_COOKIE = "studio_signin"
SESSION_SECONDS = 8 * 3600
ALGORITHMS = ["RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512"]


class SignInError(Exception):
    """Why a sign-in was refused, in words a person can act on. Never holds a token."""


@dataclass(frozen=True)
class User:
    id: str
    name: str
    role: str
    packs: tuple[str, ...] = ()
    groups: tuple[str, ...] | None = None
    email: str = ""
    permissions: tuple[str, ...] = ()

    def can(self, need: str) -> bool:
        """Whether they may do what takes ``need``: a role (theirs or one before it) or a permission."""
        if need in PERMISSIONS:
            return (self.role == "admin" and need in ADMIN_HAS) or need in self.permissions
        return ROLES.index(self.role) >= ROLES.index(need)

    def owns(self, pack: str) -> bool:
        return pack in self.packs

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "role": self.role, "packs": list(self.packs), "email": self.email,
                "permissions": [p for p in PERMISSIONS if self.can(p)]}

    def identity(self) -> dict[str, Any]:
        """What a tool source that applies the user's own permissions is told (servers.yaml: user: true)."""
        return {"id": self.id, "name": self.name, "groups": None if self.groups is None else list(self.groups)}

    def session(self) -> dict[str, Any]:
        return {"uid": self.id, "name": self.name, "role": self.role, "packs": list(self.packs), "email": self.email,
                "groups": None if self.groups is None else list(self.groups), "permissions": list(self.permissions)}

    @classmethod
    def from_session(cls, payload: dict[str, Any]) -> User | None:
        if payload.get("role") not in ROLES or not payload.get("uid"):
            return None
        groups = payload.get("groups")
        return cls(str(payload["uid"]), str(payload.get("name") or payload["uid"]), payload["role"],
                   tuple(payload.get("packs") or ()), None if groups is None else tuple(groups), str(payload.get("email") or ""),
                   tuple(p for p in payload.get("permissions") or () if p in PERMISSIONS))


@dataclass
class UsersConfig:
    mode: str = "dev"
    roles: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dev_users: tuple[User, ...] = ()
    permissions: dict[str, tuple[str, ...]] = field(default_factory=dict)


def load_config(path: str | Path | None = None) -> UsersConfig:
    """users.yaml, checked; STUDIO_AUTH in the environment overrides its mode."""
    from agents.runtime import DefinitionError

    path = Path(path or DEFAULT_CONFIG)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    raw = raw or {}
    mode = (os.environ.get("STUDIO_AUTH", "").strip() or raw.get("mode") or "dev").lower()
    if mode not in MODES:
        raise DefinitionError(f"{path.name}: mode is {mode!r}; it is one of {list(MODES)}")
    roles = {}
    for role, names in (raw.get("roles") or {}).items():
        if role not in ROLES:
            raise DefinitionError(f"{path.name}: roles: {role!r} is not one of {list(ROLES)}")
        roles[role] = tuple(str(n).lstrip("/") for n in (names or []))
    permissions = {}
    for perm, names in (raw.get("permissions") or {}).items():
        if perm not in PERMISSIONS:
            raise DefinitionError(f"{path.name}: permissions: {perm!r} is not one of {list(PERMISSIONS)}")
        permissions[perm] = tuple(str(n).lstrip("/") for n in (names or []))
    users = []
    for n, entry in enumerate(raw.get("dev_users") or [], 1):
        entry = dict(entry or {})
        if not entry.get("id") or entry.get("role") not in ROLES:
            raise DefinitionError(f"{path.name}: dev user {n} needs an id and a role, one of {list(ROLES)}")
        groups, perms = entry.get("groups"), tuple(entry.get("permissions") or ())
        if bad := [p for p in perms if p not in PERMISSIONS]:
            raise DefinitionError(f"{path.name}: dev user {n}: {bad} are not among the permissions {list(PERMISSIONS)}")
        users.append(User(f"dev:{entry['id']}", str(entry.get("name") or entry["id"]), entry["role"], tuple(entry.get("packs") or ()),
                          None if groups is None else tuple(str(g) for g in groups), permissions=perms))
    if mode == "dev" and not users:
        users.append(User("dev:local", "Local", "admin"))
    return UsersConfig(mode, roles, tuple(users), permissions)


def from_claims(claims: dict[str, Any], config: UsersConfig, client_id: str) -> User:
    """The person a verified ID token names, with the role and packs its roles and groups give them."""
    groups = tuple(str(g).lstrip("/") for g in claims.get("groups") or [])
    names = {*(claims.get("realm_access") or {}).get("roles", []), *((claims.get("resource_access") or {}).get(client_id) or {}).get("roles", []),
             *groups}
    packs = tuple(sorted(n[len(PACK):] for n in names if n.startswith(PACK) and len(n) > len(PACK)))
    role = next((r for r in reversed(ROLES) if names & set(config.roles.get(r, ()))), None)
    if role is None and packs:
        role = "user"
    if role is None:
        raise SignInError("your account has none of the roles this Studio is used with; ask its administrator for one")
    sub = str(claims.get("sub") or "")
    if not sub:
        raise SignInError("the provider's token names no subject")
    email = str(claims.get("email") or "")
    perms = tuple(p for p in PERMISSIONS if names & set(config.permissions.get(p, ())))
    return User(f"oidc:{sub}", str(claims.get("name") or claims.get("preferred_username") or email or sub), role, packs, groups, email, perms)


TOKEN_PREFIX = "stk_"
TOKEN_ROLES = ("user", "builder")


def new_token() -> tuple[str, str]:
    """A fresh token and its hash: the token goes to the person once, the hash to the store."""
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    return token, token_hash(token)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()


def token_user(record: dict[str, Any]) -> User:
    """The caller a live token stands for."""
    return User(f"token:{record['id']}", str(record.get("name") or record["id"]), record["role"] if record.get("role") in TOKEN_ROLES else "user")


class Sessions:
    """Signed, expiring values in cookies. The key is STUDIO_SESSION_SECRET, or one made at start-up (sessions then
    end when the Studio restarts)."""

    def __init__(self, secret: str | None = None):
        self._key = (secret or os.environ.get("STUDIO_SESSION_SECRET", "").strip() or secrets.token_hex(32)).encode("utf-8")

    def sign(self, payload: dict[str, Any], seconds: int = SESSION_SECONDS) -> str:
        body = base64.urlsafe_b64encode(json.dumps({**payload, "exp": time.time() + seconds}).encode("utf-8")).decode().rstrip("=")
        return f"{body}.{hmac.new(self._key, body.encode(), hashlib.sha256).hexdigest()}"

    def read(self, value: str | None) -> dict[str, Any] | None:
        body, _, sig = (value or "").partition(".")
        if not body or not hmac.compare_digest(hmac.new(self._key, body.encode(), hashlib.sha256).hexdigest(), sig):
            return None
        try:
            payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        except ValueError:
            return None
        return payload if isinstance(payload, dict) and payload.get("exp", 0) > time.time() else None


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


class Oidc:
    """The authorization-code sign-in with PKCE, against any standard provider. ``internal_issuer`` is the provider's
    address as this server reaches it, when that differs from the one browsers use (a container network): the
    provider's own calls go there, and tokens are still checked against the public issuer. ``transport`` replaces the
    network (tests)."""

    def __init__(self, issuer: str, client_id: str, client_secret: str = "", redirect_uri: str = "", internal_issuer: str = "",
                 scopes: str = "openid profile email", transport: httpx.AsyncBaseTransport | None = None):
        self.issuer, self.internal = issuer.rstrip("/"), internal_issuer.rstrip("/")
        self.client_id, self._secret, self.redirect_uri, self.scopes = client_id, client_secret, redirect_uri, scopes
        self._transport = transport
        self._discovery: dict[str, Any] | None = None
        self._keys: dict[str, Any] = {}
        self._keys_at = 0.0

    @classmethod
    def from_env(cls) -> Oidc:
        env = lambda n: os.environ.get(n, "").strip()
        public = env("STUDIO_PUBLIC_URL").rstrip("/")
        return cls(env("OIDC_ISSUER"), env("OIDC_CLIENT_ID"), env("OIDC_CLIENT_SECRET"), f"{public}/auth/callback" if public else "",
                   env("OIDC_INTERNAL_ISSUER"), env("OIDC_SCOPES") or "openid profile email")

    def missing(self) -> list[str]:
        return [n for n, v in (("OIDC_ISSUER", self.issuer), ("OIDC_CLIENT_ID", self.client_id),
                               ("STUDIO_PUBLIC_URL", self.redirect_uri)) if not v]

    def _inside(self, url: str) -> str:
        return self.internal + url[len(self.issuer):] if self.internal and url.startswith(self.issuer) else url

    async def _get(self, url: str) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=10, transport=self._transport) as client:
            try:
                r = await client.get(self._inside(url))
            except httpx.HTTPError as e:
                raise SignInError(f"the sign-in provider can't be reached ({type(e).__name__})") from None
        if r.status_code >= 300:
            raise SignInError(f"the sign-in provider answered {r.status_code}")
        return r.json()

    async def discovery(self) -> dict[str, Any]:
        if self._discovery is None:
            doc = await self._get(f"{self.issuer}/.well-known/openid-configuration")
            if str(doc.get("issuer", "")).rstrip("/") != self.issuer:
                raise SignInError(f"the provider calls itself {doc.get('issuer')!r}, not {self.issuer!r}: check OIDC_ISSUER")
            self._discovery = doc
        return self._discovery

    async def _key(self, kid: str | None) -> Any:
        """The provider's public key for ``kid``; the keys are read again after an hour, or when one is unknown (rotated)."""
        if kid not in self._keys or time.time() - self._keys_at > 3600:
            keys = (await self._get((await self.discovery())["jwks_uri"])).get("keys") or []
            self._keys = {k.get("kid"): jwt.PyJWK(k).key for k in keys if k.get("use", "sig") == "sig" and k.get("kty") in ("RSA", "EC")}
            self._keys_at = time.time()
        if kid not in self._keys:
            raise SignInError("the token is signed with a key the provider does not publish")
        return self._keys[kid]

    async def begin(self) -> tuple[str, dict[str, str]]:
        """Where to send the browser, and what the callback must find (kept in a signed cookie)."""
        if missing := self.missing():
            raise SignInError(f"sign-in is not set up: set {missing} in .env")
        doc = await self.discovery()
        pending = {"state": secrets.token_urlsafe(24), "nonce": secrets.token_urlsafe(24), "verifier": secrets.token_urlsafe(48)}
        query = httpx.QueryParams({"response_type": "code", "client_id": self.client_id, "redirect_uri": self.redirect_uri,
                                   "scope": self.scopes, "state": pending["state"], "nonce": pending["nonce"],
                                   "code_challenge": _b64(hashlib.sha256(pending["verifier"].encode()).digest()),
                                   "code_challenge_method": "S256"})
        return f"{doc['authorization_endpoint']}?{query}", pending

    async def finish(self, code: str, state: str, pending: dict[str, Any] | None) -> dict[str, Any]:
        """Trade the code for tokens; the verified claims of the ID token."""
        if not pending or not state or not hmac.compare_digest(str(pending.get("state", "")), state):
            raise SignInError("this sign-in was not started here, or took too long; sign in again")
        doc = await self.discovery()
        form = {"grant_type": "authorization_code", "code": code, "redirect_uri": self.redirect_uri, "client_id": self.client_id,
                "code_verifier": pending["verifier"], **({"client_secret": self._secret} if self._secret else {})}
        async with httpx.AsyncClient(timeout=15, transport=self._transport) as client:
            try:
                r = await client.post(self._inside(doc["token_endpoint"]), data=form)
            except httpx.HTTPError as e:
                raise SignInError(f"the sign-in provider can't be reached ({type(e).__name__})") from None
        if r.status_code >= 300:
            try:
                why = r.json().get("error_description") or r.json().get("error")
            except ValueError:
                why = None
            raise SignInError(f"the provider refused the sign-in: {why or r.status_code}")
        id_token = r.json().get("id_token")
        if not id_token:
            raise SignInError("the provider returned no ID token: the client needs the openid scope")
        try:
            header = jwt.get_unverified_header(id_token)
            if header.get("alg") not in ALGORITHMS:
                raise SignInError(f"the token is signed with {header.get('alg')!r}, which is not accepted")
            claims = jwt.decode(id_token, await self._key(header.get("kid")), algorithms=ALGORITHMS, audience=self.client_id,
                                issuer=self.issuer, leeway=30, options={"require": ["exp", "iat", "sub"]})
        except jwt.PyJWTError as e:
            raise SignInError(f"the provider's token did not check out ({type(e).__name__})") from None
        if not hmac.compare_digest(str(claims.get("nonce", "")), str(pending.get("nonce", ""))):
            raise SignInError("the token was not issued for this sign-in; sign in again")
        return claims

    async def logout_url(self, back: str) -> str | None:
        """The provider's sign-out, so the next sign-in asks for the password again."""
        try:
            endpoint = (await self.discovery()).get("end_session_endpoint")
        except SignInError:
            return None
        return f"{endpoint}?{httpx.QueryParams({'client_id': self.client_id, 'post_logout_redirect_uri': back})}" if endpoint else None


class Auth:
    """The Studio's view of who is asking: the session cookie, or in dev mode the chosen (or first) dev user."""

    def __init__(self, config: UsersConfig | None = None, oidc: Oidc | None = None, sessions: Sessions | None = None):
        self.config = config or load_config()
        self.oidc = oidc if oidc is not None else (Oidc.from_env() if self.config.mode == "oidc" else None)
        self.sessions = sessions or Sessions()
        self.secure = bool(self.oidc and self.oidc.redirect_uri.startswith("https://"))

    @property
    def mode(self) -> str:
        return self.config.mode

    def user(self, cookies: dict[str, str]) -> User | None:
        payload = self.sessions.read(cookies.get(SESSION_COOKIE))
        user = User.from_session(payload) if payload else None
        if self.mode == "dev":
            dev = {u.id: u for u in self.config.dev_users}
            return dev.get(user.id) if user else self.config.dev_users[0]
        return user

    def dev_user(self, ident: str) -> User:
        if self.mode != "dev":
            raise PermissionError("users are chosen only in dev mode; here people sign in")
        for u in self.config.dev_users:
            if u.id in (ident, f"dev:{ident}"):
                return u
        raise ValueError(f"no dev user {ident!r} in users.yaml")

    def cookie(self, user: User) -> dict[str, Any]:
        return {"key": SESSION_COOKIE, "value": self.sessions.sign(user.session()), "httponly": True, "samesite": "lax",
                "secure": self.secure, "max_age": SESSION_SECONDS, "path": "/"}

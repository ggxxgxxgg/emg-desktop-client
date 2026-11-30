"""Authenticated HTTP client for the EMG Data Management Platform.

The client keeps the refresh token in the operating system keyring and handles
expired access tokens in one place.  It is deliberately synchronous so upload
workers can use it without introducing an event loop into the acquisition GUI.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any, Protocol

import httpx


class CredentialStore(Protocol):
    def get_password(self, service: str, username: str) -> str | None: ...

    def set_password(self, service: str, username: str, password: str) -> None: ...

    def delete_password(self, service: str, username: str) -> None: ...


class ApiError(RuntimeError):
    """An RFC 7807 or HTTP error returned by the platform."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str | None = None,
        trace_id: str | None = None,
        retry_after: float | None = None,
        payload: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.trace_id = trace_id
        self.retry_after = retry_after
        self.payload = payload


@dataclass(frozen=True, slots=True)
class AuthTokens:
    access_token: str
    refresh_token: str
    token_type: str = "Bearer"
    expires_in: int = 0

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> AuthTokens:
        access = str(payload.get("access_token") or payload.get("accessToken") or "")
        refresh = str(payload.get("refresh_token") or payload.get("refreshToken") or "")
        if not access or not refresh:
            raise ValueError("auth response must include access_token and refresh_token")
        return cls(
            access_token=access,
            refresh_token=refresh,
            token_type=str(payload.get("token_type") or payload.get("tokenType") or "Bearer"),
            expires_in=int(payload.get("expires_in") or payload.get("expiresIn") or 0),
        )


class KeyringCredentialStore:
    def __init__(self, module: Any) -> None:
        self._module = module
        self._fallback: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        try:
            value = self._module.get_password(service, username)
        except Exception:
            value = None
        return value if value is not None else self._fallback.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self._fallback[(service, username)] = password
        try:
            self._module.set_password(service, username, password)
        except Exception:
            return

    def delete_password(self, service: str, username: str) -> None:
        self._fallback.pop((service, username), None)
        try:
            self._module.delete_password(service, username)
        except Exception:  # keyring backends vary in their missing-entry error
            return


def _default_credentials() -> CredentialStore:
    import keyring

    return KeyringCredentialStore(keyring)


class AuthClient:
    """Lazy platform API client with single-flight refresh and device identity headers.

    Local collection must not depend on usable proxy/TLS configuration. Construct
    HTTP resources only for a cloud operation and preserve HTTPX's environment
    policy; invalid configuration never silently switches to direct networking.
    """

    def __init__(
        self,
        base_url: str,
        *,
        device_label: str = "emg-desktop-client",
        credentials: CredentialStore | None = None,
        credential_service: str = "emg-desktop-client",
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        normalized = base_url.rstrip("/")
        self.base_url = normalized if normalized.endswith("/api/v1") else f"{normalized}/api/v1"
        self.device_label = device_label.strip() or "emg-desktop-client"
        self.credentials = credentials or _default_credentials()
        self.credential_service = credential_service
        self._http = http_client
        self._transport = transport
        self._http_lock = threading.Lock()
        self._closed = False
        self._tokens: AuthTokens | None = None
        self._token_version = 0
        self._refresh_lock = threading.Condition(threading.RLock())
        self._refreshing = False

    def _get_http(self) -> httpx.Client:
        with self._http_lock:
            if self._closed:
                raise ApiError(0, "平台网络客户端已关闭", code="CLIENT_CLOSED")
            if self._http is None:
                try:
                    self._http = httpx.Client(transport=self._transport, timeout=30.0)
                except (ValueError, ImportError, OSError):
                    # Exception text may contain proxy credentials. Show an actionable
                    # configuration error without exposing URLs or bypassing the proxy.
                    raise ApiError(
                        0, "平台网络客户端初始化失败：请检查代理地址格式、代理依赖或证书设置。"
                           "本地采集仍可使用。",
                        code="NETWORK_CONFIGURATION_INVALID",
                    ) from None
            return self._http

    @property
    def tokens(self) -> AuthTokens | None:
        with self._refresh_lock:
            return self._tokens

    @property
    def access_token(self) -> str | None:
        tokens = self.tokens
        return tokens.access_token if tokens else None

    def _persist(self, tokens: AuthTokens) -> None:
        encoded = json.dumps(
            {"access_token": tokens.access_token, "refresh_token": tokens.refresh_token,
             "token_type": tokens.token_type, "expires_in": tokens.expires_in},
            separators=(",", ":"),
        )
        self.credentials.set_password(self.credential_service, self.device_label, encoded)

    def _load(self) -> AuthTokens | None:
        value = self.credentials.get_password(self.credential_service, self.device_label)
        if not value:
            return None
        try:
            return AuthTokens.from_payload(json.loads(value))
        except (ValueError, TypeError, json.JSONDecodeError):
            self.credentials.delete_password(self.credential_service, self.device_label)
            return None

    def login(self, username: str, password: str) -> AuthTokens:
        response = self._get_http().request(
            "POST", self._url("/auth/login"), json={"username": username, "password": password},
            headers={"X-Device-Label": self.device_label},
        )
        payload = self._decode(response)
        tokens = AuthTokens.from_payload(payload)
        with self._refresh_lock:
            self._tokens = tokens
            self._token_version += 1
            self._persist(tokens)
            self._refresh_lock.notify_all()
        return tokens

    def load_saved_session(self) -> AuthTokens | None:
        with self._refresh_lock:
            observed_version = self._token_version
        tokens = self._load()
        with self._refresh_lock:
            # A slow keyring read must not replace a newer login or logout.
            if self._token_version != observed_version:
                return self._tokens
            self._tokens = tokens
            if tokens:
                self._token_version += 1
        return tokens

    def logout(self) -> None:
        tokens = self.tokens
        if tokens:
            try:
                self.request("POST", "/auth/logout", json={"refresh_token": tokens.refresh_token},
                             retry_auth=False)
            except ApiError:
                pass
        with self._refresh_lock:
            self._tokens = None
            self._token_version += 1
            self.credentials.delete_password(self.credential_service, self.device_label)
            self._refresh_lock.notify_all()

    def list_devices(self) -> list[dict[str, Any]]:
        payload = self.request("GET", "/users/me/devices").json()
        return payload if isinstance(payload, list) else list(payload.get("items", []))

    def revoke_device(self, token_id: int | str) -> None:
        self.request("DELETE", f"/users/me/devices/{token_id}")

    def close(self) -> None:
        with self._http_lock:
            if self._closed:
                return
            self._closed = True
            if self._http is not None:
                self._http.close()
            elif self._transport is not None:
                self._transport.close()

    def refresh(self, *, observed_version: int | None = None) -> AuthTokens:
        with self._refresh_lock:
            if (
                observed_version is not None
                and self._token_version != observed_version
                and self._tokens
            ):
                return self._tokens
            while self._refreshing:
                self._refresh_lock.wait()
                if self._tokens and (
                    observed_version is None or self._token_version != observed_version
                ):
                    return self._tokens
            current = self._tokens or self._load()
            if current is None:
                raise ApiError(401, "No saved refresh token", code="TOKEN_MISSING")
            self._refreshing = True
        try:
            response = self._get_http().request(
                "POST", self._url("/auth/refresh"),
                json={"refresh_token": current.refresh_token},
                headers={"X-Device-Label": self.device_label},
            )
            payload = self._decode(response)
            tokens = AuthTokens.from_payload(payload)
            with self._refresh_lock:
                self._tokens = tokens
                self._token_version += 1
                self._persist(tokens)
                return tokens
        finally:
            with self._refresh_lock:
                self._refreshing = False
                self._refresh_lock.notify_all()

    def request(
        self, method: str, path: str, *, retry_auth: bool = True, **kwargs: Any
    ) -> httpx.Response:
        observed = self._token_version
        response = self._request_once(method, path, **kwargs)
        if response.status_code == 401 and retry_auth:
            try:
                self.refresh(observed_version=observed)
            except ApiError as exc:
                raise self._error(response) from exc
            response = self._request_once(method, path, **kwargs)
        if response.status_code >= 400:
            raise self._error(response)
        return response

    def _request_once(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = dict(kwargs.pop("headers", {}) or {})
        headers["X-Device-Label"] = self.device_label
        tokens = self.tokens
        if tokens and tokens.access_token:
            # The platform returns lowercase `bearer` but its deployed filter expects
            # the canonical header spelling. Apply this on every request, including
            # saved sessions and refreshed tokens, without changing the stored token.
            scheme = "Bearer" if tokens.token_type.lower() == "bearer" else tokens.token_type
            headers.setdefault("Authorization", f"{scheme} {tokens.access_token}")
        return self._get_http().request(method, self._url(path), headers=headers, **kwargs)

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    @staticmethod
    def _decode(response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            raise AuthClient._error(response)
        try:
            payload = response.json()
        except ValueError as exc:
            raise ApiError(response.status_code, "Platform returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ApiError(response.status_code, "Platform returned a non-object JSON response")
        return payload

    @staticmethod
    def _error(response: httpx.Response) -> ApiError:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        payload = payload if isinstance(payload, dict) else {}
        retry_after = response.headers.get("Retry-After")
        try:
            retry_seconds = float(retry_after) if retry_after is not None else None
        except ValueError:
            retry_seconds = None
        message = str(
            payload.get("detail")
            or payload.get("message")
            or response.text
            or response.reason_phrase
        )
        return ApiError(
            response.status_code, message, code=payload.get("code"),
            trace_id=payload.get("traceId") or payload.get("trace_id"),
            retry_after=retry_seconds, payload=payload,
        )


PlatformAuthClient = AuthClient

__all__ = [
    "ApiError", "AuthClient", "AuthTokens", "CredentialStore", "KeyringCredentialStore",
    "PlatformAuthClient",
]

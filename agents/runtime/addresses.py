from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

IP = ipaddress.IPv4Address | ipaddress.IPv6Address
NAT64 = ipaddress.ip_network("64:ff9b::/96")


def is_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def resolve(host: str) -> set[IP]:
    """The addresses a host name resolves to now (an address: itself)."""
    if is_address(host):
        return {ipaddress.ip_address(host)}
    return {ipaddress.ip_address(str(a[4][0]).split("%")[0]) for a in socket.getaddrinfo(host, None)}


def _as_ipv4(a: IP) -> IP:
    """The IPv4 address an IPv6 one carries (::ffff:a.b.c.d, 6to4, NAT64), which is where it really goes."""
    if isinstance(a, ipaddress.IPv6Address):
        if a.ipv4_mapped is not None:
            return a.ipv4_mapped
        if a.sixtofour is not None:
            return a.sixtofour
        if a in NAT64:
            return ipaddress.IPv4Address(int(a) & 0xFFFFFFFF)
    return a


def forbidden(a: IP) -> bool:
    a = _as_ipv4(a)
    return a.is_loopback or a.is_link_local or a.is_unspecified


def check(url: str, strict: bool = False, resolver: Callable[[str], Iterable[IP]] | None = None) -> list[IP]:
    """The addresses ``url``'s host resolves to now, refused (ValueError) if any is forbidden. A name that doesn't
    resolve is let through with none (looking at it will say so) unless ``strict`` (about to connect)."""
    host = urlsplit(url).hostname or ""
    if re.fullmatch(r"(0x[0-9a-f]+|[0-9]+)(\.(0x[0-9a-f]+|[0-9]+))*", host.lower()) and not is_address(host):
        raise ValueError("that address is written in an unusual form (a number, hex or short dotted form); write it as a "
                         "plain dotted address or a name")
    try:
        found = set((resolver or resolve)(host))
    except (OSError, ValueError):
        if strict:
            raise ValueError(f"{host} does not resolve") from None
        return []
    if host.lower().rstrip(".") == "localhost" or any(forbidden(a) for a in found):
        raise ValueError("that address is on the Studio's own machine or a link-local address (such as a cloud's "
                         "metadata service): it can't be used here")
    return sorted(found, key=lambda a: (a.version, str(a)))


def pinned(url: str, resolver: Callable[[str], Iterable[IP]] | None = None) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Checked now, and where to connect so that it is the address checked: the url with its host replaced by that
    address, the ``Host`` header, and for https the name the certificate must carry."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    found = check(url, strict=True, resolver=resolver)
    if is_address(host) or not found:
        return url, {}, {}
    ip = found[0]
    netloc = (f"[{ip}]" if ip.version == 6 else str(ip)) + (f":{parts.port}" if parts.port else "")
    if "@" in parts.netloc:
        netloc = parts.netloc.rsplit("@", 1)[0] + "@" + netloc
    sni = {"sni_hostname": host} if parts.scheme == "https" else {}
    return urlunsplit(parts._replace(netloc=netloc)), {"Host": parts.netloc.rsplit("@", 1)[-1]}, sni


def _guarded(request: httpx.Request, resolver) -> httpx.Request:
    url, host, extensions = pinned(str(request.url), resolver)
    if url == str(request.url) and not host:
        request.extensions.update(extensions)
        return request
    headers = {**{k: v for k, v in request.headers.items() if k.lower() != "host"}, **host}
    return httpx.Request(request.method, url, headers=headers, content=request.content, extensions={**request.extensions, **extensions})


class GuardedTransport(httpx.AsyncBaseTransport):
    """Every request checked and pinned as above, then sent by ``inner``."""

    def __init__(self, inner: httpx.AsyncBaseTransport | None = None, resolver=None):
        self.inner, self.resolver = inner or httpx.AsyncHTTPTransport(), resolver

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            request = _guarded(request, self.resolver)
        except ValueError as e:
            raise httpx.ConnectError(f"refused: {e}", request=request) from None
        return await self.inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self.inner.aclose()


class GuardedSyncTransport(httpx.BaseTransport):
    def __init__(self, inner: httpx.BaseTransport | None = None, resolver=None):
        self.inner, self.resolver = inner or httpx.HTTPTransport(), resolver

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        try:
            request = _guarded(request, self.resolver)
        except ValueError as e:
            raise httpx.ConnectError(f"refused: {e}", request=request) from None
        return self.inner.handle_request(request)

    def close(self) -> None:
        self.inner.close()

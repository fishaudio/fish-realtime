"""httpx helpers: TCP keepalive (a dead upstream fails in about two minutes instead of a full read timeout) and
per-phase timeouts (connect and pool fail fast; only the read may be slow)."""

import socket

import httpx


def tcp_keepalive_socket_options() -> list:
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    if hasattr(socket, "TCP_KEEPIDLE"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60))
    elif hasattr(socket, "TCP_KEEPALIVE"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 60))
    if hasattr(socket, "TCP_KEEPINTVL"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10))
    if hasattr(socket, "TCP_KEEPCNT"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 6))
    return options


def keepalive_transport(limits: httpx.Limits | None = None) -> httpx.AsyncHTTPTransport:
    kwargs = {"socket_options": tcp_keepalive_socket_options()}
    if limits is not None:
        kwargs["limits"] = limits
    return httpx.AsyncHTTPTransport(**kwargs)


def granular_timeout(read_s: float) -> httpx.Timeout:
    return httpx.Timeout(connect=10.0, read=read_s, write=120.0, pool=60.0)

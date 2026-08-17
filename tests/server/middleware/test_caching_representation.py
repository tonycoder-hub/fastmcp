"""Response caching across content negotiation (issue #4461).

`ResponseCachingMiddleware` keyed its list caches on the caller's access token
alone, so a listing shaped by content negotiation was stored once and replayed
to every later caller: a client asking for `application/json` was served the
listing that had been built for a client asking for `text/plain`. The Accept
header belongs in the list cache key next to the token, and this module holds
that contract for `tools/list`, `resources/list`, and `prompts/list`.

The fixture middleware below stands in for anything that shapes a listing from
the request — a header-driven transform, a dynamic provider, a negotiating
middleware. The caching middleware cannot see why the listing varies, only that
it does, which is exactly why the key has to carry the negotiation.
"""

from collections.abc import Sequence
from typing import Any

import mcp_types
import pytest
from starlette.requests import Request

from fastmcp import FastMCP
from fastmcp.prompts.base import Prompt
from fastmcp.resources.base import Resource
from fastmcp.server.dependencies import get_http_headers
from fastmcp.server.http import _current_http_request
from fastmcp.server.middleware.caching import (
    ResponseCachingMiddleware,
    _make_list_cache_key,
)
from fastmcp.server.middleware.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import Tool

JSON = "application/json"
PLAIN = "text/plain"


def _request_accepting(accept: str) -> Request:
    """Build a minimal HTTP request carrying the given Accept header."""
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [(b"accept", accept.encode())],
            "query_string": b"",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("testclient", 12345),
        }
    )


def _negotiated_format() -> str:
    """The representation the current request asked for."""
    accept = get_http_headers(include={"accept"}).get("accept", "")
    return "json" if JSON in accept.lower() else "plain"


class NegotiatingLists(Middleware):
    """Downstream middleware that shapes every listing from the Accept header.

    Each component's description records the representation it was built for, so
    a cached listing served to the wrong caller is visible in the result rather
    than only in a hit counter.
    """

    def __init__(self) -> None:
        self.list_calls = 0

    def _shape(self, components: Sequence[Any]) -> list[Any]:
        self.list_calls += 1
        fmt = _negotiated_format()
        return [c.model_copy(update={"description": fmt}) for c in components]

    async def on_list_tools(
        self,
        context: MiddlewareContext[mcp_types.ListToolsRequest],
        call_next: CallNext[mcp_types.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        return self._shape(await call_next(context))

    async def on_list_resources(
        self,
        context: MiddlewareContext[mcp_types.ListResourcesRequest],
        call_next: CallNext[mcp_types.ListResourcesRequest, Sequence[Resource]],
    ) -> Sequence[Resource]:
        return self._shape(await call_next(context))

    async def on_list_prompts(
        self,
        context: MiddlewareContext[mcp_types.ListPromptsRequest],
        call_next: CallNext[mcp_types.ListPromptsRequest, Sequence[Prompt]],
    ) -> Sequence[Prompt]:
        return self._shape(await call_next(context))


def negotiating_server() -> tuple[FastMCP, NegotiatingLists]:
    """A caching server with one component of each cached list type."""
    downstream = NegotiatingLists()
    mcp = FastMCP("negotiating", middleware=[ResponseCachingMiddleware(), downstream])

    @mcp.tool
    def greet() -> str:
        return "hello"

    @mcp.resource("data://report")
    def report() -> str:
        return "report"

    @mcp.prompt
    def summarize() -> str:
        return "summarize"

    return mcp, downstream


async def _list_as(mcp: FastMCP, operation: str, accept: str) -> list[Any]:
    """Run a list operation as a client sending the given Accept header."""
    token = _current_http_request.set(_request_accepting(accept))
    try:
        return list(await getattr(mcp, f"list_{operation}")())
    finally:
        _current_http_request.reset(token)


LIST_OPERATIONS = ["tools", "resources", "prompts"]


@pytest.mark.parametrize("operation", LIST_OPERATIONS)
async def test_cached_listing_is_not_served_across_accept_headers(operation: str):
    """A listing negotiated for one representation never answers another."""
    mcp, _ = negotiating_server()

    plain = await _list_as(mcp, operation, PLAIN)
    assert [c.description for c in plain] == ["plain"]

    structured = await _list_as(mcp, operation, JSON)
    assert [c.description for c in structured] == ["json"]


@pytest.mark.parametrize("operation", LIST_OPERATIONS)
async def test_repeated_listing_with_the_same_accept_hits_the_cache(operation: str):
    """Partitioning by Accept must not turn every request into a cache miss."""
    mcp, downstream = negotiating_server()

    for _ in range(3):
        assert [c.description for c in await _list_as(mcp, operation, JSON)] == ["json"]

    assert downstream.list_calls == 1


@pytest.mark.parametrize(
    "spelling",
    [
        f"{JSON}, text/event-stream",
        f"text/event-stream,{JSON}",
        f"  TEXT/Event-Stream ,  {JSON.upper()}  ",
    ],
)
async def test_equivalent_accept_spellings_share_one_cache_entry(spelling: str):
    """Accept negotiates on a set of media ranges, not on how they are written.

    Media types are case-insensitive and their order in the header carries no
    preference, so clients asking for the same thing should share an entry
    rather than each getting one keyed to their own spelling.
    """
    mcp, downstream = negotiating_server()

    await _list_as(mcp, "tools", f"{JSON}, text/event-stream")
    await _list_as(mcp, "tools", spelling)

    assert downstream.list_calls == 1


async def test_differing_quality_weights_do_not_share_a_cache_entry():
    """A `q` weight can flip which representation a client prefers."""
    mcp, downstream = negotiating_server()

    await _list_as(mcp, "tools", f"{JSON};q=0.1, {PLAIN}")
    await _list_as(mcp, "tools", f"{JSON}, {PLAIN};q=0.1")

    assert downstream.list_calls == 2


async def test_listing_without_an_http_request_is_still_cached():
    """A STDIO caller has no Accept header and shares a single partition."""
    mcp, downstream = negotiating_server()

    for _ in range(3):
        assert [t.description for t in await mcp.list_tools()] == ["plain"]

    assert downstream.list_calls == 1


def test_list_cache_key_still_partitions_by_auth():
    """The representation partition is added to the token partition, not swapped for it."""
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser

    from fastmcp.server.auth import AccessToken

    def key_for(token: str) -> str:
        access_token = AccessToken(
            token=token,
            client_id="test-client",
            scopes=["read"],
            expires_at=None,
            claims={},
        )
        reset = auth_context_var.set(AuthenticatedUser(access_token))
        try:
            request = _current_http_request.set(_request_accepting(JSON))
            try:
                return _make_list_cache_key()
            finally:
                _current_http_request.reset(request)
        finally:
            auth_context_var.reset(reset)

    assert key_for("token-a") != key_for("token-b")

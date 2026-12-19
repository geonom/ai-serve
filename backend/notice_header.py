"""Word back to the caller about how a request was taken (owner 2026-12-19): a handler puts short notices on
`request.state.ai_serve_notices` (a list of str), this middleware sends them as one `X-AI-Serve-Notice` header --
streamed or not, whatever the handler returns. First user: thinking asked for in a way the model can't take
(backend/thinking_rules.py). Plain ASGI so it doesn't buffer streams."""
from typing import Any, Callable, List

NOTICE_HEADER = "X-AI-Serve-Notice"


def header_value(notices: List[str]) -> bytes:
    """The notices joined, latin-1 safe (HTTP headers), one line."""
    text = "; ".join(" ".join(str(n).split()) for n in notices)
    return text.encode("latin-1", "replace")


class NoticeHeaderMiddleware:
    def __init__(self, app: Callable) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> Any:
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)

        async def send_with_notice(message: dict) -> None:
            if message.get("type") == "http.response.start":
                notices = (scope.get("state") or {}).get("ai_serve_notices")
                if notices:
                    headers = list(message.get("headers") or [])
                    headers.append((NOTICE_HEADER.lower().encode(), header_value(notices)))
                    message = {**message, "headers": headers}
            await send(message)

        return await self.app(scope, receive, send_with_notice)

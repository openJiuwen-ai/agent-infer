# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Record API arrival for requests in this benchmark before parsing their body."""

from sitecustomize import emit


class ReplayArrival:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        request_id = None
        if scope["type"] == "http" and scope["method"] == "POST":
            for key, value in scope["headers"]:
                if key == b"x-request-id" and value.startswith(b"agentx-replay-"):
                    request_id = value.decode("ascii")
                    break
        if request_id is None:
            return await self.app(scope, receive, send)

        emit("api_arrived", request_id)

        async def receive_body():
            event = await receive()
            if event["type"] == "http.request" and not event.get("more_body", False):
                emit("api_body_ready", request_id)
            return event

        return await self.app(scope, receive_body, send)

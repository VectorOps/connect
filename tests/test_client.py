from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from connect.auth import AuthContext, ResolvedAuth
from connect.auth import BearerTokenAuth
from connect.auth_env import resolve_env_auth
from connect.auth_router import DynamicAuthRouter, EnvironmentCredentialManager
from connect.client import AsyncLLMClient, StreamHandle
from connect.credentials import ChatGPTCredentials, CredentialManager, OAuthLoginCallbacks, OAuthPrompt
from connect.registry import ModelRegistry, ProviderRegistry
from connect.types import GenerateRequest, ModelSpec, RequestOptions, TextBlock, ToolResultMessage, UserMessage


class _FakeStreamResponse:
    request_id = "req_test"
    status = 200
    headers = {}
    url = "https://api.openai.com/v1/responses"

    def __init__(self) -> None:
        payload_chunks: list[bytes] = []
        for event in (
            {"type": "response.created", "response": {"id": "resp_test"}},
            {"type": "response.content_part.added", "output_index": 0, "part": {"type": "output_text"}},
            {"type": "response.output_text.delta", "output_index": 0, "delta": "pong"},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_test",
                    "status": "completed",
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                },
            },
        ):
            payload_chunks.append(f"data: {json.dumps(event)}\n\n".encode())
        payload_chunks.append(b"data: [DONE]\n\n")
        self.content = _FakeStreamContent(payload_chunks)

    async def __aenter__(self) -> _FakeStreamResponse:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def iter_bytes(self):
        async for chunk in self.content.iter_bytes():
            yield chunk

    def close(self) -> None:
        return None


class _FakeStreamContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = iter(chunks)

    async def readany(self) -> bytes:
        return next(self._chunks, b"")

    async def iter_bytes(self):
        while True:
            chunk = await self.readany()
            if chunk == b"":
                break
            yield chunk


class _FakeClientSession:
    def __init__(self) -> None:
        self.closed = False
        self.requests: list[dict] = []

    async def request(self, method, url, **kwargs):
        self.requests.append({"method": method, "url": url, **kwargs})
        return _FakeStreamResponse()

    async def close(self) -> None:
        self.closed = True


class _ContextAwareAuth:
    def __init__(self) -> None:
        self.contexts: list[AuthContext | None] = []

    async def resolve(self, context: AuthContext | None = None) -> ResolvedAuth:
        self.contexts.append(context)
        return ResolvedAuth(headers={"Authorization": "Bearer test-token"})

    async def refresh(self, context: AuthContext | None = None) -> bool:
        self.contexts.append(context)
        return False


class _MemoryCredentialManager:
    def __init__(self) -> None:
        self.tokens: dict[str, str] = {}
        self.oauth: dict[str, ChatGPTCredentials] = {}
        self.login_requests: list[str] = []

    async def get_token(self, name: str, *, context: AuthContext | None = None) -> str | None:
        return self.tokens.get(name)

    async def set_token(self, name: str, value: str | None, *, context: AuthContext | None = None) -> None:
        if value is None:
            self.tokens.pop(name, None)
            return
        self.tokens[name] = value

    async def get_oauth2_credentials(self, provider: str, *, context: AuthContext | None = None):
        return self.oauth.get(provider)

    async def set_oauth2_credentials(self, provider: str, credentials, *, context: AuthContext | None = None) -> None:
        if credentials is None:
            self.oauth.pop(provider, None)
            return
        self.oauth[provider] = credentials

    async def get_oauth_login_callbacks(
        self,
        provider: str,
        *,
        context: AuthContext | None = None,
    ) -> OAuthLoginCallbacks | None:
        self.login_requests.append(provider)

        async def _prompt(prompt: OAuthPrompt) -> str:
            return ""

        return OAuthLoginCallbacks(on_auth=lambda info: None, on_prompt=_prompt)


@pytest.mark.asyncio
async def test_async_client_generate_uses_default_provider_registry() -> None:
    session = _FakeClientSession()
    model = ModelSpec(provider="openai", model="gpt-4.1-mini", api_family="openai-responses")
    model_registry = ModelRegistry([model])
    provider_registry = ProviderRegistry()
    from connect.providers import OpenAIProvider

    provider_registry.register("openai", OpenAIProvider())

    async with AsyncLLMClient(
        http_client=session,
        model_registry=model_registry,
        provider_registry=provider_registry,
    ) as client:
        response = await client.generate(
            "openai/gpt-4.1-mini",
            GenerateRequest(messages=[UserMessage(content="ping")]),
            options=RequestOptions(auth=BearerTokenAuth("test-token")),
        )

    assert response.response_id == "resp_test"
    assert response.content[0].text == "pong"
    assert response.usage.total_tokens == 2
    assert session.requests[0]["headers"]["Authorization"] == "Bearer test-token"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_options", [{}, {"store": True}])
async def test_store_response_overrides_openai_storage_defaults(provider_options: dict) -> None:
    session = _FakeClientSession()
    model = ModelSpec(
        provider="openai",
        model="gpt-4.1-mini",
        api_family="openai-responses",
        protocol_defaults={"store": True},
    )
    async with AsyncLLMClient(http_client=session, model_registry=ModelRegistry([model])) as client:
        for store_response in (None, False):
            await client.generate(
                model,
                GenerateRequest(messages=[UserMessage(content="ping")]),
                options=RequestOptions(
                    auth=BearerTokenAuth("test-token"),
                    store_response=store_response,
                    provider_options=provider_options,
                ),
            )

    assert [call["json"]["store"] for call in session.requests] == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "api_family", "store_response"),
    [("openai", "openai-responses", True), ("chatgpt", "chatgpt-responses", False)],
)
async def test_store_response_serializes_supported_explicit_values(
    provider: str, api_family: str, store_response: bool,
) -> None:
    session = _FakeClientSession()
    model = ModelSpec(provider=provider, model="test-model", api_family=api_family)
    async with AsyncLLMClient(http_client=session) as client:
        await client.generate(
            model,
            GenerateRequest(messages=[UserMessage(content="ping")]),
            options=RequestOptions(
                auth=BearerTokenAuth("test-token"),
                store_response=store_response,
                provider_options={"store": not store_response},
            ),
        )

    payload = session.requests[0]["json"]
    assert payload["store"] is store_response
    assert "store_response" not in payload


def test_cyber_mode_defaults_to_plain_string() -> None:
    assert RequestOptions.model_fields["cyber_mode"].annotation is str
    assert RequestOptions().model_dump()["cyber_mode"] == "default"


@pytest.mark.parametrize("mode", ["unknown", "BLUE", "", True, b"blue", None])
def test_cyber_mode_rejects_invalid_values(mode: object) -> None:
    with pytest.raises(ValidationError, match="cyber_mode"):
        RequestOptions.model_validate({"cyber_mode": mode})


@pytest.mark.asyncio
@pytest.mark.parametrize("store_response", [None, False])
async def test_cyber_modes_only_change_access_programs(store_response: bool | None) -> None:
    session = _FakeClientSession()
    auth = BearerTokenAuth("test-token")
    model = ModelSpec(provider="openai", model="gpt-4.1-mini", api_family="openai-responses")
    request = GenerateRequest(messages=[UserMessage(content="ping")])
    async with AsyncLLMClient(http_client=session) as client:
        for mode in ("default", "blue", "red"):
            await client.generate(
                model,
                request,
                options=RequestOptions(auth=auth, cyber_mode=mode, store_response=store_response),
            )

    default_payload, blue_payload, red_payload = (call["json"] for call in session.requests)
    expected_payload = {**default_payload, "access_programs": {"cyber": "daybreak_blue"}}
    assert blue_payload == red_payload == expected_payload
    assert default_payload["model"] == model.model
    assert "access_programs" not in default_payload
    assert "cyber_mode" not in default_payload
    if store_response is None:
        assert "store" not in default_payload
    else:
        assert default_payload["store"] is store_response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "api_family", "store_response"),
    [
        ("chatgpt", "chatgpt-responses", True),
        ("openrouter", "openai-responses", True),
        ("anthropic", "anthropic-messages", False),
        ("gemini", "gemini-generate-content", False),
    ],
)
async def test_unsupported_response_storage_fails_before_auth(
    provider: str, api_family: str, store_response: bool,
) -> None:
    session = _FakeClientSession()
    auth = _ContextAwareAuth()
    model = ModelSpec(provider=provider, model="test-model", api_family=api_family)
    async with AsyncLLMClient(http_client=session) as client:
        with pytest.raises(ValueError, match=f"store_response={store_response} is not supported"):
            await client.generate(
                model,
                GenerateRequest(messages=[UserMessage(content="ping")]),
                options=RequestOptions(auth=auth, store_response=store_response),
            )

    assert not auth.contexts
    assert not session.requests


@pytest.mark.asyncio
async def test_async_client_generate_returns_replayable_assistant_message() -> None:
    session = _FakeClientSession()
    model = ModelSpec(provider="openai", model="gpt-4.1-mini", api_family="openai-responses")
    model_registry = ModelRegistry([model])
    provider_registry = ProviderRegistry()
    from connect.providers import OpenAIProvider

    provider_registry.register("openai", OpenAIProvider())

    async with AsyncLLMClient(
        http_client=session,
        model_registry=model_registry,
        provider_registry=provider_registry,
    ) as client:
        response = await client.generate(
            "openai/gpt-4.1-mini",
            GenerateRequest(messages=[UserMessage(content="ping")]),
            options=RequestOptions(auth=BearerTokenAuth("test-token")),
        )
        replayed = await client.generate(
            "openai/gpt-4.1-mini",
            GenerateRequest(
                messages=[
                    UserMessage(content="ping"),
                    response,
                    UserMessage(content="reply with pong again"),
                ]
            ),
            options=RequestOptions(auth=BearerTokenAuth("test-token")),
        )

    assert response.role == "assistant"
    assert response.provider == "openai"
    assert response.api_family == "openai-responses"
    assert replayed.content[0].text == "pong"


def test_credential_manager_registers_chatgpt_provider_by_default() -> None:
    manager = CredentialManager()

    assert "chatgpt" in manager.registry.list()


def test_resolve_env_auth_returns_openai_auth() -> None:
    auth = resolve_env_auth("openai", env={"OPENAI_API_KEY": "sk-test"})

    assert isinstance(auth, BearerTokenAuth)


@pytest.mark.asyncio
async def test_async_client_passes_model_context_to_auth() -> None:
    session = _FakeClientSession()
    model = ModelSpec(provider="openai", model="gpt-4.1-mini", api_family="openai-responses")
    model_registry = ModelRegistry([model])
    provider_registry = ProviderRegistry()
    from connect.providers import OpenAIProvider

    provider_registry.register("openai", OpenAIProvider())
    auth = _ContextAwareAuth()

    async with AsyncLLMClient(
        http_client=session,
        model_registry=model_registry,
        provider_registry=provider_registry,
    ) as client:
        await client.generate(
            "openai/gpt-4.1-mini",
            GenerateRequest(messages=[UserMessage(content="ping")]),
            options=RequestOptions(auth=auth),
        )

    assert auth.contexts
    assert any(context and context.provider == "openai" for context in auth.contexts)
    assert any(context and context.model == "gpt-4.1-mini" for context in auth.contexts)


@pytest.mark.asyncio
async def test_dynamic_auth_router_uses_credential_manager_token() -> None:
    manager = _MemoryCredentialManager()
    await manager.set_token("OPENAI_API_KEY", "sk-router")
    router = DynamicAuthRouter(credential_manager=manager)

    resolved = await router.resolve(AuthContext(provider="openai", model="gpt-4.1-mini"))

    assert resolved.headers["Authorization"] == "Bearer sk-router"


@pytest.mark.asyncio
async def test_async_client_uses_router_when_explicit_auth_missing() -> None:
    session = _FakeClientSession()
    model = ModelSpec(provider="openai", model="gpt-4.1-mini", api_family="openai-responses")
    model_registry = ModelRegistry([model])
    provider_registry = ProviderRegistry()
    from connect.providers import OpenAIProvider

    provider_registry.register("openai", OpenAIProvider())
    manager = _MemoryCredentialManager()
    await manager.set_token("OPENAI_API_KEY", "sk-router")

    async with AsyncLLMClient(
        http_client=session,
        credential_manager=manager,
        model_registry=model_registry,
        provider_registry=provider_registry,
    ) as client:
        await client.generate(
            "openai/gpt-4.1-mini",
            GenerateRequest(messages=[UserMessage(content="ping")]),
        )

    assert session.requests[0]["headers"]["Authorization"] == "Bearer sk-router"


def test_environment_credential_manager_reads_and_writes_tokens() -> None:
    env: dict[str, str] = {}
    manager = EnvironmentCredentialManager(env)

    import asyncio

    asyncio.run(manager.set_token("OPENAI_API_KEY", "sk-env"))

    assert env["OPENAI_API_KEY"] == "sk-env"


def test_request_options_accepts_stream_read_timeout() -> None:
    options = RequestOptions(stream_read_timeout=5.0)

    assert options.stream_read_timeout == 5.0


@pytest.mark.asyncio
async def test_async_client_emits_observability_events() -> None:
    session = _FakeClientSession()
    model = ModelSpec(provider="openai", model="gpt-4.1-mini", api_family="openai-responses")
    model_registry = ModelRegistry([model])
    provider_registry = ProviderRegistry()
    from connect.providers import OpenAIProvider

    provider_registry.register("openai", OpenAIProvider())
    observed: list[dict] = []

    async with AsyncLLMClient(
        http_client=session,
        model_registry=model_registry,
        provider_registry=provider_registry,
        event_hook=observed.append,
    ) as client:
        response = await client.generate(
            "openai/gpt-4.1-mini",
            GenerateRequest(messages=[UserMessage(content="ping")]),
            options=RequestOptions(auth=BearerTokenAuth("test-token")),
        )

    assert response.content[0].text == "pong"
    assert [event["type"] for event in observed] == [
        "request_start",
        "response_headers",
        "first_token",
        "request_end",
    ]
    assert observed[0]["provider"] == "openai"
    assert observed[-1]["finish_reason"] == "stop"


def test_async_client_applies_tagged_fast_processing_mode_when_request_is_unset() -> None:
    model = ModelSpec(
        provider="chatgpt",
        model="gpt-6-astra",
        api_family="chatgpt-responses",
    )
    request = GenerateRequest(messages=[UserMessage(content="ping")])

    registry = ModelRegistry([model])
    resolved_model = registry.resolve("chatgpt/gpt-6-astra:fast")
    tagged_processing_mode = "fast"
    effective_request = AsyncLLMClient._effective_request(
        AsyncLLMClient.__new__(AsyncLLMClient),
        request,
        tagged_processing_mode=tagged_processing_mode,
    )

    assert resolved_model.provider == "chatgpt"
    assert resolved_model.model == "gpt-6-astra"
    assert effective_request.processing_mode == "fast"


def test_async_client_prefers_explicit_processing_mode_over_model_tag() -> None:
    request = GenerateRequest(
        messages=[UserMessage(content="ping")],
        processing_mode="default",
    )

    effective_request = AsyncLLMClient._effective_request(
        AsyncLLMClient.__new__(AsyncLLMClient),
        request,
        tagged_processing_mode="fast",
    )

    assert effective_request.processing_mode == "default"


@pytest.mark.asyncio
async def test_stream_handle_invokes_close_callback_on_terminal_event() -> None:
    closed: list[str] = []

    async def _iterator():
        from connect.types import AssistantMessage, ResponseEndEvent, Usage

        yield ResponseEndEvent(
            response=AssistantMessage(
                provider="openai",
                model="gpt-4.1-mini",
                api_family="openai-responses",
                content=[TextBlock(text="done")],
                finish_reason="stop",
                usage=Usage(),
                response_id="resp_test",
            )
        )

    async def _close() -> None:
        closed.append("done")

    stream = StreamHandle(_iterator(), close_callback=_close)
    response = await stream.final_response()

    assert response.response_id == "resp_test"
    assert closed == ["done"]


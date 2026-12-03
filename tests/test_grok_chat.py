import asyncio
import copy
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import aiohttp
import pytest

from discord_grok.cogs.grok.command_options import iter_slash_command_models
from tests.fixtures import MOCK_RESPONSES_API_RESPONSE
from tests.support import make_cog


def input_image_urls(payload: dict) -> list[str]:
    """The `image_url` of every `input_image` part in a Responses API payload."""
    return [
        part["image_url"]
        for message in payload["input"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "input_image"
    ]


class TestGrokChat:
    """Tests for the /grok chat command and follow-up orchestration."""

    @pytest.fixture
    def cog(self, mock_bot):
        return make_cog(mock_bot)

    async def test_chat_creates_conversation(self, cog, mock_discord_context):
        """Test that chat command creates a conversation entry."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello Grok!",
            model="grok-4.3",
        )

        cog._call_responses_api.assert_called_once()
        assert len(cog.conversations) == 1
        conversation = next(iter(cog.conversations.values()))

        payload = cog._call_responses_api.call_args[0][0]
        assert payload["model"] == "grok-4.3"
        assert payload["store"] is True
        assert cog._call_responses_api.call_args.kwargs["grok_conv_id"] == conversation.grok_conv_id
        assert conversation.grok_conv_id is not None
        assert str(UUID(conversation.grok_conv_id)) == conversation.grok_conv_id
        assert any(msg.get("role") == "user" for msg in payload["input"])

    async def test_chat_stores_response_id(self, cog, mock_discord_context):
        """Chat should store the response ID for multi-turn."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello!",
            model="grok-4.3",
        )

        conversation = next(iter(cog.conversations.values()))
        assert conversation.previous_response_id == "resp_01XFDUDYJgAACzvnptvVoYEL"
        assert conversation.response_id_history == ["resp_01XFDUDYJgAACzvnptvVoYEL"]

    async def test_chat_batches_long_response_with_sidecar_without_plain_text_fallback(
        self, mock_bot, mock_discord_context
    ):
        """Long chat responses with sidecars should batch as embeds, not text fallback."""
        long_text = "Long response. " + ("x" * 9000)
        response = {
            "id": "resp_long",
            "output": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": long_text,
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url": "https://example.com/source",
                                }
                            ],
                        }
                    ],
                }
            ],
            "usage": {
                "input_tokens": 25,
                "output_tokens": 50,
                "input_tokens_details": {"cached_tokens": 0, "image_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
            "server_side_tool_usage": {},
        }
        cog = make_cog(mock_bot, response)
        cog.show_cost_embeds = True
        mock_discord_context.send_followup = AsyncMock(return_value="message")
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Long please",
            model="grok-4.20-non-reasoning",
        )

        assert mock_discord_context.send_followup.await_count > 1
        assert all(
            "embeds" in call.kwargs for call in mock_discord_context.send_followup.await_args_list
        )
        assert all(
            "content" not in call.kwargs
            for call in mock_discord_context.send_followup.await_args_list
        )
        assert mock_discord_context.send_followup.await_args_list[-1].kwargs["view"] is not None

    @staticmethod
    def _usage_response(**usage_extra):
        response = copy.deepcopy(MOCK_RESPONSES_API_RESPONSE)
        response["usage"] = {
            "input_tokens": 1252,
            "output_tokens": 107,
            "input_tokens_details": {"cached_tokens": 1152},
            "output_tokens_details": {"reasoning_tokens": 102},
            "server_side_tool_usage_details": {"web_search_calls": 1},
            **usage_extra,
        }
        response.pop("server_side_tool_usage")
        return response

    async def _run_chat_with_cost_line(self, cog, ctx):
        from discord_grok.cogs.grok.state import _extract_daily_total

        cog.show_cost_embeds = True
        ctx.channel.typing = MagicMock()
        ctx.channel.typing.return_value.__aenter__ = AsyncMock()
        ctx.channel.typing.return_value.__aexit__ = AsyncMock()
        await cog.chat.callback(cog, ctx=ctx, prompt="Hi", model="grok-4.3")
        daily_total = _extract_daily_total(
            cog.daily_costs[(ctx.author.id, date.today().isoformat())]
        )
        return ctx.send_followup.await_args.kwargs["embeds"][-1].description, daily_total

    async def test_chat_cost_line_shows_the_reported_cost_added_to_the_daily_total(
        self, mock_bot, mock_discord_context
    ):
        """The line shows xAI's reported cost (tool charges included), the same amount
        the daily total adds."""
        cog = make_cog(mock_bot, self._usage_response(cost_in_usd_ticks=14_000_000))

        line, daily_total = await self._run_chat_with_cost_line(cog, mock_discord_context)

        assert line == (
            "$0.0014 · 1.3k in (1.2k cached) / 107 out (102 thinking) · 1 search · <$0.01 today"
        )
        assert daily_total == pytest.approx(0.0014)

    async def test_chat_cost_line_catalog_cost_includes_tool_cost(
        self, mock_bot, mock_discord_context
    ):
        """Without a reported cost, the line and the daily total both use the catalog
        token cost plus the tool cost."""
        from discord_grok.cogs.grok.tooling import calculate_cost, calculate_tool_cost
        from discord_grok.cost_line import format_daily_total, format_request_cost

        cog = make_cog(mock_bot, self._usage_response())

        line, daily_total = await self._run_chat_with_cost_line(cog, mock_discord_context)

        tool_cost = calculate_tool_cost({"SERVER_SIDE_TOOL_WEB_SEARCH": 1})
        expected = calculate_cost("grok-4.3", 1252, 107, 1152) + tool_cost
        assert tool_cost > 0
        assert line == (
            f"{format_request_cost(expected)} · 1.3k in (1.2k cached) / 107 out (102 thinking)"
            f" · 1 search · {format_daily_total(expected)} today"
        )
        assert daily_total == pytest.approx(expected)

    async def test_chat_with_four_tools(self, cog, mock_discord_context):
        """Chat should pass the selected four tools in the payload."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        with patch("discord_grok.cogs.grok.tooling.XAI_COLLECTION_IDS", ["collection_123"]):
            await cog.chat.callback(
                cog,
                ctx=mock_discord_context,
                prompt="Tool test",
                model="grok-4.3",
                web_search=True,
                x_search=True,
                code_execution=True,
                collections_search=True,
            )

        payload = cog._call_responses_api.call_args[0][0]
        assert "tools" in payload
        assert len(payload["tools"]) == 4
        tool_types = sorted(tool["type"] for tool in payload["tools"])
        assert tool_types == [
            "code_interpreter",
            "file_search",
            "web_search",
            "x_search",
        ]
        assert "reasoning.encrypted_content" in payload.get("include", [])

    async def test_chat_with_mcp_tool(self, cog, mock_discord_context):
        """Chat should resolve MCP presets into Responses payload tools."""
        from discord_grok.config.mcp import XaiMcpPreset

        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        with patch.dict(
            "discord_grok.config.mcp.XAI_MCP_PRESETS",
            {
                "trusted": XaiMcpPreset(
                    name="trusted",
                    server_url="https://mcp.example.com/sse",
                    allowed_tools=["search", "run"],
                )
            },
            clear=True,
        ):
            await cog.chat.callback(
                cog,
                ctx=mock_discord_context,
                prompt="Use MCP",
                model="grok-4.3",
                mcp="trusted",
            )

        payload = cog._call_responses_api.call_args[0][0]
        assert [tool["type"] for tool in payload["tools"]] == ["mcp"]
        assert payload["tools"][0]["server_url"] == "https://mcp.example.com/sse"
        assert payload["tools"][0]["server_label"] == "mcp.example.com"
        assert payload["tools"][0]["allowed_tool_names"] == ["search", "run"]

        conversation = next(iter(cog.conversations.values()))
        assert conversation.params.mcp_servers[0].server_url == "https://mcp.example.com/sse"
        assert conversation.params.mcp_servers[0].allowed_tool_names == ["search", "run"]

    async def test_chat_rejects_unknown_mcp_preset(self, cog, mock_discord_context):
        """Unknown MCP preset names should return a user-facing error."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Use MCP",
            mcp="unknown",
        )

        call_kwargs = mock_discord_context.send_followup.call_args[1]
        assert "Unknown MCP preset" in call_kwargs["embed"].description
        cog._call_responses_api.assert_not_called()

    async def test_chat_prevents_duplicate_conversations(self, cog, mock_discord_context):
        """Test that users can't start multiple conversations in the same channel."""
        from discord_grok.cogs.grok.tooling import ChatCompletionParameters, Conversation

        existing_params = ChatCompletionParameters(
            model="grok-4.3",
            conversation_starter=mock_discord_context.author,
            channel_id=mock_discord_context.channel.id,
            conversation_id=123,
        )
        cog.conversations[123] = Conversation(params=existing_params)

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello again!",
        )

        mock_discord_context.send_followup.assert_called()
        call_kwargs = mock_discord_context.send_followup.call_args[1]
        assert "already have an active conversation" in call_kwargs["embed"].description

    async def test_chat_default_model(self, cog, mock_discord_context):
        """Chat should use the shared default model."""
        from discord_grok.cogs.grok.command_options import DEFAULT_CHAT_MODEL_ID

        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello!",
        )

        payload = cog._call_responses_api.call_args[0][0]
        assert payload["model"] == DEFAULT_CHAT_MODEL_ID

    async def test_chat_rejects_frequency_penalty_on_reasoning_model(
        self, cog, mock_discord_context
    ):
        """frequency_penalty should be rejected for reasoning models."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model="grok-4.3",
            frequency_penalty=0.5,
        )

        call_kwargs = mock_discord_context.send_followup.call_args[1]
        assert "frequency_penalty" in call_kwargs["embed"].description
        assert "not supported" in call_kwargs["embed"].description

    async def test_chat_rejects_both_penalties_on_reasoning_model(self, cog, mock_discord_context):
        """Both penalties set on a reasoning model should be rejected."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model="grok-4.3",
            frequency_penalty=0.5,
            presence_penalty=0.3,
        )

        call_kwargs = mock_discord_context.send_followup.call_args[1]
        assert "frequency_penalty" in call_kwargs["embed"].description
        assert "presence_penalty" in call_kwargs["embed"].description

    async def test_chat_allows_penalty_on_non_reasoning_model(self, cog, mock_discord_context):
        """Penalty params should be allowed for non-reasoning models."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model="grok-4.20-non-reasoning",
            frequency_penalty=0.5,
        )

        payload = cog._call_responses_api.call_args[0][0]
        assert payload["frequency_penalty"] == 0.5

    async def test_chat_rejects_reasoning_effort_on_unsupported_model(
        self, cog, mock_discord_context
    ):
        """reasoning_effort should be rejected for models that don't support it."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model="grok-4.20",
            reasoning_effort="high",
        )

        call_kwargs = mock_discord_context.send_followup.call_args[1]
        assert "reasoning_effort" in call_kwargs["embed"].description

    async def test_chat_passes_reasoning_effort_for_supported_model(
        self, cog, mock_discord_context
    ):
        """reasoning_effort should be passed to the API for grok-4.3."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model="grok-4.3",
            reasoning_effort="high",
        )

        payload = cog._call_responses_api.call_args[0][0]
        assert payload["reasoning_effort"] == "high"

    async def test_chat_passes_none_effort_for_grok_4_3(self, cog, mock_discord_context):
        """grok-4.3 accepts `none` per its spec; should be forwarded unchanged."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model="grok-4.3",
            reasoning_effort="none",
        )

        payload = cog._call_responses_api.call_args[0][0]
        assert payload["reasoning_effort"] == "none"

    @pytest.mark.parametrize("model", ["grok-4.5", "grok-4.3"])
    async def test_chat_passes_xhigh_effort(self, cog, mock_discord_context, model):
        """grok-4.5 and grok-4.3 accept `xhigh`; it must reach the payload unchanged."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model=model,
            reasoning_effort="xhigh",
        )

        payload = cog._call_responses_api.call_args[0][0]
        assert payload["reasoning_effort"] == "xhigh"

    async def test_chat_rejects_none_effort_on_default_model(self, cog, mock_discord_context):
        """`none` is a selectable menu choice but the default model (grok-4.7) cannot
        disable reasoning — the per-model effort check must reject it BEFORE the API
        call, else every `/grok chat reasoning_effort:None` with no model is a live 400."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            reasoning_effort="none",
        )

        cog._call_responses_api.assert_not_called()
        call_kwargs = mock_discord_context.send_followup.call_args[1]
        description = call_kwargs["embed"].description
        assert "reasoning_effort=none" in description
        assert "grok-4.7" in description
        assert "`low`" in description
        # The default model accepts xhigh; the error lists what it does take.
        assert "`xhigh`" in description

    async def test_chat_rejects_max_tokens_on_multi_agent(self, cog, mock_discord_context):
        """max_tokens should be rejected for multi-agent models."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model="grok-4.20-multi-agent",
            max_tokens=1024,
        )

        call_kwargs = mock_discord_context.send_followup.call_args[1]
        assert "max_tokens" in call_kwargs["embed"].description
        assert "not supported" in call_kwargs["embed"].description

    async def test_chat_rejects_agent_count_on_non_multi_agent(self, cog, mock_discord_context):
        """agent_count should be rejected for non-multi-agent models."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model="grok-4.3",
            agent_count=4,
        )

        call_kwargs = mock_discord_context.send_followup.call_args[1]
        assert "agent_count" in call_kwargs["embed"].description
        assert "multi-agent" in call_kwargs["embed"].description

    @pytest.mark.parametrize(("agent_count", "effort"), [(4, "medium"), (16, "high")])
    async def test_chat_sends_agent_count_as_reasoning_effort_for_multi_agent(
        self, cog, mock_discord_context, agent_count, effort
    ):
        """The Responses API ignores a top-level agent_count; the multi-agent model
        runs 4 agents at low or medium effort and 16 at high or xhigh."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Research quantum computing",
            model="grok-4.20-multi-agent",
            agent_count=agent_count,
        )

        payload = cog._call_responses_api.call_args[0][0]
        assert payload["reasoning"] == {"effort": effort}
        assert "agent_count" not in payload
        assert "reasoning_effort" not in payload
        assert "reasoning.encrypted_content" in payload["include"]

    async def test_chat_multi_agent_sets_encrypted_content(self, cog, mock_discord_context):
        """Multi-agent model should always set include with encrypted content."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Hello",
            model="grok-4.20-multi-agent",
        )

        payload = cog._call_responses_api.call_args[0][0]
        assert "reasoning.encrypted_content" in payload["include"]
        assert "agent_count" not in payload
        assert "reasoning" not in payload

    async def test_chat_tools_set_encrypted_content(self, cog, mock_discord_context):
        """Tool-using conversations should include encrypted content."""
        mock_discord_context.channel.typing = MagicMock()
        mock_discord_context.channel.typing.return_value.__aenter__ = AsyncMock()
        mock_discord_context.channel.typing.return_value.__aexit__ = AsyncMock()

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Search for news",
            model="grok-4.3",
            web_search=True,
        )

        payload = cog._call_responses_api.call_args[0][0]
        assert "reasoning.encrypted_content" in payload["include"]

    @staticmethod
    def _image_attachment(content_type: str, filename: str, size: int) -> MagicMock:
        attachment = MagicMock()
        attachment.content_type = content_type
        attachment.filename = filename
        attachment.size = size
        attachment.url = f"https://example.com/{filename}"
        return attachment

    def test_chat_image_limits_match_xai_docs(self):
        """xAI documents JPEG, PNG and WebP chat image input up to 25 MiB per image."""
        from discord_grok.cogs.grok.attachments import (
            MAX_IMAGE_SIZE,
            SUPPORTED_IMAGE_TYPES,
            format_mib,
        )

        assert {"image/jpeg", "image/png", "image/webp"} == SUPPORTED_IMAGE_TYPES
        assert MAX_IMAGE_SIZE == 25 * 1024 * 1024
        assert format_mib(MAX_IMAGE_SIZE) == "25 MiB"

    @pytest.mark.parametrize(
        "model",
        [entry.model_id for entry in iter_slash_command_models()],
    )
    async def test_chat_sends_webp_attachment_as_input_image(
        self, cog, mock_discord_context, model
    ):
        """A WebP attachment reaches xAI as an input_image on every menu model."""
        attachment = self._image_attachment("image/webp", "scene.webp", 1024)

        with patch.object(cog, "_upload_file_attachment", new_callable=AsyncMock) as mock_upload:
            await cog.chat.callback(
                cog,
                ctx=mock_discord_context,
                prompt="Describe this",
                model=model,
                attachment=attachment,
            )

        mock_upload.assert_not_awaited()
        cog._call_responses_api.assert_called_once()
        payload = cog._call_responses_api.call_args[0][0]
        assert input_image_urls(payload) == ["https://example.com/scene.webp"]

    async def test_chat_accepts_image_at_the_size_limit(self, cog, mock_discord_context):
        """An image of exactly 25 MiB is sent."""
        attachment = self._image_attachment("image/png", "big.png", 25 * 1024 * 1024)

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Describe this",
            model="grok-4.7",
            attachment=attachment,
        )

        payload = cog._call_responses_api.call_args[0][0]
        assert input_image_urls(payload) == ["https://example.com/big.png"]

    async def test_chat_rejects_image_one_byte_over_the_size_limit(self, cog, mock_discord_context):
        """An image one byte over 25 MiB is refused before calling xAI."""
        attachment = self._image_attachment("image/webp", "big.webp", 25 * 1024 * 1024 + 1)

        await cog.chat.callback(
            cog,
            ctx=mock_discord_context,
            prompt="Describe this",
            model="grok-4.7",
            attachment=attachment,
        )

        cog._call_responses_api.assert_not_called()
        embed = mock_discord_context.send_followup.call_args[1]["embed"]
        assert embed.title == "Error"
        assert embed.description == "Image `big.webp` exceeds the 25 MiB limit."


class TestHandleNewMessageInConversation:
    """Tests for the handle_new_message_in_conversation method."""

    @pytest.fixture
    def cog(self, mock_bot):
        return make_cog(mock_bot)

    @pytest.fixture
    def conversation(self):
        from discord_grok.cogs.grok.tooling import ChatCompletionParameters, Conversation

        starter = MagicMock()
        starter.id = 111222333
        params = ChatCompletionParameters(
            model="grok-4.3",
            conversation_starter=starter,
            channel_id=444555666,
            conversation_id=777888999,
        )
        return Conversation(
            params=params,
            previous_response_id="resp_prev",
            response_id_history=["resp_prev"],
            prompt_cache_key="test-cache-key",
            grok_conv_id="conv-cache-123",
        )

    @pytest.fixture
    def message(self, conversation):
        msg = MagicMock()
        msg.author = conversation.params.conversation_starter
        msg.author.id = 111222333
        msg.channel = MagicMock()
        msg.channel.id = 444555666
        msg.content = "Follow-up message"
        msg.attachments = []
        msg.reply = AsyncMock()
        msg.channel.typing = MagicMock()
        msg.channel.typing.return_value.__aenter__ = AsyncMock()
        msg.channel.typing.return_value.__aexit__ = AsyncMock()
        return msg

    async def test_follow_up_sends_response(self, cog, message, conversation):
        """A follow-up message should call the API and reply with embeds."""
        cog.conversations[777888999] = conversation
        cog.views[message.author] = MagicMock()

        await cog.handle_new_message_in_conversation(message, conversation)

        cog._call_responses_api.assert_called_once()
        assert cog._call_responses_api.call_args.kwargs["grok_conv_id"] == "conv-cache-123"
        message.reply.assert_called()
        assert conversation.previous_response_id == "resp_01XFDUDYJgAACzvnptvVoYEL"
        assert "resp_01XFDUDYJgAACzvnptvVoYEL" in conversation.response_id_history

    async def test_follow_up_sends_agent_count_as_reasoning_effort(
        self, cog, message, conversation
    ):
        """A multi-agent conversation's follow-ups keep the agent count it started with."""
        conversation.params.model = "grok-4.20-multi-agent"
        conversation.params.agent_count = 16
        cog.conversations[777888999] = conversation
        cog.views[message.author] = MagicMock()

        await cog.handle_new_message_in_conversation(message, conversation)

        payload = cog._call_responses_api.call_args[0][0]
        assert payload["reasoning"] == {"effort": "high"}
        assert "agent_count" not in payload

    async def test_sticker_only_follow_up_sends_the_sticker_name(self, cog, message, conversation):
        """A sticker-only message has no text and no attachments; it used to be dropped
        without a reply, and the sticker's name is now the follow-up's text."""
        message.content = ""
        message.stickers = [SimpleNamespace(name="EEYUP")]
        cog.conversations[777888999] = conversation
        cog.views[message.author] = MagicMock()

        await cog.handle_new_message_in_conversation(message, conversation)

        payload = cog._call_responses_api.call_args[0][0]
        assert payload["input"] == [{"role": "user", "content": "[Sticker: EEYUP]"}]
        message.reply.assert_called()

    async def test_follow_up_with_nothing_to_send_is_ignored(self, cog, message, conversation):
        """A message with no text, no sticker and no attachment sends no request."""
        message.content = ""
        message.stickers = []

        await cog.handle_new_message_in_conversation(message, conversation)

        cog._call_responses_api.assert_not_called()
        message.reply.assert_not_called()

    async def test_paused_conversation_ignored(self, cog, message, conversation):
        """Messages in a paused conversation should be silently ignored."""
        conversation.params.paused = True

        await cog.handle_new_message_in_conversation(message, conversation)

        cog._call_responses_api.assert_not_called()
        message.reply.assert_not_called()

    async def test_wrong_author_ignored(self, cog, message, conversation):
        """Messages from a non-starter user should be silently ignored."""
        message.author = MagicMock()

        await cog.handle_new_message_in_conversation(message, conversation)

        cog._call_responses_api.assert_not_called()
        message.reply.assert_not_called()

    async def test_empty_content_returns_early(self, cog, message, conversation):
        """A message with no text and no attachments should return early."""
        message.content = ""
        message.attachments = []

        await cog.handle_new_message_in_conversation(message, conversation)

        cog._call_responses_api.assert_not_called()

    async def test_api_error_ends_conversation(self, cog, message, conversation):
        """An API error should end the conversation and reply with an error embed."""
        cog.conversations[777888999] = conversation
        cog._call_responses_api.side_effect = aiohttp.ClientError("API failure")

        await cog.handle_new_message_in_conversation(message, conversation)

        message.reply.assert_called_once()
        embed = message.reply.call_args[1]["embed"]
        assert embed.title == "Error"
        assert 777888999 not in cog.conversations

    async def test_unsupported_image_attachment_returns_error(self, cog, message, conversation):
        """Unsupported image MIME types should return an error before calling xAI."""
        attachment = MagicMock()
        attachment.content_type = "image/gif"
        attachment.filename = "scene.gif"
        attachment.size = 1024
        attachment.url = "https://example.com/scene.gif"
        message.attachments = [attachment]

        with patch.object(cog, "_upload_file_attachment", new_callable=AsyncMock) as mock_upload:
            await cog.handle_new_message_in_conversation(message, conversation)

        cog._call_responses_api.assert_not_called()
        mock_upload.assert_not_awaited()
        message.reply.assert_called_once()
        embed = message.reply.call_args[1]["embed"]
        assert embed.description == (
            "Unsupported image type `image/gif` for `scene.gif`. "
            "xAI image input supports JPEG, PNG and WebP. Convert the image "
            "to one of those formats and try again."
        )

    @pytest.mark.parametrize(
        ("content_type", "filename", "size", "sent"),
        [
            ("image/webp", "scene.webp", 1024, True),
            ("image/png", "edge.png", 25 * 1024 * 1024, True),
            ("image/webp", "over.webp", 25 * 1024 * 1024 + 1, False),
        ],
    )
    async def test_follow_up_image_type_and_size_limit(
        self, cog, message, conversation, content_type, filename, size, sent
    ):
        """Follow-ups send WebP images and images up to 25 MiB; larger ones are skipped."""
        cog.conversations[777888999] = conversation
        attachment = MagicMock()
        attachment.content_type = content_type
        attachment.filename = filename
        attachment.size = size
        attachment.url = f"https://example.com/{filename}"
        message.attachments = [attachment]

        with patch.object(cog, "_upload_file_attachment", new_callable=AsyncMock) as mock_upload:
            await cog.handle_new_message_in_conversation(message, conversation)

        mock_upload.assert_not_awaited()
        cog._call_responses_api.assert_called_once()
        expected = [f"https://example.com/{filename}"] if sent else []
        assert input_image_urls(cog._call_responses_api.call_args[0][0]) == expected

    async def test_follow_up_cancellation_propagates(self, cog, message, conversation):
        """CancelledError should not be swallowed in async follow-up handling."""
        cog._call_responses_api.side_effect = asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await cog.handle_new_message_in_conversation(message, conversation)

        message.reply.assert_not_called()

    async def test_follow_up_handled_api_failure_returns_user_error(
        self, cog, message, conversation
    ):
        """Handled transport failures should return a consistent user error embed."""
        cog._call_responses_api.side_effect = aiohttp.ClientError("network down")

        await cog.handle_new_message_in_conversation(message, conversation)

        message.reply.assert_called_once()
        embed = message.reply.call_args.kwargs["embed"]
        assert embed.title == "Error"
        assert "network down" in embed.description

    async def test_follow_up_unexpected_exception_is_not_silenced(self, cog, message, conversation):
        """Unexpected exceptions should propagate instead of being silently swallowed."""
        cog._call_responses_api.side_effect = RuntimeError("unexpected boom")

        with pytest.raises(RuntimeError, match="unexpected boom"):
            await cog.handle_new_message_in_conversation(message, conversation)


class TestOnMessageRouting:
    """Tests for the on_message event listener routing."""

    @pytest.fixture
    def cog(self, mock_bot):
        return make_cog(mock_bot)

    async def test_routes_to_correct_conversation(self, cog, mock_discord_message):
        """Message in the right channel from the right user should route to handler."""
        from discord_grok.cogs.grok.tooling import ChatCompletionParameters, Conversation

        starter = mock_discord_message.author
        params = ChatCompletionParameters(
            model="grok-4.3",
            conversation_starter=starter,
            channel_id=mock_discord_message.channel.id,
            conversation_id=111,
        )
        cog.conversations[111] = Conversation(params=params, prompt_cache_key="k")
        cog.handle_new_message_in_conversation = AsyncMock()

        await cog.on_message(mock_discord_message)

        cog.handle_new_message_in_conversation.assert_awaited_once()

    async def test_wrong_channel_skipped(self, cog, mock_discord_message):
        """Message in a different channel should not route."""
        from discord_grok.cogs.grok.tooling import ChatCompletionParameters, Conversation

        starter = mock_discord_message.author
        params = ChatCompletionParameters(
            model="grok-4.3",
            conversation_starter=starter,
            channel_id=999999,
            conversation_id=111,
        )
        cog.conversations[111] = Conversation(params=params, prompt_cache_key="k")
        cog.handle_new_message_in_conversation = AsyncMock()

        await cog.on_message(mock_discord_message)

        cog.handle_new_message_in_conversation.assert_not_awaited()

    async def test_wrong_author_skipped(self, cog, mock_discord_message):
        """Message from a different user should not route."""
        from discord_grok.cogs.grok.tooling import ChatCompletionParameters, Conversation

        other_user = MagicMock()
        other_user.id = 999
        params = ChatCompletionParameters(
            model="grok-4.3",
            conversation_starter=other_user,
            channel_id=mock_discord_message.channel.id,
            conversation_id=111,
        )
        cog.conversations[111] = Conversation(params=params, prompt_cache_key="k")
        cog.handle_new_message_in_conversation = AsyncMock()

        await cog.on_message(mock_discord_message)

        cog.handle_new_message_in_conversation.assert_not_awaited()

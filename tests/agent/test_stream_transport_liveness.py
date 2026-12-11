"""SSE comment keepalives must count as stream liveness.

The OpenAI SDK decodes ``: keepalive`` comment frames into no completion chunk, so
stamping only decoded chunks let the stale-stream watchdog kill a healthy connection
that a gateway was keeping alive (#168301). The transport byte iterator is the one
place every frame passes through, comments included.
"""

from types import SimpleNamespace

from agent.chat_completion_helpers import _StreamingCall


class _FakeResponse:
    headers = {}
    status_code = 200

    def __init__(self, chunks):
        self._chunks = chunks

    def iter_bytes(self):
        yield from self._chunks


def _streaming_call():
    from run_agent import AIAgent

    agent = AIAgent(api_key="test-key", base_url="https://example.com/v1", model="test/model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.api_mode = "chat_completions"
    return _StreamingCall(agent, {"model": agent.model}, None)


def test_sse_comment_keepalive_refreshes_the_stale_clock():
    call = _streaming_call()
    response = _FakeResponse([b": keepalive\n\n", b'data: {"choices": []}\n\n'])
    call.last_chunk_time["t"] = 0.0

    call._chat_stream_created(SimpleNamespace(response=response))
    assert list(response.iter_bytes()) == [b": keepalive\n\n", b'data: {"choices": []}\n\n']

    assert call.last_chunk_time["t"] > 0.0

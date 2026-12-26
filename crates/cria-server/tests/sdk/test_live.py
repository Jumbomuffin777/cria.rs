"""A real model behind the server: `CRIA_URL=http://127.0.0.1:8080 python -m pytest tests/sdk`.

The questions are easy enough that any instruction-tuned model gets them right.
"""

import asyncio
import json

import anthropic
import openai
import pytest
from anthropic import beta_tool
from test_openai import user

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather of one city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
WEATHER_BLOCK = {
    "name": "get_weather",
    "description": "Current weather of one city.",
    "input_schema": WEATHER["function"]["parameters"],
}
CITIES = "What is the weather in Oslo and in Cairo right now? Look up both cities."
DEGREES = {"oslo": 3, "cairo": 31}


def chat(client, text, **more):
    messages = text if isinstance(text, list) else [user(text)]
    return client.chat.completions.create(model="m", messages=messages, **{"max_tokens": 1500, **more})


def text_of(message):
    return "".join(b.text for b in message.content if b.type == "text")


def test_effort(gpt):
    for effort, thinks in [("none", False), ("low", True), ("high", True)]:
        answer = chat(gpt, "What is the capital of France? Answer in one word.", reasoning_effort=effort)
        message = answer.choices[0].message
        assert "Paris" in message.content and answer.choices[0].finish_reason == "stop"
        assert bool(getattr(message, "reasoning_content", None)) == thinks
        # With little effort, a thought can be as short as five tokens.
        assert (answer.usage.completion_tokens_details.reasoning_tokens > 0) == thinks


def test_stream(gpt, claude):
    ask = "Write one sentence about Zürich that has an emoji and the word 東京 in it."
    stream = chat(gpt, ask, stream=True, reasoning_effort="none", stream_options={"include_usage": True})
    parts = [c.choices[0].delta.content or "" for c in stream if c.choices]
    text = "".join(parts)
    assert len(parts) > 5 and "東京" in text and "\ufffd" not in text
    with claude.messages.stream(model="m", max_tokens=1500, messages=[user(ask)]) as stream:
        text = "".join(stream.text_stream)
        message = stream.get_final_message()
    assert "東京" in text and text == text_of(message)
    assert message.content[0].type == "thinking" and message.stop_reason == "end_turn"


def test_limits(gpt, claude):
    count = "Count from 1 to 20, separated by commas."
    answer = chat(gpt, count, stop=["7"], reasoning_effort="none", temperature=0).choices[0]
    assert answer.finish_reason == "stop" and "6" in answer.message.content and "7" not in answer.message.content
    answer = chat(gpt, count, max_tokens=5, reasoning_effort="none")
    assert (answer.choices[0].finish_reason, answer.usage.completion_tokens) == ("length", 5)
    off = {"type": "disabled"}
    message = claude.messages.create(
        model="m", max_tokens=100, messages=[user(count)], stop_sequences=["9"], thinking=off
    )
    assert (message.stop_reason, message.stop_sequence) == ("stop_sequence", "9")


@pytest.mark.parametrize("effort", ["none", "high"])
def test_tools(gpt, effort):
    messages = [user(CITIES)]
    answer = chat(gpt, messages, tools=[WEATHER], reasoning_effort=effort, temperature=0.2)
    message = answer.choices[0].message
    assert answer.choices[0].finish_reason == "tool_calls"
    calls = {json.loads(c.function.arguments)["city"].split(",")[0].lower(): c for c in message.tool_calls}
    assert set(calls) == set(DEGREES)
    messages.append(message)
    for city, call in calls.items():
        content = json.dumps({"celsius": DEGREES[city], "sky": "clear"})
        messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
    answer = chat(gpt, messages, tools=[WEATHER], reasoning_effort=effort, temperature=0.2)
    text = answer.choices[0].message.content
    assert answer.choices[0].finish_reason == "stop" and "31" in text and "3" in text.replace("31", "")


@pytest.mark.parametrize("effort", ["none", "low"])
def test_required_tools(gpt, effort):
    def ask(choice):
        answer = chat(gpt, "Hello, I like Rome!", tools=[WEATHER], tool_choice=choice, reasoning_effort=effort)
        [call] = answer.choices[0].message.tool_calls[:1]
        return call.function

    for choice in ["required", {"type": "function", "function": {"name": "get_weather"}}]:
        call = ask(choice)
        assert call.name == "get_weather" and "Rome" in json.loads(call.arguments)["city"]
    answer = chat(gpt, CITIES, tools=[WEATHER], tool_choice="none", reasoning_effort=effort)
    assert not answer.choices[0].message.tool_calls


def test_tool_runner(claude):
    asked = []

    @beta_tool
    def get_weather(city: str) -> str:
        """Current weather of one city."""
        asked.append(city.split(",")[0].lower())
        return f"{DEGREES[asked[-1]]} degrees Celsius, clear sky"

    runner = claude.beta.messages.tool_runner(
        model="m", max_tokens=2000, messages=[user(CITIES)], tools=[get_weather], stream=True
    )
    message = runner.until_done()
    assert sorted(asked) == sorted(DEGREES)
    assert "31" in text_of(message) and message.stop_reason == "end_turn"


def test_a_conversation_is_read_once(gpt, claude):
    article = " ".join(f"Item {i} costs {i * 7 % 50} dollars." for i in range(150))
    messages = [user(f"{article}\n\nHow much does item 33 cost? Answer with the number only.")]
    first = chat(gpt, messages, reasoning_effort="none", temperature=0)
    assert "31" in first.choices[0].message.content
    messages += [first.choices[0].message, user("And item 12?")]
    second = chat(gpt, messages, reasoning_effort="none", temperature=0)
    assert "34" in second.choices[0].message.content
    usage = second.usage
    assert usage.prompt_tokens - usage.prompt_tokens_details.cached_tokens < 80
    # The other API writes the same prompt, so it finds the same cache.
    plain = [{"role": m["role"], "content": m["content"]} if isinstance(m, dict) else
             {"role": "assistant", "content": m.content} for m in messages]
    message = claude.messages.create(model="m", max_tokens=50, messages=plain, thinking={"type": "disabled"})
    assert "34" in text_of(message) and message.usage.input_tokens < 80


def test_many_at_once(url):
    async def openai_side(client, a, b):
        ask = f"What is {a} + {b}? Answer with the number only."
        answer = await client.chat.completions.create(
            model="m", messages=[user(ask)], reasoning_effort="none", max_tokens=20
        )
        return str(a + b) in answer.choices[0].message.content

    async def anthropic_side(client, a, b):
        ask = f"What is {a} + {b}? Answer with the number only."
        async with client.messages.stream(model="m", max_tokens=600, messages=[user(ask)]) as stream:
            return str(a + b) in text_of(await stream.get_final_message())

    async def run():
        async with (
            openai.AsyncOpenAI(base_url=f"{url}/v1", api_key="none") as gpt,
            anthropic.AsyncAnthropic(base_url=url, api_key="none") as claude,
        ):
            sums = [(17 * i + 3, 11 * i + 8) for i in range(6)]
            return await asyncio.gather(
                *(openai_side(gpt, a, b) for a, b in sums), *(anthropic_side(claude, a, b) for a, b in sums)
            )

    assert all(asyncio.run(run()))

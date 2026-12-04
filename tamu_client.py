"""TAMU gateway client (Claude Sonnet) implementing the LLMClient interface.

Environment variables (nothing is hard-coded):
    TAMU_BASE_URL   e.g. https://chat.tamu.ai/api
    TAMU_API_KEY    your TAMU API key
    CF_COOKIE       the CF_Authorization cookie. Either the bare eyJ... value or the
                    full "CF_Authorization=eyJ..." string; both work.
    TAMU_MODEL      e.g. "protected.Claude Sonnet 4.5"

Optional overrides:
    TAMU_TEMPERATURE  default 1.0  (the gateway requires 1 for Claude thinking models;
                                    the temperature the engine asks for is ignored unless
                                    TAMU_HONOR_TEMPERATURE=1)
    TAMU_MAX_TOKENS   default 16384 (must exceed the thinking budget, so the engine's small
                                    max_tokens hints are NOT passed through)

The cookie expires periodically; if calls start failing with auth errors, refresh CF_COOKIE.
"""
import os

import openai

import config  # noqa: F401  (loads the .env file before any variable is read)

from llm_client import LLMClient


def _require(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"Environment variable {name} is not set (see tamu_client.py docstring).")
    return v


class TAMUClient(LLMClient):
    def __init__(self):
        cookie = _require("CF_COOKIE").strip()
        if not cookie.startswith("CF_Authorization="):
            cookie = f"CF_Authorization={cookie}"
        self.model = _require("TAMU_MODEL")
        self.temperature = float(os.getenv("TAMU_TEMPERATURE", "1.0"))
        self.max_tokens = int(os.getenv("TAMU_MAX_TOKENS", "16384"))
        self.honor_temperature = os.getenv("TAMU_HONOR_TEMPERATURE") == "1"
        self._usage_ok = os.getenv("TAMU_USAGE", "1") == "1"   # set TAMU_USAGE=0 to never send stream_options
        self.client = openai.OpenAI(
            base_url=_require("TAMU_BASE_URL"),
            api_key=_require("TAMU_API_KEY"),
            default_headers={"Cookie": cookie},
        )

    def complete(self, system: str, user: str, max_tokens: int = 64,
                 temperature: float = 0.0) -> str:
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=temperature if self.honor_temperature else self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )
        if self._usage_ok:            # ask the gateway to report token usage (used for $ accounting)
            kwargs["stream_options"] = {"include_usage": True}
        try:
            response = self.client.chat.completions.create(**kwargs)
        except openai.BadRequestError:
            if not self._usage_ok:
                raise
            self._usage_ok = False    # gateway rejects stream_options: fall back to estimated tokens
            kwargs.pop("stream_options", None)
            response = self.client.chat.completions.create(**kwargs)
        text, self.last_usage = "", None
        for chunk in response:
            u = getattr(chunk, "usage", None)
            if u is not None and getattr(u, "prompt_tokens", None) is not None:
                self.last_usage = (u.prompt_tokens, u.completion_tokens or 0)
            if chunk.choices and chunk.choices[0].delta.content:
                text += chunk.choices[0].delta.content
        return text


if __name__ == "__main__":
    # Smoke test: python tamu_client.py   (makes exactly one API call)
    print(TAMUClient().complete("Answer briefly.", "What is a Nash equilibrium? One sentence."))
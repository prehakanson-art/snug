"""Model providers for the agent loop.

* ``anthropic`` (default) -- Claude through the official ``anthropic`` SDK (``pip install snug[agent]``).
  Credentials: ``ant auth login`` or ``ANTHROPIC_API_KEY``. Streams each turn (tool inputs can be whole files),
  validates tool inputs before they run, keeps the conversation append-only (thinking blocks replayed unchanged),
  caches the prompt prefix, and opts into server-side refusal fallbacks.
* everything else speaks the OpenAI chat-completions protocol with tool calling (plain HTTP, no extra package):
  ``chatgpt`` (OpenAI, ``$OPENAI_API_KEY``), ``kimi`` (Moonshot, ``$MOONSHOT_API_KEY``), ``deepseek``,
  ``openrouter``, ``groq``, ``together``, ``mistral``, ``gemini`` (each with its own key variable, see PRESETS),
  ``local`` (finds Ollama / LM Studio / llama.cpp / vLLM / ``snug serve`` on this machine), the individual local
  servers (``ollama``, ``lmstudio``, ``llamacpp``, ``vllm``), and ``openai`` = any other compatible server via
  ``--base-url`` (+ ``--api-key-env``). With no ``--agent-model`` the server's model list decides: a local server
  with one model loaded just works; a hosted one prints the models to choose from.

A provider keeps its own transcript and exposes: ``start(system, tools, user)``, ``next() -> Turn``,
``add_results([(call_id, text, is_error)])``.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Call:
    id: str
    name: str
    input: dict | None
    invalid: str | None = None       # set when the input could not be parsed / was cut off


@dataclass
class Turn:
    text: str
    calls: list = field(default_factory=list)
    stop: str = ""                   # end_turn | tool_use | max_tokens | refusal | error
    usage: dict = field(default_factory=dict)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", max_tokens: int = 64000):
        try:
            import anthropic
        except ImportError as e:
            raise SystemExit("the Claude provider needs the anthropic package: `uv sync --extra agent` "
                             "(or `pip install anthropic`), or use --provider openai with a local model") from e
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.messages: list = []

    def start(self, system: str, tools: list[dict], user: str):
        self.system = [{"type": "text", "text": system}]
        # stable prefix: tools then system; stream tool inputs as they are generated
        self.tools = [dict(t, eager_input_streaming=True) for t in tools]
        self.messages = [{"role": "user", "content": user}]

    def next(self) -> Turn:
        a = self.anthropic
        for attempt in range(3):
            try:
                with self.client.beta.messages.stream(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=self.system,
                    tools=self.tools,
                    messages=self.messages,
                    output_config={"effort": self.effort},
                    cache_control={"type": "ephemeral"},
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                ) as stream:
                    msg = stream.get_final_message()
                break
            except ValueError:            # tool-input JSON the SDK could not parse at all: ask again
                if attempt == 2:
                    raise
                continue
            except a.AuthenticationError as e:
                raise SystemExit("Claude credentials missing or invalid: run `ant auth login` "
                                 "(or set ANTHROPIC_API_KEY)") from e
        # append the assistant turn exactly as returned (append-only history)
        self.messages.append({"role": "assistant", "content": msg.content})
        text = "".join(b.text for b in msg.content if b.type == "text")
        calls = []
        for b in msg.content:
            if b.type == "tool_use":
                bad = None
                if msg.stop_reason == "max_tokens":
                    bad = "tool input was cut off at max_tokens; send it again in smaller pieces"
                calls.append(Call(b.id, b.name, b.input if isinstance(b.input, dict) else None, bad))
        u = msg.usage
        usage = dict(input=u.input_tokens, output=u.output_tokens,
                     cache_read=getattr(u, "cache_read_input_tokens", 0) or 0,
                     cache_write=getattr(u, "cache_creation_input_tokens", 0) or 0)
        return Turn(text, calls, msg.stop_reason or "", usage)

    def add_results(self, results: list[tuple[str, str, bool]]):
        # every result of the turn goes back in one user message
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": cid, "content": txt, "is_error": err} for cid, txt, err in results]})

    def nudge(self, text: str):
        self.messages.append({"role": "user", "content": text})


class OpenAICompatProvider:
    """Chat-completions with tools over plain HTTP (local or hosted, any model that supports tool calls)."""

    name = "openai"

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:8000/v1", api_key: str | None = None,
                 max_tokens: int = 16000, temperature: float | None = 0.2, name: str = "openai",
                 key_env: str | None = None, max_tokens_field: str = "max_tokens"):
        self.model, self.base, self.name = model, base_url.rstrip("/"), name
        self.key_env = key_env
        self.key = api_key or "none"
        self.max_tokens, self.temperature, self.mt_field = max_tokens, temperature, max_tokens_field
        self.keep_reasoning = True
        self.messages: list = []

    def start(self, system, tools, user):
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                         "parameters": t["input_schema"]}} for t in tools]
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise ProviderHTTPError(e.code, e.read().decode(errors="replace")[:2000]) from None
        except urllib.error.URLError as e:
            raise SystemExit(f"{self.name}: cannot reach {self.base} ({e.reason}). Is the server running?") from None

    def _body(self) -> dict:
        msgs = self.messages if self.keep_reasoning else [
            {k: v for k, v in m.items() if k != "reasoning_content"} for m in self.messages]
        b = {"model": self.model, "messages": msgs, "tools": self.tools, self.mt_field: self.max_tokens}
        if self.temperature is not None:
            b["temperature"] = self.temperature
        return b

    def next(self) -> Turn:
        # servers differ in what they accept; adapt once to the common 400s and carry on
        for _ in range(4):
            try:
                resp = self._post(self._body())
                break
            except ProviderHTTPError as e:
                t = e.body.lower()
                if e.code in (401, 403):
                    hint = f" (set ${self.key_env})" if self.key_env else ""
                    raise SystemExit(f"{self.name}: authentication failed{hint}: {e.body[:300]}") from None
                if e.code == 400 and "temperature" in t and self.temperature is not None:
                    self.temperature = None
                elif e.code == 400 and "max_tokens" in t and self.mt_field == "max_tokens":
                    self.mt_field = "max_completion_tokens"
                elif e.code == 400 and "max_completion_tokens" in t and self.mt_field != "max_tokens":
                    self.mt_field = "max_tokens"
                elif e.code == 400 and "reasoning_content" in t and self.keep_reasoning:
                    self.keep_reasoning = False
                elif e.code == 404 and "model" in t:
                    raise SystemExit(f"{self.name}: model {self.model!r} not found: {e.body[:300]}") from None
                else:
                    raise SystemExit(f"{self.name}: HTTP {e.code}: {e.body[:600]}") from None
        else:
            raise SystemExit(f"{self.name}: the server kept rejecting the request")
        ch = resp["choices"][0]
        m = ch["message"]
        # thinking models (Kimi, DeepSeek, Qwen via some servers) return reasoning_content; tool-calling turns
        # must hand it back on the next request, so keep it (stripped again if a server refuses it)
        self.messages.append({k: v for k, v in m.items()
                              if k in ("role", "content", "tool_calls", "reasoning_content") and v is not None})
        calls = []
        for tc in m.get("tool_calls") or []:
            raw = tc["function"].get("arguments") or "{}"
            try:
                args, bad = json.loads(raw), None
            except json.JSONDecodeError:
                args, bad = None, f"INVALID_JSON: {raw[:500]}"
            calls.append(Call(tc["id"], tc["function"]["name"], args, bad))
        stop = {"tool_calls": "tool_use", "length": "max_tokens", "stop": "end_turn"}.get(ch.get("finish_reason"), "")
        u = resp.get("usage") or {}
        return Turn(m.get("content") or "", calls, stop,
                    dict(input=u.get("prompt_tokens", 0), output=u.get("completion_tokens", 0)))

    def add_results(self, results):
        for cid, txt, err in results:
            self.messages.append({"role": "tool", "tool_call_id": cid, "content": ("ERROR: " if err else "") + txt})

    def nudge(self, text: str):
        self.messages.append({"role": "user", "content": text})


class ProviderHTTPError(Exception):
    def __init__(self, code: int, body: str):
        super().__init__(f"HTTP {code}: {body[:200]}")
        self.code, self.body = code, body


# OpenAI-compatible endpoints: (base URL, API-key variable, default temperature, max-tokens field)
PRESETS = {
    "chatgpt":    ("https://api.openai.com/v1", "OPENAI_API_KEY", None, "max_completion_tokens"),
    "kimi":       ("https://api.moonshot.ai/v1", "MOONSHOT_API_KEY", 0.6, "max_tokens"),
    "deepseek":   ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", None, "max_tokens"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", None, "max_tokens"),
    "groq":       ("https://api.groq.com/openai/v1", "GROQ_API_KEY", 0.2, "max_tokens"),
    "together":   ("https://api.together.xyz/v1", "TOGETHER_API_KEY", 0.2, "max_tokens"),
    "mistral":    ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", 0.2, "max_tokens"),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", None, "max_tokens"),
    "ollama":     ("http://127.0.0.1:11434/v1", None, 0.2, "max_tokens"),
    "lmstudio":   ("http://127.0.0.1:1234/v1", None, 0.2, "max_tokens"),
    "llamacpp":   ("http://127.0.0.1:8080/v1", None, 0.2, "max_tokens"),
    "vllm":       ("http://127.0.0.1:8000/v1", None, 0.2, "max_tokens"),
    "openai":     (None, "OPENAI_API_KEY", 0.2, "max_tokens"),     # any compatible server: --base-url
}
LOCAL = ("ollama", "lmstudio", "llamacpp", "vllm")
PROVIDERS = ["anthropic", "local", *PRESETS]
ALIASES = {"claude": "anthropic", "openai-compatible": "openai", "compat": "openai", "moonshot": "kimi",
           "lm-studio": "lmstudio", "llama.cpp": "llamacpp", "gpt": "chatgpt"}


def list_models(base: str, key: str | None, timeout: float = 5.0) -> list[str]:
    req = urllib.request.Request(base.rstrip("/") + "/models",
                                 headers={"Authorization": f"Bearer {key or 'none'}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return [m.get("id") for m in data.get("data", []) if m.get("id")]


def _find_local() -> tuple[str, str, list[str]]:
    tried = []
    for name in LOCAL:
        base = PRESETS[name][0]
        try:
            return name, base, list_models(base, None, timeout=1.5)
        except Exception:
            tried.append(f"{name} {base}")
    raise SystemExit("--provider local: no local model server answered. Start one of: Ollama (`ollama serve`), "
                     "LM Studio (Developer > Start server), llama.cpp (`llama-server -m model.gguf --jinja`), "
                     "vLLM, or `snug serve`; or pass --base-url. Tried: " + "; ".join(tried))


def make(provider: str, model: str | None, base_url: str | None, effort: str = "high",
         api_key_env: str | None = None):
    provider = ALIASES.get(provider, provider)
    if provider == "anthropic":
        return AnthropicProvider(model or "claude-opus-5-5", effort=effort)
    models = None
    if provider == "local" and not base_url:
        provider, base_url, models = _find_local()
    elif provider == "local":
        provider = "openai"
    if provider not in PRESETS:
        raise SystemExit(f"unknown provider {provider!r}; one of: {', '.join(PROVIDERS)}")
    base, key_env, temp, mt_field = PRESETS[provider]
    base = base_url or base
    if not base:
        raise SystemExit(f"--provider {provider} needs --base-url (the server's /v1 URL)")
    key_env = api_key_env or key_env
    key = os.environ.get(key_env) if key_env else None
    hosted = not base.startswith(("http://127.", "http://localhost", "http://0.0.0.0", "http://[::1]"))
    if hosted and key_env and not key:
        raise SystemExit(f"--provider {provider}: set ${key_env} to your API key (or pass --api-key-env NAME)")
    if not model:
        try:
            models = models if models is not None else list_models(base, key)
        except Exception as e:
            raise SystemExit(f"--provider {provider}: pass --agent-model (could not list models at {base}: {e})")
        if len(models) == 1 or (models and not hosted):
            model = models[0]
        else:
            shown = ", ".join(models[:40]) + (" ..." if len(models) > 40 else "")
            raise SystemExit(f"--provider {provider}: choose a model with --agent-model. Available: {shown or 'none'}")
    return OpenAICompatProvider(model, base, api_key=key, temperature=temp, name=provider, key_env=key_env,
                                max_tokens_field=mt_field)

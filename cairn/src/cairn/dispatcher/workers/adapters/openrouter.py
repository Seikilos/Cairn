from __future__ import annotations

from cairn.dispatcher.config import OPENROUTER_DEFAULT_BASE_URL, WorkerConfig
from cairn.dispatcher.workers.adapters.pi import PiDriver, PiProviderSettings


class OpenRouterDriver(PiDriver):
    """Runs the pi agent against OpenRouter's OpenAI-compatible chat/completions API.

    OpenRouter routes to many upstream models (e.g. ``deepseek/deepseek-v4-flash``), so this
    is pi with the provider preconfigured: only a model slug and an API key are needed. The
    provider is always injected, in local mode too, because a host pi install has no
    OpenRouter config of its own.
    """

    type_name = "openrouter"

    @property
    def uses_host_config(self) -> bool:
        return False

    def provider_settings(self, worker: WorkerConfig) -> PiProviderSettings:
        env = worker.env
        return PiProviderSettings(
            model=env["OPENROUTER_MODEL"],
            base_url=(env.get("OPENROUTER_BASE_URL") or OPENROUTER_DEFAULT_BASE_URL).rstrip("/"),
            api="openai-completions",
            api_key=env["OPENROUTER_API_KEY"],
            context_window=env.get("OPENROUTER_MODEL_CONTEXT_WINDOW"),
        )

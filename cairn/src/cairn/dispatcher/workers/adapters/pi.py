from __future__ import annotations

import json
from pathlib import PurePosixPath
from dataclasses import dataclass
from typing import Any

from cairn.dispatcher.config import WorkerConfig
from cairn.dispatcher.workers.base import DriverResult, WorkerDriver
from cairn.dispatcher.workers.health import HealthResult, http_ping, proxies_from_env


@dataclass(slots=True, frozen=True)
class PiProviderSettings:
    model: str
    base_url: str
    api: str
    api_key: str
    context_window: str | None = None


class PiDriver(WorkerDriver):
    type_name = "pi"

    def __init__(self, local: bool = False):
        self.local = local

    def local_binary(self) -> str | None:
        return "pi"

    @property
    def uses_host_config(self) -> bool:
        """True when pi should run with its own host configuration instead of an injected
        cairn provider. Plain pi does so in local mode; provider-specific subclasses never do."""
        return self.local

    @property
    def _shell_flag(self) -> str:
        # Local mode must not use a login shell: `sh -l` re-sources /etc/profile, which resets
        # PATH and drops user install dirs (nvm, volta, npm prefix...), so `pi` is not found
        # even though the dispatcher found it on its own PATH at startup.
        return "-c" if self.local else "-lc"

    def provider_settings(self, worker: WorkerConfig) -> PiProviderSettings:
        """Map the worker's env to the provider pi is configured with. Subclasses that wrap
        pi for a specific provider (e.g. OpenRouter) override this."""
        env = worker.env
        return PiProviderSettings(
            model=env["PI_MODEL"],
            base_url=env["PI_BASE_URL"],
            api=env["PI_PROVIDER_API"],
            api_key=env["PI_API_KEY"],
            context_window=env.get("PI_MODEL_CONTEXT_WINDOW"),
        )

    def check_health(self, worker: WorkerConfig, *, timeout: float) -> HealthResult:
        settings = self.provider_settings(worker)
        base = settings.base_url.rstrip("/")
        model = settings.model
        api = settings.api
        proxies = proxies_from_env(worker.env)
        headers = {"Authorization": f"Bearer {settings.api_key}", "content-type": "application/json"}
        if "anthropic" in api:
            return http_ping(
                f"{base}/v1/messages",
                headers={**headers, "anthropic-version": "2023-06-01"},
                json_body={"model": model, "max_tokens": 10, "messages": [{"role": "user", "content": "ping"}]},
                timeout=timeout,
                proxies=proxies,
            )
        if "responses" in api:
            return http_ping(
                f"{base}/responses",
                headers=headers,
                json_body={"model": model, "input": [{"role": "user", "content": "ping"}], "stream": False},
                timeout=timeout,
                proxies=proxies,
            )
        # openai-completions and anything else: OpenAI-compatible chat/completions
        return http_ping(
            f"{base}/chat/completions",
            headers=headers,
            json_body={"model": model, "max_tokens": 10, "messages": [{"role": "user", "content": "ping"}]},
            timeout=timeout,
            proxies=proxies,
        )

    def describe_health(self, worker: WorkerConfig) -> str:
        settings = self.provider_settings(worker)
        return f"POST {settings.base_url} (api={settings.api}, model={settings.model})"

    def build_execute(self, worker: WorkerConfig, prompt: str, session: str | None) -> DriverResult:
        if self.uses_host_config:
            return DriverResult(argv=self._local_argv(worker, prompt, session), session=session)
        argv = [
            "--provider",
            "cairn",
            "--model",
            self.provider_settings(worker).model,
            "--mode",
            "json",
            "--session-dir",
            self._session_dir(worker),
        ]
        if session:
            argv.extend(["--session", session])
        argv.extend(["-p", prompt])
        return DriverResult(argv=self._wrap_with_models(worker, argv), session=session)

    def build_conclude(self, worker: WorkerConfig, prompt: str, session: str) -> list[str]:
        if self.uses_host_config:
            return self._local_argv(worker, prompt, session)
        argv = [
            "--provider",
            "cairn",
            "--model",
            self.provider_settings(worker).model,
            "--mode",
            "json",
            "--session-dir",
            self._session_dir(worker),
            "--session",
            session,
            "-p",
            prompt,
        ]
        return self._wrap_with_models(worker, argv)

    def _local_argv(self, worker: WorkerConfig, prompt: str, session: str | None) -> list[str]:
        # Native pi: no models.json injection and no --provider/--model overrides, so pi uses
        # its own host configuration. A tiny sh wrapper just ensures the session dir exists.
        session_dir = self._session_dir(worker)
        pi_argv = [
            "--mode",
            "json",
            "--session-dir",
            session_dir,
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--no-context-files",
            "--tools",
            "read,write,edit,bash,grep,find,ls",
        ]
        if session:
            pi_argv.extend(["--session", session])
        pi_argv.extend(["-p", prompt])
        script = 'sdir="$1"\nshift\nmkdir -p "$sdir"\nexec pi "$@"\n'
        return ["/bin/sh", self._shell_flag, script, "--", session_dir, *pi_argv]

    def extract_session(self, session: str | None, stdout: str, stderr: str) -> str | None:
        if session:
            return session
        for event in self._iter_events(stdout):
            if event.get("type") != "session":
                continue
            session_id = event.get("id")
            if isinstance(session_id, str) and session_id:
                return session_id
        return None

    def extract_response_text(self, stdout: str, stderr: str) -> str:
        assistant_message: dict[str, Any] | None = None
        for event in self._iter_events(stdout):
            event_type = event.get("type")
            if event_type == "turn_end":
                message = event.get("message")
                if isinstance(message, dict) and message.get("role") == "assistant":
                    assistant_message = message
            elif event_type == "agent_end":
                messages = event.get("messages")
                if isinstance(messages, list):
                    for message in reversed(messages):
                        if isinstance(message, dict) and message.get("role") == "assistant":
                            assistant_message = message
                            break
        if assistant_message is None:
            return stdout
        content = assistant_message.get("content")
        if not isinstance(content, list):
            return stdout
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "text":
                continue
            text = item.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        return "\n".join(parts).strip() or stdout

    def _wrap_with_models(self, worker: WorkerConfig, pi_argv: list[str], *, enable_tools: bool = True) -> list[str]:
        script = (
            'agent_dir="$1"\n'
            'models_json="$2"\n'
            "shift 2\n"
            'mkdir -p "$agent_dir"\n'
            'mkdir -p "$agent_dir/sessions"\n'
            'printf "%s" "$models_json" > "$agent_dir/models.json"\n'
            'exec env PI_CODING_AGENT_DIR="$agent_dir" pi "$@"\n'
        )
        argv = [
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--no-context-files",
        ]
        if enable_tools:
            argv.extend(["--tools", "read,write,edit,bash,grep,find,ls"])
        return [
            "/bin/sh",
            self._shell_flag,
            script,
            "--",
            self._agent_dir(worker),
            self._models_json(worker),
            *argv,
            *pi_argv,
        ]

    @staticmethod
    def _agent_dir(worker: WorkerConfig) -> str:
        return str(PurePosixPath("/tmp/cairn-pi") / worker.name)

    @staticmethod
    def _session_dir(worker: WorkerConfig) -> str:
        return str(PurePosixPath(PiDriver._agent_dir(worker)) / "sessions")

    @staticmethod
    def _iter_events(stdout: str) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                events.append(payload)
        return events

    def _models_json(self, worker: WorkerConfig) -> str:
        settings = self.provider_settings(worker)
        model: dict[str, Any] = {
            "id": settings.model,
            "name": settings.model,
        }
        if settings.context_window:
            model["contextWindow"] = int(settings.context_window)

        provider: dict[str, Any] = {
            "baseUrl": settings.base_url,
            "api": settings.api,
            "apiKey": settings.api_key,
            "models": [model],
        }
        payload = {"providers": {"cairn": provider}}
        return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))

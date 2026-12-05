from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from cairn.dispatcher.config import DispatchConfig, WorkerConfig, validate_prompt_resources
from cairn.dispatcher.workers.adapters.codex import CodexDriver
from cairn.dispatcher.workers.adapters.openrouter import OpenRouterDriver
from cairn.dispatcher.workers.adapters.pi import PiDriver

from conftest import make_config


def test_dispatch_config_merges_common_env_with_worker_override() -> None:
    payload = make_config().model_dump()
    payload["common_env"] = {"SHARED": "common", "OVERRIDE": "common"}
    payload["workers"][0]["env"] = {"OVERRIDE": "worker"}

    config = DispatchConfig.model_validate(payload)

    assert config.workers[0].env["SHARED"] == "common"
    assert config.workers[0].env["OVERRIDE"] == "worker"


def test_dispatch_config_defaults_worker_healthcheck_and_rejects_unknown_mode() -> None:
    payload = make_config().model_dump()
    payload["runtime"].pop("worker_healthcheck")

    assert DispatchConfig.model_validate(payload).runtime.worker_healthcheck == "startup_only"

    payload["runtime"]["worker_healthcheck"] = "sometimes"
    with pytest.raises(ValidationError):
        DispatchConfig.model_validate(payload)


def test_dispatch_config_rejects_duplicate_workers_and_excess_project_parallelism() -> None:
    payload = make_config().model_dump()
    payload["workers"].append(dict(payload["workers"][0]))
    with pytest.raises(ValidationError, match="worker names must be unique"):
        DispatchConfig.model_validate(payload)

    payload = make_config().model_dump()
    payload["runtime"]["max_project_workers"] = 3
    with pytest.raises(ValidationError, match="max_project_workers cannot exceed max_workers"):
        DispatchConfig.model_validate(payload)


def test_pi_worker_rejects_invalid_context_window() -> None:
    with pytest.raises(ValidationError, match="PI_MODEL_CONTEXT_WINDOW must be greater than 0"):
        WorkerConfig.model_validate(
            {
                "name": "pi",
                "type": "pi",
                "task_types": ["explore"],
                "max_running": 1,
                "priority": 0,
                "env": {
                    "PI_MODEL": "model",
                    "PI_BASE_URL": "http://api",
                    "PI_API_KEY": "secret",
                    "PI_PROVIDER_API": "openai-completions",
                    "PI_MODEL_CONTEXT_WINDOW": "0",
                },
            }
        )


def test_mock_worker_rejects_unknown_phase_configuration() -> None:
    with pytest.raises(ValidationError, match="unsupported mock env keys"):
        WorkerConfig.model_validate(
            {
                "name": "mock",
                "type": "mock",
                "task_types": ["explore"],
                "max_running": 1,
                "priority": 0,
                "env": {"MOCK_UNKNOWN": "{}"},
            }
        )


def test_bundled_prompt_groups_have_required_placeholders() -> None:
    validate_prompt_resources("default")
    validate_prompt_resources("mock")


def test_pi_driver_models_json_and_execute_argv_include_context_window_and_tools() -> None:
    worker = WorkerConfig.model_validate(
        {
            "name": "pi-worker",
            "type": "pi",
            "task_types": ["explore"],
            "max_running": 1,
            "priority": 0,
            "env": {
                "PI_MODEL": "model",
                "PI_BASE_URL": "http://api",
                "PI_API_KEY": "secret",
                "PI_PROVIDER_API": "openai-completions",
                "PI_MODEL_CONTEXT_WINDOW": "131072",
            },
        }
    )

    result = PiDriver().build_execute(worker, "prompt", None)
    models = json.loads(result.argv[5])

    assert models["providers"]["cairn"]["models"][0]["contextWindow"] == 131072
    assert "--tools" in result.argv
    assert result.argv[-2:] == ["-p", "prompt"]


def test_codex_driver_execute_argv_passes_model_endpoint_and_prompt() -> None:
    worker = WorkerConfig.model_validate(
        {
            "name": "codex",
            "type": "codex",
            "task_types": ["reason"],
            "max_running": 1,
            "priority": 0,
            "env": {
                "CODEX_MODEL": "gpt-test",
                "CODEX_BASE_URL": "http://api/v1",
                "OPENAI_API_KEY": "secret",
            },
        }
    )

    argv = CodexDriver().build_execute(worker, "prompt", None).argv

    assert "--model" in argv
    assert "gpt-test" in argv
    assert 'model_providers.cairn.base_url="http://api/v1"' in argv
    assert argv[-2:] == ["--", "prompt"]


def _openrouter_worker(env: dict[str, str]) -> WorkerConfig:
    return WorkerConfig.model_validate(
        {"name": "or-worker", "type": "openrouter", "task_types": ["explore"], "max_running": 1, "priority": 0, "env": env}
    )


def test_openrouter_driver_injects_openrouter_provider_with_default_base_url() -> None:
    worker = _openrouter_worker(
        {
            "OPENROUTER_MODEL": "deepseek/deepseek-v4-flash",
            "OPENROUTER_API_KEY": "sk-or-test",
            "OPENROUTER_MODEL_CONTEXT_WINDOW": "1048576",
        }
    )

    result = OpenRouterDriver().build_execute(worker, "prompt", None)
    provider = json.loads(result.argv[5])["providers"]["cairn"]

    assert provider["baseUrl"] == "https://openrouter.ai/api/v1"
    assert provider["api"] == "openai-completions"
    assert provider["apiKey"] == "sk-or-test"
    assert provider["models"][0]["id"] == "deepseek/deepseek-v4-flash"
    assert provider["models"][0]["contextWindow"] == 1048576
    assert result.argv[result.argv.index("--model") + 1] == "deepseek/deepseek-v4-flash"
    assert result.argv[-2:] == ["-p", "prompt"]

    conclude = OpenRouterDriver().build_conclude(worker, "wrap up", "sess-1")
    assert conclude[conclude.index("--session") + 1] == "sess-1"
    assert conclude[-2:] == ["-p", "wrap up"]


def test_openrouter_driver_honours_base_url_override() -> None:
    worker = _openrouter_worker(
        {"OPENROUTER_MODEL": "m", "OPENROUTER_API_KEY": "k", "OPENROUTER_BASE_URL": "http://proxy/api/v1/"}
    )

    provider = json.loads(OpenRouterDriver().build_execute(worker, "p", None).argv[5])["providers"]["cairn"]

    assert provider["baseUrl"] == "http://proxy/api/v1"


def test_openrouter_worker_requires_model_and_key_in_both_modes() -> None:
    payload = make_config().model_dump()
    payload["workers"] = [
        {"name": "or", "type": "openrouter", "task_types": ["explore"], "max_running": 1, "priority": 0, "env": {}}
    ]
    with pytest.raises(ValidationError, match="missing env keys: OPENROUTER_MODEL, OPENROUTER_API_KEY"):
        DispatchConfig.model_validate(payload)

    payload["runtime"]["execution"] = "local"
    with pytest.raises(ValidationError, match="missing env keys: OPENROUTER_MODEL, OPENROUTER_API_KEY"):
        DispatchConfig.model_validate(payload)


def test_openrouter_worker_rejects_invalid_context_window() -> None:
    with pytest.raises(ValidationError, match="OPENROUTER_MODEL_CONTEXT_WINDOW must be an integer"):
        _openrouter_worker({"OPENROUTER_MODEL": "m", "OPENROUTER_API_KEY": "k", "OPENROUTER_MODEL_CONTEXT_WINDOW": "big"})

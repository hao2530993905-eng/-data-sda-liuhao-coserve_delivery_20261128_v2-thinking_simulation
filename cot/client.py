"""读取生成和审核配置。模型连接、工具和会话由 Codex CLI 管理。"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from urllib.parse import urlsplit

from . import log
from .harness import CallError, run_codex

HARNESSES = ("codex",)


def read_env(path: Path) -> dict[str, str]:
    """只读取键值，不执行 env 文件里的命令。"""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


@dataclass(frozen=True)
class ChatClient:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    harness = "codex"
    timeout: int = 600
    max_output_tokens: int | None = None
    reasoning_effort: str = ""
    response_format: str = "json_object"
    ca_bundle: str | None = None
    verbosity: str = ""
    tokenizer_tool: bool = False

    @classmethod
    def from_env(cls, path: Path, *, harness=None, timeout=600, max_output_tokens=None, review=False):
        config = read_env(path)
        provider = config.get("PROVIDER", "openai")
        harness = harness or config.get("HARNESS", cls.harness)
        if harness not in HARNESSES:
            raise ValueError("当前只支持官方 Codex CLI，请设置 HARNESS=codex")
        if max_output_tokens is None:
            max_output_tokens = int(config.get("OPENAI_MAX_OUTPUT_TOKENS", 0))
        if max_output_tokens < 0:
            raise ValueError("输出上限不能为负数")
        effort = config.get("OPENAI_REASONING_EFFORT", "")
        # 合成和审核分别读取各自的配置。文件未写时才取进程环境，显式留空则使用模型默认值。
        verbosity = config.get("OPENAI_VERBOSITY", os.getenv("OPENAI_VERBOSITY", "")).strip()
        if verbosity not in ("", "low", "medium", "high"):
            raise ValueError("OPENAI_VERBOSITY 可选 low、medium、high，或留空")
        if provider == "codex":
            # 账号模式让 CLI 使用本机登录状态。
            return cls("", "", config.get("CODEX_MODEL", ""), timeout, max_output_tokens or None,
                       effort, "text", verbosity=verbosity)
        if provider != "openai":
            raise ValueError("PROVIDER 只能是 openai 或 codex")

        # 保留原有 env 的键名。这里只读模型和服务配置，不拼接请求路径或请求体。
        values = {**os.environ, **config}
        key = values.get("OPENAI_API_KEY", "").strip()
        model = values.get("OPENAI_MODEL", "").strip()
        if not key or key.startswith(("YOUR_", "REPLACE_")):
            raise ValueError("请填写 OPENAI_API_KEY")
        if not model or model.startswith(("YOUR_", "REPLACE_")):
            raise ValueError("请填写 OPENAI_MODEL")
        url = values.get("OPENAI_BASE_URL", "").rstrip("/")
        parsed = urlsplit(url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
                or parsed.query or parsed.fragment):
            raise ValueError("请填写不含凭据、查询参数或片段的 OPENAI_BASE_URL")
        mode = config.get("OPENAI_RESPONSE_FORMAT", "json_object")
        if mode not in ("json_object", "plain", "text"):
            raise ValueError("OPENAI_RESPONSE_FORMAT 可选 json_object、text、plain")
        bundle = config.get("OPENAI_CA_BUNDLE")
        if bundle:
            bundle = str((path.parent / Path(bundle).expanduser()).resolve(strict=True))
        tokenizer_tool = not review and config.get("QWEN_TOKENIZER") == "1"
        return cls(key, url, model, timeout, max_output_tokens or None, effort,
                   "plain" if tokenizer_tool else mode, bundle, verbosity=verbosity, tokenizer_tool=tokenizer_tool)

    def settings(self):
        """原生会话与旧版转换器的检查点分开，密钥不进入缓存、日志和结果。"""
        settings = {"harness": self.harness, "connection": "native" if self.base_url else "codex-login",
                    "base_url": self.base_url, "model": self.model or "codex-default", "timeout": self.timeout,
                    "max_output_tokens": self.max_output_tokens, "reasoning_effort": self.reasoning_effort,
                    "response_format": self.response_format, "ca_bundle": self.ca_bundle}
        # 工具范围会影响模型的最终输出，旧版能调用子智能体的检查点不能混进新结果。
        settings["tools"] = ["count_qwen4_tokens"] if self.tokenizer_tool else []
        if self.verbosity:
            settings["verbosity"] = self.verbosity
        return settings

    def call(self, prompt, content):
        return run_codex(self, prompt, content)


def usage_total(attempts: list[dict]) -> dict:
    """接口的输出用量已包含推理 token，不能重复计数。"""
    usages = [item.get("usage") for item in attempts]
    known = all(isinstance(item, dict) and type(item.get("prompt_tokens")) is int
                and type(item.get("completion_tokens")) is int for item in usages)
    reported = [item for item in usages if isinstance(item, dict)]
    prompt = sum(item.get("prompt_tokens", 0) or 0 for item in reported)
    completion = sum(item.get("completion_tokens", 0) or 0 for item in reported)
    reasoning = [item.get("completion_tokens_details", {}).get("reasoning_tokens") for item in reported]
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "reasoning_tokens": sum(reasoning) if known and all(type(v) is int for v in reasoning) else None,
            "reported_total_tokens": prompt + completion, "total_tokens": prompt + completion if known else None,
            "complete": known, "attempts": len(attempts)}


def call_validated(client, prompt, content, parse, label, retries, stop):
    """网络重试由官方客户端处理。仅在最终输出不符合任务格式时重新发起任务。"""
    attempts = []
    for attempt in range(retries + 1):
        if stop.is_set():
            raise InterruptedError
        try:
            result = client.call(prompt, content)
        except CallError as error:
            raise RuntimeError(f"{label}：{error}") from None
        try:
            if "format_error" in result:
                raise ValueError(result["format_error"])
            value = parse(result["text"])
        except ValueError as error:
            if attempt == retries:
                raise RuntimeError(f"{label}：{error}") from None
            attempts.append({"status": "failed", "usage": result.get("usage")})
            log(f"{label} 输出格式不符，将重试：{str(error)[:180]}")
            stop.wait(min(2 ** (attempt + 1), 8))
        else:
            attempts.append({"status": "success", "usage": result.get("usage")})
            return value, result, attempts

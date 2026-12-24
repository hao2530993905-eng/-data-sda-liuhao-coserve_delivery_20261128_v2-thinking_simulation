"""只通过官方 Codex 发起模型会话。需要计数时使用支持自定义工具的 app-server。"""
import json
import mimetypes
import os
from pathlib import Path
import subprocess
import tempfile

from . import ROOT
from .token_tool import CallError, run_with_tokenizer


def command(client, folder, work, prompt, content):
    # 只读工作区里只有本次附件。任务正文由标准输入传入，避免超长轨迹超过命令行长度限制。
    if client.tokenizer_tool:
        cmd = ["codex", "app-server", "--listen", "stdio://"]
    else:
        cmd = ["codex", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
               "--sandbox", "read-only", "--json", "--output-last-message", str(folder / "answer")]
    # 轨迹中的动作只供阅读。关闭本地文件工具不会影响直接附带的图片。
    for feature in ("shell_tool", "multi_agent", "multi_agent_v2", "goals", "view_image", "image_generation"):
        cmd.extend(["--disable", feature])
    cmd.extend(["-c", 'web_search="disabled"', "-c", "analytics.enabled=false",
                "-c", "tools.experimental_request_user_input.enabled=false", "-c", "tools.update_plan.enabled=false"])
    # 会话在临时目录中启动，所以把项目安装的 Codex 放在搜索路径最前面。
    env = {"PATH": os.pathsep.join([str(ROOT / "node_modules/.bin"), os.environ["PATH"]]), "LANG": "C.UTF-8"}
    if client.base_url:
        # 每个进程只拿自己这份配置。密钥仅通过环境变量交给 Codex，服务地址原样传递。
        home = folder / "codex"
        home.mkdir()
        env.update(HOME=str(folder), CODEX_HOME=str(home), COT_MODEL_KEY=client.api_key)
        provider = ('model_providers.cot={name="cot",base_url=' + json.dumps(client.base_url)
                    + ',env_key="COT_MODEL_KEY",wire_api="responses"}')
        cmd.extend(["-c", 'model_provider="cot"', "-c", provider])
    else:
        # 账号模式由官方客户端读取已有的登录状态。
        env["HOME"] = os.environ["HOME"]
        if "CODEX_HOME" in os.environ:
            env["CODEX_HOME"] = os.environ["CODEX_HOME"]
    if client.ca_bundle:
        env["SSL_CERT_FILE"] = client.ca_bundle
    if client.model and not client.tokenizer_tool:
        cmd.extend(["--model", client.model])
    if client.reasoning_effort:
        cmd.extend(["-c", "model_reasoning_effort=" + json.dumps(client.reasoning_effort)])
    if client.verbosity:
        cmd.extend(["-c", "model_verbosity=" + json.dumps(client.verbosity)])

    parts = [prompt]
    pictures = []
    for block in content:
        if block["type"] == "text":
            parts.append(block["text"])
        else:
            # 图片按轨迹次序附加，正文保留原始图片编号。
            path = work / f"image_{len(pictures) + 1}{mimetypes.guess_extension(block['media_type'])}"
            path.write_bytes(block["data"])
            pictures.append(str(path))
    if client.tokenizer_tool:
        inputs = [{"type": "localImage", "path": path} for path in pictures]
        inputs.append({"type": "text", "text": "\n\n".join(parts)})
        return cmd, env, inputs
    for path in pictures:
        cmd.extend(["--image", path])
    return [*cmd, "-"], env, "\n\n".join(parts)


def run_codex(client, prompt, content):
    """一处生成或一次整轨审核对应一个独立会话。网络请求和会话内的循环由 Codex 管理。"""
    with tempfile.TemporaryDirectory(prefix="cot-") as tmp:
        folder = Path(tmp)
        work = folder / "work"
        work.mkdir()
        cmd, env, stdin = command(client, folder, work, prompt, content)
        try:
            if client.tokenizer_tool:
                return run_with_tokenizer(client, cmd, env, work, stdin, content[0].get("original_summary", ""))
            proc = subprocess.run(cmd, cwd=work, env=env, input=stdin, encoding="utf-8",
                                  capture_output=True, timeout=client.timeout)
        except subprocess.TimeoutExpired:
            raise CallError(f"Codex 会话超过 {client.timeout} 秒") from None
        except FileNotFoundError:
            raise CallError("找不到 Codex CLI，请检查 codex --version 和 PATH") from None

        # 只取会话编号、最终用量和错误。正文只读 --output-last-message，避免把中间事件当作回答。
        thread_id = usage = None
        error = ""
        for line in (proc.stdout or "").splitlines():
            event = json.loads(line)
            if event["type"] == "thread.started":
                thread_id = event["thread_id"]
            elif event["type"] == "turn.completed":
                counts = event.get("usage")
                if counts:
                    usage = {"prompt_tokens": counts["input_tokens"], "completion_tokens": counts["output_tokens"]}
            elif event["type"] == "turn.failed":
                error = event["error"]["message"]
            elif event["type"] == "error":
                error = event["message"]
        if proc.returncode:
            detail = error or (proc.stderr.strip() or "请检查模型服务配置").splitlines()[-1]
            if client.api_key:
                detail = detail.replace(client.api_key, "<redacted>")
            raise CallError(f"Codex 退出码 {proc.returncode}：{detail[:500]}")
        answer = folder / "answer"
        text = answer.read_text(encoding="utf-8").strip() if answer.exists() else ""
        if not text:
            raise CallError("Codex 没有返回最终正文")
        return {"text": text, "response_model": client.model or None, "response_id": thread_id, "usage": usage}

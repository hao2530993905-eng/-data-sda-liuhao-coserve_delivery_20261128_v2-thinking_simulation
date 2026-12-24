#!/usr/bin/env bash
# 在项目内安装依赖。已填写的配置始终保留，模型和数据由使用者提供。
set -eu
cd "$(dirname "$0")"

mode=${1:-qwen}
case "$mode" in
  qwen) requirements=requirements-vllm.txt ;;
  remote) requirements=requirements.txt ;;
  *) echo '用法：bash setup.sh [qwen|remote]' >&2; exit 2 ;;
esac

if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 --relocatable .venv
fi
uv pip install --python .venv/bin/python -r "$requirements"
npm install --prefix "$PWD" --no-save --no-package-lock --no-audit --no-fund @openai/codex@0.178.0
node_modules/.bin/codex --version

mkdir -p data/opus55 data/fable52/tasks models
# 新配置仅当前用户可读写，重跑安装时跳过已存在的配置。
umask 077
if [[ "$mode" == qwen ]]; then
  [[ -e Qwen.env ]] || cp Qwen.env.example Qwen.env
  [[ -e Review.env ]] || cp remote.env.example Review.env
  echo '请准备 models/Qwen4-35B-A3B 和数据，并配置 Review.env。只想生成时可删除 Qwen.env 中的 REVIEW_ENV。'
else
  [[ -e remote.env ]] || cp remote.env.example remote.env
  echo '请填写 remote.env，在运行时传入 --env remote.env。'
fi

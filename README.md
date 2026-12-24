# 用 Codex 给 CoServe 轨迹补 CoT

在 `thinking_simulation/` 里执行下面的命令。代码、提示词、启动脚本和依赖清单都在这里，可以单独复制这个目录。生成和审核都用官方 Codex。所有相对路径从这个目录算起。

## 先试跑，不用模型和密钥

Linux 上用 Python 3.10 或 3.12 就能跑离线测试和下面的演示。这条虚构样本只用于检查输入、提示词和输出路径，不会调用模型。

```bash
python3 -m unittest discover -s tests
mkdir -p data
cat > data/demo.json <<'EOF'
{"id":"demo","model":"claude-opus-5-5","messages":[{"role":"user","content":"直径 20 mm 的圆半径是多少？"},{"role":"assistant","content":"半径是 10 mm。"}]}
EOF
python3 run.py --source opus55 --input data/demo.json --env Qwen.env.example --dry-run
python3 run.py --source opus55 --input data/demo.json --env Qwen.env.example --preview --output outputs/demo
```

预览写到 `outputs/demo/previews/`。正式运行时，模型服务会收到输入内容和相关图片。远程服务可能计费。

## 首次安装

准备 Bash、uv、Node.js 和 npm。本机用的是 Linux x86_64、Python 3.12、Node.js 22、Codex 0.178.0。Fable 轨迹包含 PDF 时还需要 Ghostscript 的 `gs` 命令。第一次安装需要联网。任选一条路线即可。

| 命令 | 用途 |
| --- | --- |
| `bash setup.sh remote` | 使用远程模型。安装轻量 Python 依赖和 Codex，创建 `remote.env` |
| `bash setup.sh qwen` | 默认路线。安装包含 vLLM 的完整环境和 Codex，创建 `Qwen.env`、`Review.env`。本地推理需要兼容的 NVIDIA GPU、驱动和 CUDA 工具链 |

Python 包安装到 `.venv/`，Codex 装到 `node_modules/`。安装脚本保留已有配置。公开仓库只包含 [本地模板](Qwen.env.example) 和 [远程模板](remote.env.example)。只编辑复制出来的 `.env` 文件。真实密钥、权重、数据、运行环境和结果都不进 Git。

### 远程模型直接生成

```bash
bash setup.sh remote
# 填写 remote.env 中的 OPENAI_BASE_URL、OPENAI_API_KEY 和 OPENAI_MODEL，再运行
.venv/bin/python run.py --source opus55 --env remote.env --input data/demo.json
```

该模板默认只生成，不审核，不需要本地模型。换成自己的数据时使用 `--input`，或放到下表的默认位置。批量运行可用 `.venv/bin/python run.py --source opus55 --env remote.env --workers 6 --all`。输出在 `outputs/opus55/remote/`。

### 本机 Qwen4 生成，独立模型筛选

1. 首次运行 `bash setup.sh qwen`。将完整的 Qwen4-35B-A3B 权重、配置和分词文件放到 `models/Qwen4-35B-A3B/`，目录内应直接有 `config.json`、权重分片、`tokenization_qwen4.py` 和 `tiktoken.model`。只使用可信的模型包，vLLM 会加载其中的模型代码。
2. 填写 `Review.env` 的服务地址、密钥和模型名。也可用 `--review-env` 指定另一份配置。只想生成时，删掉 `Qwen.env` 里的 `REVIEW_ENV` 这一行。
3. 将 Opus 数据放在 `data/opus55/`，Fable 任务放在 `data/fable52/tasks/`。只需准备要跑的那种数据。可以先用上面的 `data/demo.json` 测试。

在第一个终端启动本地服务。脚本在前台运行，按 Ctrl+C 停止。已有兼容服务可跳过启动，按需修改 `Qwen.env` 的地址和模型名。

```bash
MAX_NUM_SEQS=128 bash serve.sh
```

等服务启动后，在同一目录的第二个终端运行。下面第一条只预检，第二条正式合成。

```bash
.venv/bin/python run.py --source opus55 --env Qwen.env --all --dry-run
.venv/bin/python run.py --source opus55 --env Qwen.env --review-env Review.env \
  --workers 32 --timeout 1800 --max-output-tokens 0 --all --output outputs/opus55/qwen_gpt61
```

**审核服务会收到整条轨迹、图片和初稿，只决定通过或拒收。** 上述命令通过的 Opus 结果在 `outputs/opus55/qwen_gpt61/accepted/opus55_with_thinking.jsonl`。单条 Fable 可用 `.venv/bin/python run.py --source fable52 --task cqm-20261122-069`。

### 调整本地服务

下面列出 `serve.sh` 的全部可调参数和默认值。只改需要调整的项即可。默认四卡，每个请求最多 128 张图片。仅指定显卡列表时，并行数随卡数变化。减少卡数前需确认显存能装下模型。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 TENSOR_PARALLEL_SIZE=4 \
MODEL_NAME=qwen4-local SERVE_HOST=127.0.0.1 SERVE_PORT=8000 \
MAX_MODEL_LEN=524288 MAX_NUM_SEQS=16 GPU_MEMORY_UTILIZATION=0.9 \
CUDA_HOME=/usr/local/cuda NCCL_P2P_DISABLE=1 bash serve.sh
```

| 环境变量 | 用途 |
| --- | --- |
| `CUDA_VISIBLE_DEVICES`、`TENSOR_PARALLEL_SIZE` | 参与推理的显卡编号和张量并行卡数 |
| `MODEL_NAME`、`SERVE_HOST`、`SERVE_PORT` | 模型名、监听地址和端口。修改后同步更新 `Qwen.env` |
| `MAX_MODEL_LEN`、`MAX_NUM_SEQS` | 单请求上下文长度和服务同时调度的序列数。采样端用 `--workers` 设置并行题数 |
| `GPU_MEMORY_UTILIZATION` | 每张卡供服务使用的显存比例 |
| `CUDA_HOME`、`NCCL_P2P_DISABLE` | CUDA 工具链目录和跨卡直连开关。`1` 表示禁用直连 |

## Codex 怎么连接模型

每个生成位置启动一个独立的 Codex 会话，输入包含当时可见的历史、原摘要、下一步固定动作和按顺序附带的图片。原轨迹的工具记录仅供阅读。整条轨迹只提交一个审核任务。

Codex 直接连接配置里的模型服务，负责请求、上下文和网络重试。项目不启动代理，也不会在失败后切换服务。会话使用临时只读工作区，关闭了 Shell、搜索、子智能体、提问、计划管理和本地看图等工具。

### Qwen 怎么检查长度

[`Qwen.env` 模板](Qwen.env.example) 默认启用官方 `codex app-server` 的动态工具接口，本机已用 Codex 0.178.0 验证。Qwen 生成时只能调用 [`count_qwen4_tokens`](cot/token_tool.py)。它使用本机 Qwen4 的词表和分词规则，不需要另起服务。其他未开启分词工具的生成和所有审核走 `codex exec`，不提供工具。

1. Qwen 把完整正文交给工具，拿到正文 token 数、原摘要 token 数（有摘要时）和本次编号。
2. Qwen 自己对照提示词决定是否重写。每次改写都要重新计数，最后只提交选中的编号。程序原样保存该编号对应的正文，不把编号写进训练数据。
3. 日志里的 `分词 2 次，提交 1816 tokens` 表示本次会话量过两版，选中的正文有 1816 个 token。没有提交有效编号会按 `--retries` 做格式重试。程序不按长度拦截，模型仍可能提交偏短的正文。

工具配置会参与断点匹配。首次切换到这版时会重新生成，旧断点保留。之后配置和输入不变就能按原命令续跑。

## 审核怎么配置

本地模板默认设置 `REVIEW_ENV=Review.env`。如需给远程生成也加审核，先执行 `cp -n remote.env.example Review.env` 并填写配置。启用审核或分词工具都要提供 `models/Qwen4-35B-A3B/` 下的 `tokenization_qwen4.py` 和 `tiktoken.model`。只做分词无需权重。

1. Qwen4 按原时间顺序生成，生成时看不到未来的工具结果。
2. 程序用 Qwen4 词表统计每步正文和总 token 数。Opus 以原摘要为参考，Fable 仅使用该思考块的有效流式估计。没有可靠参考时比例为 `null`。程序不设长度阈值，不自动修文或筛选。
3. 每题合成完后，审核模型按 [prompts/review.txt](prompts/review.txt) 一次审核整条轨迹。直接给历史用户答题、混入拒答声明或输出标签、明显胡话、严重重复等问题出现一次就拒收。分析浅、局部技术错误、长度不足、注水、语言或人称不一致，以及有具体迹象的疑点，都按普通问题计。普通问题涉及至少 20% 的候选 slot 才拒收，同一 slot 只计一次。例如 20 个 slot 中有 3 个出问题可以通过，4 个就拒收。拒收后保留初稿，不重新采样。
4. 审核只返回 `task_id` 和 `decision`，决定只能是 `APPROVED` 或 `REJECTED`。额外返回正文、修改意见或其他字段会触发格式重试。重试耗尽后记为审核失败，续跑可复用初稿。

需要换审核模型或提示词时，用下面的方式覆盖默认配置。审核服务需要支持长上下文、图片和 JSON 输出。程序不会把整条轨迹拆成逐步审核。

```bash
.venv/bin/python run.py --source fable52 --task cqm-20261122-069 \
  --review-env Review.env --review-prompt prompts/review.txt
```

## 两份数据怎么处理

| 原轨迹 | 默认输入 | 写入规则 |
| --- | --- | --- |
| `fable52` | `data/fable52/tasks/` | 只填助手已有的空 `thinking` 块。保留非空块，移除新文本对应的旧签名，写入模拟来源。默认不读 `tasks_flagged/` |
| `opus55` | `data/opus55/train2_opus55_clean_587_msswift.jsonl` | 默认扩写摘要并补空白，只改助手消息开头的 `<think>`。旧数据已有 `reasoning_content` 时也同步更新 |

Fable 按题读取所有 `turn_XX.stream.jsonl`。程序检查模型名和轮次，缺轮或来源不明的题会列出并跳过。即使传入某个轮次文件，也会处理整题。它按消息 ID 归组并行工具调用，只发送此前的对话、工具结果、图片和当前动作。流里的累计 token 估计只取本步最后一次读数。

Opus 无图样本可以单独运行，例如 `hard100-1298`。含图样本需要完整的图片包。图片可以直接从同目录的 `images.tar` 读取，也可以解压成 `images/`。程序不会扫描下载缓存。手动传混合 JSONL 时，只有模型字段或图片目录明确指向 Opus 5.5 的行才会入选。无图且无模型字段的行只能从专用分片识别，避免混入其他模型。

```bash
# Opus 单题任选一种。只扩写、只补空白，或两者都做
.venv/bin/python run.py --source opus55 --task hard100-1002 --target summaries
.venv/bin/python run.py --source opus55 --task hard100-1002 --target missing
.venv/bin/python run.py --source opus55 --task hard100-1002

# 确认预检数量和单题结果后再批量运行
.venv/bin/python run.py --source fable52 --all --workers 4
.venv/bin/python run.py --source opus55 --all --workers 4
```

不同题可以并行，同一题按原顺序生成，默认后面的位置能看到前面新写的内容。项目按原顺序提供完整材料。长上下文如何处理由 Codex 和模型服务决定。

## 换合成模型

可以将 [远程模板](remote.env.example) 复制成任意名称的 `.env`，用 `--env` 指定。Opus 和 Fable 共用合成模型配置。服务需要支持 Responses API 和流式输出，带图任务还要支持图片输入。`OPENAI_BASE_URL` 填写 API 基地址，末尾不要加 `/responses`。

| 可选配置 | 作用 |
| --- | --- |
| `HARNESS` | 仅支持 `codex`，可省略 |
| `REVIEW_ENV` | 审核模型配置，省略则只生成。可通过 `--review-env` 覆盖 |
| `QWEN_TOKENIZER` | `Qwen.env` 默认设为 `1`，生成时启用分词工具并按编号提交。设为 `0` 或省略则关闭。审核始终关闭工具 |
| `OPENAI_RESPONSE_FORMAT` | `json_object` 和 `text` 按任务 JSON 解析，`plain` 使用纯文本。开启分词工具后按纯文本保存选中的正文 |
| `OPENAI_REASONING_EFFORT` | 传给 Codex 的推理档位，留空使用默认值 |
| `OPENAI_VERBOSITY` | 最终正文的详细程度，可填 `low`、`medium` 或 `high`。留空用模型默认值，具体字数由模型决定 |
| `OPENAI_MAX_OUTPUT_TOKENS` | 生成提示里的输出预算，Codex 自己管理实际输出长度 |
| `OPENAI_CA_BUNDLE` | 自定义证书路径，按 env 文件所在目录解析 |

要让合成正文更详细，在合成用的 env 文件里写 `OPENAI_VERBOSITY=high`。审核可在自己的 env 文件里单独设置。文件里没有这一项时，程序读取同名系统环境变量。改完重启采样才生效，切换档位后会重新计算对应阶段的结果。

如果要使用本机登录的 Codex 账号，另建 `codex.env`，只写 `PROVIDER=codex`。可另起一行写 `CODEX_MODEL=模型ID`，省略时由 CLI 选择。先用 `node_modules/.bin/codex login status` 确认登录。

```bash
.venv/bin/python run.py --source fable52 --env codex.env --task cqm-20261122-069 --workers 1
```

## 每条审核结果只有三个文件

默认输出目录为 `outputs/fable52/Qwen/` 或 `outputs/opus55/Qwen/`。以 Fable 单题为例。

```text
outputs/fable52/Qwen/results/cqm-20261122-069/
├── qwen.json
├── reviewer.json
└── slot_id.txt
```

| 审核决定 | qwen.json | reviewer.json | slot_id.txt |
| --- | --- | --- | --- |
| 原样通过 | 完整初稿 | `{"status":"accept"}` | `accept` |
| 拒绝 | 完整初稿 | `{"status":"reject"}` | `reject` |

Fable 的一份 JSON 包含所有轮次。键为 `turn_01.stream.jsonl` 等原始轮次文件名，值为按原顺序排列的事件数组。Opus 的 JSON 是单条 ms-swift 训练样本，目录名带输入行号，避免同一题的多条记录互相覆盖。

**训练时只取通过的 `qwen.json`。** Opus 在本次任务没有技术失败时，按输入顺序合并到 `accepted/opus55_with_thinking.jsonl`。单条 JSON 输入通过时另存 `accepted/opus55_with_thinking.json`。Fable 按 `last_run.json` 里的 `successful_samples` 取文件，避免混入拒收的初稿。

## 进度和续跑

- `last_run.json` 在输出根目录，列出本次通过的结果路径、拒收、技术失败和跳过的题。若有技术失败，旧的合并文件可能仍在，以本次报告为准。
- `.checkpoints/` 单独保存逐步进度、长度统计和审核决定。按 Ctrl+C 后停止派发，已发出的请求可能需要等到完成或超时。原命令重跑会复用已完成的生成和审核。审核失败后可直接续跑，无需重新合成。
- 从旧版改写模式切换到筛选模式时会重新审核。只改审核提示词或审核模型也会重新审核，初稿可复用。`--no-resume` 会重做两步。同一输出目录下重新发布会替换本题的三个文件，比较不同版本时请分别指定 `--output`。
- 未启用审核的其他模型保留原来的 `tasks/` 输出格式。原始数据始终不改动。

## 完整参数示例

```bash
# --task-pattern 可以换成 --task hard100-1002 或 --all
# --dry-run 可以换成 --preview。正式生成时去掉预检选项，按需加 --no-resume 强制重算
.venv/bin/python run.py --source opus55 --env Qwen.env --harness codex --review-harness codex \
  --input data/opus55/train2_opus55_clean_587_msswift.jsonl \
  --images-root data/opus55 --images-tar data/opus55/images.tar \
  --review-env Review.env --review-prompt prompts/review.txt \
  --prompt prompts/opus55.txt --output outputs/example \
  --task-pattern 'hard100-100[258]' --exclude-task-pattern 'hard100-109*' --limit 3 \
  --target all --workers 4 --timeout 600 --retries 2 --max-output-tokens 8192 \
  --independent-thinking --dry-run
```

| 参数 | 作用 |
| --- | --- |
| `--source` 或 `--format` | 必选 `opus55` 或 `fable52` |
| `--env` 或 `--env-file` | 指定模型配置，默认 `Qwen.env` |
| `--harness` | 兼容原命令，可省略或填 `codex` |
| `--review-harness` | 兼容原命令，启用审核时可填 `codex` |
| `--review-env` | 选择审核配置，覆盖合成配置中的 `REVIEW_ENV` |
| `--review-prompt` | 整条审核的提示词，默认 `prompts/review.txt` |
| `--input` | 替换默认数据源。Opus 接受包目录、JSONL 或单条 JSON，Fable 接受包目录、任务目录或轮次文件 |
| `--images-root`、`--images-tar` | Opus 图片包目录和未压缩 tar 路径 |
| `--prompt` | 默认 `prompts/opus55.txt` 或 `prompts/fable52.txt`，也可选对应的 `.zh-CN.txt` |
| `--output` | 单独保存结果的目录 |
| `--task`、`--task-pattern`、`--all` | 按题号、通配符或全部选择，三选一。多个题号可以重复写 `--task` |
| `--exclude-task-pattern` | 排除匹配的题号，可重复 |
| `--limit` | 最多处理几条完整轨迹，可单独用来试跑 |
| `--target` | Opus 可选 `all`、`summaries`、`missing`。Fable 只补空块 |
| `--workers` | 并发任务数，默认 2 |
| `--timeout`、`--retries` | 每次会话超时默认 600 秒。最终回答格式错误时默认最多重试 2 次 |
| `--max-output-tokens` | 生成提示中的输出预算，0 表示不提示长度上限 |
| `--independent-thinking` | 每个位置只看原始历史 |
| `--no-resume` | 忽略已有检查点，重新生成 |
| `--dry-run`、`--preview` | 预检或预览，二选一，都不调用模型 |
| `-h`、`--help` | 查看命令行帮助 |

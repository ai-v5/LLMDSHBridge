# LLMDSHBridge

一个轻量、可复用的开源 CLI 与 Agent Skill（适配 **Antigravity** 与 **Codex**），基于 **DeepSeek Harness (`dsh` / `deepseek_harness`) SDK**，将本地或私有部署的 DSH 桥接为“主模型规划验收 + 免费/私有 DSH 高频执行”的自定义 Orchestrator 工作流。

A lightweight, reusable CLI and Agent Skill for **Antigravity** and **Codex** built on the **DeepSeek Harness (`dsh` / `deepseek_harness`) SDK**, bridging local or private DSH sessions as a turn-based executor or supervised `/goal` daemon.

---

## 单轮建议收件箱 / Optional turn advice

`dsh-bridge advice` 从标准输入读取最多 4096 字节 UTF-8 正文，返回 JSON 编号和状态。它不会启动 DSH。以下 PowerShell 示例假定 `$launcher` 是配置中的启动器绝对路径，`$state` 是已有的状态目录。

```powershell
$target = @('--launcher', $launcher, '--state-dir', $state)
$ticket = 'Consider the existing fast path.' | dsh-bridge advice @target --prompt-name next.txt --ttl 3600 | ConvertFrom-Json
dsh-bridge advice @target --receipt $ticket.ref
```

- 仅在受信任的启动器目录使用。正文以明文独立保存在启动器旁的 `turn-guidance/advice-inbox` 中。不要写入凭据。状态目录可能复用时，传入 `--session-hash`，值为预期会话 ID 的 UTF-8 字节的 SHA-256 小写十六进制摘要。
- 原有 `turn` 须指定 `--run-key` 和 `--prompt-file`。提示文件需与状态目录同级，文件名匹配任一 `--prompt-name`。状态目录或其父目录中存在 `STOP` 时跳过。原策略保持优先，每轮最多取一条。有效期为 1 至 86400 秒，默认 3600 秒。
- `pending` 表示待取，`expired` 表示过期未取，`issued` 表示桥接器已取件。若在调用前或返回前发生异常，状态可能停在 `issued`。`completed` 表示对应轮次正常返回，`incomplete` 表示轮次返回但未正常完成或会话不符。回执不能证明建议获采纳。
- 同一状态目录内，相同正文去除首尾空白后只生成一个编号，重复投递不会变更原会话、有效期或目标。文件留存期间，即使已过期也不会重新排队。

## 为什么做这个项目 / Why This Exists

在 Antigravity 或 Codex 中使用昂贵的前沿模型（如 Gemini 4 Neon、Claude Opus 5.5）时，大量机械执行、参数扫描和试错循环会快速消耗额度。如果你有一套免费的本地/私有化 DSH 服务，直接绕开 `deepseek_harness` 连底层 `/v1/chat/completions` 会丢失 `/goal` 长跑、compaction 适配和工具权限审批。

本项目把经过实战验证的两种 `DeepSeekHarness` 编排模式封装成统一工具：

1. **Mode A — 单轮派单 (`turn`)**：等价于自定义 Planner + Executor。主模型写清需求与验收标准，单轮派给 DSH 执行并收回结构化事件和脱敏结果。
2. **Mode B — 托管长跑 (`host` + `control` + `status` + `stop`)**：DSH 在隔离工作树中后台运行 `/goal` 自主迭代；外层提供独占锁、白名单审批、无内容留存的元数据审计代理、以及文件队列纠偏（`steer / pause / resume / compact`），可配合 Antigravity `/schedule` 做定时巡检。

---

## 目录结构 / Structure

```text
LLMDSHBridge/
├── src/llm_dsh_bridge/       # 核心包 (config, approval, audit_proxy, runner, cli, sanitize)
├── skills/dsh-sdk/           # Antigravity / Codex 可直接加载的 Skill
│   ├── SKILL.md
│   ├── references/architecture.md
│   └── scripts/dsh_ctl.py    # 免 pip install 的直接调用入口
├── examples/                 # 脱敏配置模板 (dsh-config.example.json, sdk.patch.example.yml)
└── tests/                    # 单元测试（含本地 HTTP 桩与 Mock DeepSeekHarness）
```

---

## 快速开始 / Quickstart

### 1. 环境准备

- Python `>= 3.10`
- 依赖：`pip install -e .`（仅需 `pydantic>=2.0`；实际运行需要安装 `deepseek-harness` 并确保 `dsh` / `dsh.cmd` 在 `PATH` 中或通过 `DSH_BIN` 指定）

### 2. 环境自检与初始化

```bash
python skills/dsh-sdk/scripts/dsh_ctl.py doctor
python skills/dsh-sdk/scripts/dsh_ctl.py init --state-dir ./dsh-state --workdir ./worker
```

按需修改 `./dsh-state/dsh-config.json` 与 `./dsh-state/sdk.patch.yml`（或通过环境变量 `DSH_PROVIDER`、`DSH_MODEL`、`DSH_BIN`、`DSH_UPSTREAM_URL` 覆盖）。

### 3. Mode A：单轮派单

```bash
python skills/dsh-sdk/scripts/dsh_ctl.py turn \
  --state-dir ./dsh-state \
  --config ./dsh-state/dsh-config.json \
  --run-key bench-01 \
  --prompt "Run unit tests and summarize failures."
```

### 4. Mode B：`/goal` 托管监督 + `/schedule` 定时巡检

```bash
# 后台启动守护宿主
python skills/dsh-sdk/scripts/dsh_ctl.py host \
  --state-dir ./dsh-state \
  --config ./dsh-state/dsh-config.json \
  --goal-file ./dsh-state/goal.txt \
  --audit-proxy --approval-requests

# 只读巡检快照（适合配进 Antigravity /schedule 每 30-60 分钟检查一次）
python skills/dsh-sdk/scripts/dsh_ctl.py status --state-dir ./dsh-state

# 发现偏航时注入纠偏指令
python skills/dsh-sdk/scripts/dsh_ctl.py control --state-dir ./dsh-state steer --text "Re-check boundary shapes before sweeping."

# 优雅停机（写入 STOP 文件，宿主会自动 /goal pause 后退出）
python skills/dsh-sdk/scripts/dsh_ctl.py stop --state-dir ./dsh-state --reason "done"
```

---

## 安装为 Skill / Installing as a Skill

- **Antigravity（项目级）**：将 `skills/dsh-sdk` 复制到项目根目录 `.agents/skills/dsh-sdk`
- **Antigravity（全局）**：将 `skills/dsh-sdk` 复制到 `~/.gemini/config/skills/dsh-sdk`
- **Codex**：将 `skills/dsh-sdk` 复制到 `~/.codex/skills/dsh-sdk`

---

## 安全与隐私设计 / Safety & Privacy

- **凭证脱敏 (`sanitize.py`)**：自动剔除包含 `Authorization`、`Bearer`、`api_key`、`password`、`cookie`、`token`、`BEGIN` 的敏感行及超长签名 URL。
- **元数据审计代理 (`audit_proxy.py`)**：仅记录模型名、reasoning_effort、HTTP 状态码与字节数，**不留存 prompt 内容或鉴权请求头**。
- **Fail-closed 审批 (`approval.py`)**：启用 `approval_requests` 后，支持工具白名单 + 命令正则白名单/黑名单 + `STOP` 存在即拒绝。

---

## 运行测试 / Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT

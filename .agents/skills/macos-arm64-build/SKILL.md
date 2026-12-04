---
name: macos-arm64-build
description: 为本项目通过 GitHub Actions 构建适用于 M4 等 Apple Silicon Mac 的 ARM64 应用。使用 gh 自动触发、跟踪、诊断和重试构建，下载并校验应用与日志 Artifact。适用于 macOS 云端打包、CI 排错和产物获取。
---

# macOS ARM64 云端构建

在包含 `pyproject.toml`、`packaging/native.spec` 和 `.github/workflows/build-macos-arm64.yml` 的 Git 仓库根目录执行。先读 `packaging/README-native.md`、`packaging/native.spec` 和 `packaging/build_macos.command`，按当前代码核对下列约定。

- 使用 `macos-latest` 和原生 ARM64 Python 3.12，运行时检查实际架构。目标包含 M4。
- `build_macos.command` 在 `.build-venv` 内用 `packaging/constraints-runtime.txt`、`pyproject.toml` 和 `packaging/requirements-native.txt` 安装依赖。`requirements.lock` 是历史 Linux 快照。
- CI 从 Google 官方固定版本地址下载模型，按 `packaging/build_native.py` 中的 `MODEL_SHA256` 验证。
- 脚本构建 `.app`、验证签名和模型、执行 `--self-check` 与 `--headless-smoke`。后者在冻结应用中调用 `check_packaged_model`，实际进行 CPU 推理并验证四进程启动及退出。
- `build_native.py` 使用 `ditto -c -k --sequesterRsrc --keepParent` 生成 ZIP。保留该 ZIP 及对应 SHA-256，保证符号链接和验证记录一致。

用户授权构建后，连续完成触发、等待、修复本次范围内的问题、复测和下载。沿用会话中已授予的提交、推送和构建权限。用户要求“先检查再报告”时，完成检查并报告可执行条件。涉及首次公开代码、修改远端目标或扩展任务范围时，按具体缺失授权向用户说明。

## 核对仓库和执行条件

```bash
git rev-parse --show-toplevel
git status --short
git remote -v
git branch -vv
gh auth status
gh repo view --json nameWithOwner,url,defaultBranchRef,viewerPermission
```

从实际配置确认目标 remote、GitHub 仓库和分支，核对 `gh repo view` 的仓库与所选 remote 一致。变量 `repo` 保存 `OWNER/REPO`，`remote` 保存选定的远端名，`ref` 保存目标分支名，`default_branch` 保存查询到的默认分支。适用主机为 GitHub.com。多远端时结合 upstream 和用户目标选择，确有歧义时询问。

登录失效、远端缺失、权限不足或 Actions 被禁用时，明确报告具体缺项。认证状态输出应隐藏 token。根据接口实际返回判断权限，仓库角色和 SSH 可读性仅能作为部分证据。

只提交本次获授权的修改，保留用户其他改动。推送前检查差异和所选分支，使用普通推送，并核对远端提交与待构建提交一致。下方命令适用于已获授权的分支推送。

```bash
git push "$remote" "HEAD:refs/heads/$ref"
expected_sha=$(git rev-parse HEAD)
git ls-remote "$remote" "refs/heads/$ref"
gh workflow view build-macos-arm64.yml --repo "$repo"
gh workflow view build-macos-arm64.yml --repo "$repo" --ref "$ref" --yaml
```

首次添加 `workflow_dispatch` 时，检查默认分支上的工作流注册情况。若 `gh` 返回 workflow 不存在，查询默认分支的 `.github/workflows/build-macos-arm64.yml`。按已有授权将工作流纳入默认分支，或说明需要的合入操作。注册后可使用 `--ref` 构建指定分支。工作流被禁用时，先确认停用原因和任务授权再恢复。

## 触发并定位本次运行

每次 dispatch 生成一个唯一 `request_id`，工作流将其写入 `run-name`。在仓库被忽略的 `build/ci-downloads` 中保存本次运行记录。

```bash
request_id="$(date -u +%Y%m%dT%H%M%SZ)-$(python3 -c 'import uuid; print(uuid.uuid4().hex[:12])')"
task_dir="$PWD/build/ci-downloads/$request_id"
mkdir -p "$task_dir"
expected_sha=$(git rev-parse HEAD)
printf '%s\n' "$expected_sha" > "$task_dir/expected-commit.txt"
gh workflow run build-macos-arm64.yml --repo "$repo" --ref "$ref" \
  --raw-field "request_id=$request_id"
gh run list --repo "$repo" --workflow build-macos-arm64.yml \
  --branch "$ref" --event workflow_dispatch --commit "$expected_sha" \
  --limit 100 --json databaseId,displayTitle,headSha,headBranch,event,createdAt,url \
  > "$task_dir/runs.json"
```

从返回列表中精确匹配 `displayTitle == "macOS arm64 - " + request_id`，同时核对 `headSha`、`headBranch` 和事件。记录唯一匹配的 `databaseId` 为 `run_id`。若 CLI 返回运行 URL，可直接取得 ID 后用 `gh run view` 核对同样字段。列表尚未出现时每隔 10 秒重查，持续两分钟后检查 dispatch 响应和 API 错误。dispatch 请求超时时先查这个 `request_id` 是否已创建运行，避免重复提交。出现多个匹配时查明后再选择。

若按 SHA 筛选始终为空，去掉 `--commit` 再按唯一 `request_id` 查找，检查分支是否在 dispatch 期间移动。构建了其他 SHA 时保留该运行记录，按已获授权的分支操作准备期望提交，再生成新的 `request_id` 触发正确版本。

```bash
gh run watch "$run_id" --repo "$repo" --interval 15 --exit-status
gh run view "$run_id" --repo "$repo" \
  --json databaseId,attempt,displayTitle,headSha,headBranch,event,status,conclusion,url,jobs \
  > "$task_dir/run.json"
```

使用工具的后台进程或可恢复会话保持 watch 运行，定期读取输出。watch 非零退出后仍继续读取 `run.json` 和日志。客户端断网时恢复跟踪同一 ID。若 token 类型不支持 watch 的 checks 接口，改用 `gh run view` 每隔 30 秒查询，直到 `status=completed`，再读取 `conclusion`。

## 定位失败并复测

```bash
gh run view "$run_id" --repo "$repo" --log-failed > "$task_dir/failed.log"
gh run view "$run_id" --repo "$repo" --log > "$task_dir/run.log"
```

获取 `run.json` 的 `attempt`，下载本次日志 Artifact。每次 rerun 更新 attempt 并使用新的下载目录。

```bash
attempt=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["attempt"])' "$task_dir/run.json")
gh run download "$run_id" --repo "$repo" \
  --name "emg-desktop-macos-arm64-logs-$run_id-$attempt" \
  --dir "$task_dir/attempt-$attempt/diagnostics"
```

按失败步骤处理问题。

- 依赖安装失败时查看 `build-command.log` 和 `installed-packages.txt`，检查 Python 3.12、ARM64 wheel 与固定版本兼容性。涉及版本调整时同步项目约束及兼容性依据。
- 模型下载失败时检查 HTTP 响应、固定下载地址和哈希。哈希不匹配时追查来源和文件完整性。
- PyInstaller 缺模块或动态库失败时查看 `warn-*.txt`、`xref-*.html` 和运行时日志，按真实缺项修正 `native.spec`。
- 运行失败时查看 `self-check.json`、`headless-smoke.log`、`codesign-verify.log` 和 `build/logs/runtime` 中各进程日志。自检允许警告，核对 `passed`、`model_asset` 和具体警告内容。
- runner、checkout 或 Python 安装阶段失败可能尚无日志 Artifact，改取 GitHub job 日志。

同一提交遇到明确的临时下载或 runner 故障，可执行 `gh run rerun "$run_id" --repo "$repo" --failed`，随后再次 watch，更新 `attempt` 并取日志。同一根因重复两次且缺少新证据时停止盲目重跑，报告具体阻塞。代码修复后按已有授权提交、推送，生成新的 `request_id` 并 dispatch 新提交。明确需要新增凭据、权限或范围外变更时保留日志并说明缺项。

## 下载并验收产物

仅在本次运行 `status=completed` 且 `conclusion=success` 后验收应用产物。刷新 `run.json` 和 `attempt`，同时下载应用和日志。

```bash
gh run download "$run_id" --repo "$repo" \
  --name "emg-desktop-macos-arm64-$run_id-$attempt" \
  --dir "$task_dir/attempt-$attempt/application"
gh run download "$run_id" --repo "$repo" \
  --name "emg-desktop-macos-arm64-logs-$run_id-$attempt" \
  --dir "$task_dir/attempt-$attempt/diagnostics"
```

应用 Artifact 包含 `*-darwin-arm64.zip`、对应 `.zip.sha256`、`build-info.json` 和 `validation.json`。使用 Python 标准库 `hashlib`、`json` 和 `zipfile` 在本地完成检查。

1. ZIP SHA-256 与清单、`validation.json.archive_sha256` 三者一致。
2. 两份元数据的 `source_commit` 均与本次运行 `headSha` 及 `expected_sha` 一致，架构为 `arm64`，`build-info.json.platform` 为 `darwin`。
3. ZIP 可完整读取，包含 `EMGDesktop.app/Contents/MacOS/EMGDesktop`、`Contents/Info.plist` 和模型，模型 SHA-256 与 `build-info.json.model_sha256` 及本次提交的固定值一致。
4. `codesign_verification`、`model_verification`、`headless_smoke` 为 `passed`，`startup_self_check` 以 `passed` 开头。保留自检警告和 `hardware_acceptance`、`notarization` 原值。

Linux 上保存原始 ZIP。Mac 上用 `ditto -x -k` 解压以保留包结构。当前默认签名为 ad-hoc，真实相机、BLE、Keychain 持久性及 Gatekeeper 分发验证按记录标明状态。

完成报告给出仓库与分支、提交 SHA、运行链接和 attempt、通过项与失败项、修复内容、ZIP 和日志绝对路径、哈希校验结果及待验收项。

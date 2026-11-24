# EMG Desktop Client (`emg-desktop-client`)

跨平台原生桌面端 EMG 数据采集客户端（Ubuntu 优先开发验证，兼顾 Windows 兼容）。

## 目录与协作入口

- **开发接力入口（AI 会话必读）**：[`../../docs/AI dev docs/1.0.0/开发接力提示词.md`](../../docs/AI%20dev%20docs/1.0.0/开发接力提示词.md)
- **需求与设计源文档（只读归档源）**：[`../../docs/需求文档/1.0.0/`](../../docs/需求文档/1.0.0/)
- **本机环境与安装治理规范（仅环境相关任务按需读取）**：`/mnt/ext_drive/workspace/Your WorkSpace/_ops/README.md`（规范入口 `/mnt/ext_drive/workspace/Your WorkSpace/.agents/AGENTS.md`）

## 上层只读参考仓库（严禁在本客户端开发过程中修改）

- Android 采集端参考：`/mnt/ext_drive/workspace/Your WorkSpace/wristbandDataSys/androidDev/EMGCollector`
- EMG 数据管理平台参考：`/mnt/ext_drive/workspace/Your WorkSpace/wristbandDataSys/wristbandDataPlatform`
- 历史采集与硬件评估参考：`/mnt/ext_drive/workspace/Your WorkSpace/wristbandDataSys/MultiDataCollector` 与 `../android-runtime-lab`

## 离线检查与发布边界

使用独立环境运行 `make check` 会执行 compileall、ruff、全量 offscreen 测试和
启动自检。也可以单独查看 JSON 诊断输出。

```bash
QT_QPA_PLATFORM=offscreen make check
QT_QPA_PLATFORM=offscreen make smoke
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python -m emg_client --self-check --platform windows
```

`config/example.json` 是默认 Mock/合成视觉配置，`packaging/release-manifest.json`
记录 Ubuntu、Windows、macOS 的适配器、运行时资产和离线门禁。真实腕带 BLE 采样率、
目标机器摄像头权限与非开发机 GPU 仍在 S015 硬件验收中确认。

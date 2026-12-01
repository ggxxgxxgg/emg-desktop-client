# EMG Desktop Client (`emg-desktop-client`)

跨平台原生桌面端 EMG 数据采集客户端（Ubuntu 优先开发验证，兼顾 Windows 兼容）。

## 当前交付范围（2026-11-29）

当前 Ubuntu 主机 + 绿联 B 适配器的正常产品五包、四组动作/静止场景已通过真实验收；
既有平台实验 8/9 已完成上传、转换和回放。日常启动、源码包使用及覆盖范围见
[交付说明](packaging/README.md)；可机读的证据摘要见
[发布清单](packaging/release-manifest.json)。当前没有额外目标环境，S015 保留未覆盖项，
不重复已通过的本机 B 五包和平台上传。

2026-11-29 后续修复：断电重连后，腕带明确拒绝配置/启动命令时，客户端终止本次
启动或恢复并暂停自动重连，允许设备恢复后手动重新连接；已有采集数据按正常停止
流程保存。失败原始响应、状态和异常栈保存在数据目录 `diagnostics/emg-errors/`。
`RHS2116 unavailable` 是设备回复，客户端修复不表示已查明或消除了设备侧原因。
设备问题后续已由用户确认解决，不再要求重复该场景；其他目标环境仍按发布清单
记录各自的覆盖范围，不将用户确认写成新的独立硬件测试证据。

波形显示现在区分“滤波波形 / 全波整流 / RMS 波形”，并说明是否保留正负值；
独立放大窗同步处理类型。整流及原始数据保存逻辑不变，不更改用户保存的参数。

## 目录与协作入口

- **开发接力入口（AI 会话必读）**：[`../../docs/AI dev docs/1.0.0/开发接力提示词.md`](../../docs/AI%20dev%20docs/1.0.0/开发接力提示词.md)
- **需求与设计源文档（只读归档源）**：[`../../docs/需求文档/1.0.0/`](../../docs/需求文档/1.0.0/)
- **本机环境与安装治理规范（仅环境相关任务按需读取）**：`/mnt/ext_drive/workspace/Your WorkSpace/_ops/README.md`（规范入口 `/mnt/ext_drive/workspace/Your WorkSpace/.agents/AGENTS.md`）

## 上层只读参考仓库（严禁在本客户端开发过程中修改）

- Android 采集端参考：`/mnt/ext_drive/workspace/Your WorkSpace/wristbandDataSys/androidDev/EMGCollector`
- EMG 数据管理平台参考：`/mnt/ext_drive/workspace/Your WorkSpace/wristbandDataSys/wristbandDataPlatform`
- 历史采集与硬件评估参考：`/mnt/ext_drive/workspace/Your WorkSpace/wristbandDataSys/MultiDataCollector` 与 `../android-runtime-lab`

## 离线检查与发布边界

P2 的产品进程按 20 ms 微窗口合并 EMG 小包，配置更新、时钟/来源边界和停采前
先送出缓存尾包。P4 保留完整 `EmgBatch` 队列与保存计数；波形走独立的固定容量
共享内存环，P1 创建并清理，P2 只附着写入。跨进程读写使用非阻塞短锁，避免依赖
Python 字节写入的原子性；显示覆盖/竞争计数与保存丢样本分别记录。直接调用
`P2EmgRuntime` 默认保持逐包输出，可用 `micro_batch_seconds` 显式启用合批。
生命周期与性能证据见 [S032](../../docs/AI%20dev%20docs/1.0.0/证据/S032/README.md)。

视觉捕获与录像使用原生 BGR；`VisionFramePacket` 通过 `pixels` 和 `pixel_format`
声明颜色，源帧借用到下一次读取为止。录像复制到专有池，异步推理使用独立的
在算/待处理 RGB 槽，避免慢推理读取被后续捕获覆盖的像素。默认录像池硬上限
192 MiB，队满立即计入丢帧；同尺寸跨会话复用，收尾超时保留在写句柄与临时目录。
MJPEG 使用两个有界 JPEG 编码线程并按帧序封装 AVI（后端不可用时回退平台默认 writer），
原生分辨率保持，视频文件可能较原后端更大。旧 RAW_RGB 录制仍可回放，新原始降级格式为 RAW_BGR；原视频与时间索引仍在 ZIP 外。

`vision.preview_max_width/height` 默认 `960/540`，
`vision.inference_max_width/height` 默认 `640/640`，保持宽高比且不放大。
`idle_preview_fps=30` 只限制待机发布，采集预览不限频；
`recording_buffer_bytes=201326592` 控制池字节预算。高级值可通过配置 JSON 调整，
原始录像分辨率由相机协商值决定，预览/推理缩小不改变原视频或原始时间戳。
停止采集后，P3 的后台协调器排空实时推理与录像，再由常驻 spawn 进程池按
`mediapipe_workers` 做全帧补算。各 worker 独占 CPU VIDEO 模型，跨会话复用；
结果以带会话/相机身份、帧计数和摘要校验的二进制目录交给 P4，正式 ZIP 落盘后清理。
等待保存时预览和控制通道继续响应；所需补算不完整时不会发布正式实验包。
关闭窗口会取消尚未完成的补算，已接收 EMG、原录像和索引保留在
`<session_id>.recovery/` 及 `videos/<session_id>/`；恢复目录包含原因与交接信息，
启动和清理策略会保护其归属文件，供后续排查恢复，目前不会自动重建正式 ZIP。
停止状态、取消/故障、线程/进程所有权与五分钟并发证据见
[S039](../../docs/AI%20dev%20docs/1.0.0/证据/S039/README.md)。

使用独立环境运行 `make check` 会执行 compileall、ruff、全量 offscreen 测试和
启动自检。全量测试在 `/dev/video0` 存在时会打开真实相机；本轮仅离线检查时使用
[交付说明](packaging/README.md#离线验证)中的排除命令。也可以单独查看 JSON 诊断输出。

```bash
QT_QPA_PLATFORM=offscreen make check
QT_QPA_PLATFORM=offscreen make smoke
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python -m emg_client --self-check --platform windows
```

`config/example.json` 是默认 Mock/合成视觉配置，`packaging/release-manifest.json`
记录 Ubuntu、Windows、macOS 的适配器、运行时资产、已验证场景和未覆盖项目。
配置 2000Hz 与实测到达率分列，按 P007 接受当前设备约 826Hz，不反复优化速率。

## 实验元数据保存（S047，2026-12-01）

编辑受试者、手别、任务和备注后，台账先提交新值，后台再同步 ZIP。
`SessionLedger.update_session_metadata()` 返回已提交的记录；
`metadata_pending`、`metadata_revision`、`metadata_synced_revision` 和
`metadata_error` 区分编辑保存与文件同步。需要读取正式包的调用方使用
`sync_metadata(session_id)`、`export_bundle()` 或上传 worker 的同步/版本检查入口。
同步失败保留编辑和正式包，后续编辑、导出、上传或重新打开台账会重试。
待同步包不能删除，也不会因旧上传记录被 GC 清理。

普通包直接复制未改成员的压缩字节，特殊 ZIP 使用标准库回退。显式导入/变更包
登记时校验成员 CRC；P4 摘要登记复用写盘器验证，旧库首次同步补验 CRC。
台账迁移到 schema 2；新旧包指纹、分版本上传作业和云端实验关联保持独立。
同包通过跨进程文件锁串行更新，候选包验证、文件同步后原子替换，恢复记录可辨认
“尚未替换”和“已替换但未确认”。编辑沿用既定 WAL/NORMAL；发布记录与确认使用
FULL。进程中断可恢复；突然断电前尚未进入发布事务的末尾编辑仍受 NORMAL 的持久性限制。
实现、对照测量与故障注入见 [S047 证据](../../docs/AI%20dev%20docs/1.0.0/证据/S047/README.md)。

## 手动蓝牙验收工具（S018）

2026-11-29 设备恢复后的正常产品五包和本轮八个动作/静止试次已验收通过，无需重跑。
原单次入口与操作依据见
[设备恢复后验收说明](../../docs/AI%20dev%20docs/1.0.0/手动测试/S015设备恢复后验收.md)。
`ble_acceptance.py --suite product --motion-modes both --hand-side left` 使用正常连接路径，
生成连续和两种动作检测 × 两种流转方式的五份包；`--hand-side` 默认 `right`，
必须与实际采集手一致。配置中的 `vision.record_raw_video` 会保留，开启时视频与
逐帧时间索引存于本轮 `sessions/videos/`，不进入上传 ZIP；工具同时检查录像收尾与
帧守恒。动作参数来自传入的配置，本轮配置副本保存在报告目录，不覆盖原配置。
`motion_validation` 单列动作验收状态，流程完成与文件检查通过不代表动作准确率通过。
平台实验 8/9 已完成上传、转换与回放；本轮入口采完关闭，不重复上传。

以下为历史定位工具的用途；仅在新的失败证据指向对应阶段时使用。

已完成的 **S015 L/P诊断入口**为 `scripts/gatt_diagnostic.py`，默认 Mock；用户真实运行方式见
[本机操作说明](../../docs/AI%20dev%20docs/1.0.0/手动测试/S015真实蓝牙测试操作说明.md)。
L 直接调用传输，P 走正常 GUI/spawn/P2 到 Source 的 GATT 停点；均在 FAD2/cmd7 前
保持 12 秒，再做一次 3 秒有界、非缓存的只读探测，随后清理。两组均扫描 20 秒、
连接 15 秒，使用相同 DEBUG 日志与带 UTC/单调时间/PID 的边界事件。
`--check` 只读配置和控制器身份；真实模式要求精确设备 ID 和配置，抓包上限 120 秒。
L 失败或证据不足会停止；最多 L→P 两次应用 connect 调用，无应用自动重连。
Bleak 内部可能重试，HCI 若出现多次目标 Create 则不可比较，不继续下一入口。

每轮结果在 `logs/gatt-diagnostic/`，保留原始 HCI、解析结果与阶段日志；P 记录启动
READY/P3 模型初始化完成时间，相机保持关闭。只读探测显式绕过值缓存，Linux 从已解析
BlueZ 对象补查被 FADE/FADD 服务过滤隐藏的 Battery 特征；不改变连接过滤条件。
后端特征句柄不直接等于 ATT 值句柄，HCI 按连接、读取时间窗及请求/响应字节交叉验证。
这项诊断没有改变正式产品握手；短期保持通过也不等于根因已修复或产品三包验收完成。
下面的既有 scan/connect/link/product 入口留作分阶段使用，当前不重复旧测试。

历史第二十一轮普通产品曾在服务发现前失联，当时交付的验收专用入口是
`scripts/ble_acceptance.py --suite product --probe-before-product --close-after-product`：
正常四进程启动到P诊断边界，应用保持/非缓存读取成功后，在同一原生连接继续
FAD2/cmd7以及正常连续/两种离散三包；不再先关闭诊断连接再另建产品连接。
真实Linux模式必须带`--hci-monitor`，用户完整命令见操作说明；默认仍是Mock。
这个显式验收模式禁止应用自动重连，断链即结束本轮并保全已有产物；普通客户端恢复
行为不变。Bleak内部的重试仍由最终HCI多次Create检查识别，不宣称底层绝对一次建链。
保持阶段与采集阶段的原件共用一个run，新增`gatt-hci-analysis.json`在收尾后核对
同一连接、末端ATT读取和清理；若证据不完整，保留ZIP但不将整体报告写成通过。
高频采样后的ATT原件保留于btsnoop，摘要只展开到末端诊断读，避免复制整段采样负载。
这是一项诊断衔接，不是已证实的蓝牙故障修复，也没有将12秒等待加到正常产品默认连接。

SSH远端只测蓝牙时使用 `scripts/gatt_diagnostic.py --direct-only`，默认仍为Mock。
它执行一次L入口的20秒扫描/15秒连接/12秒保持/3秒只读与有界HCI，不要求摄像头模型、
不导入GUI/HTTP/MediaPipe；`--check`只检查身份和配置，真实操作仍由用户手动启动。
数据和报告生成在执行命令的远端电脑，本机摄像头不会自动跨SSH共享。

入口为 `scripts/ble_acceptance.py`，默认 `--mode mock --suite all`。
Mock 使用模拟 GATT 验证同一 BLE 状态机，并通过正常四进程客户端生成连续、快速离散、
固定窗口离散三份包。真实测试由用户手动加 `--mode real` 启动。
详见[本机 VS Code 操作说明](../../docs/AI%20dev%20docs/1.0.0/手动测试/S015真实蓝牙测试操作说明.md)。

每次运行在 `logs/ble-acceptance/` 新建目录，保存阶段快照、样本/通知计数、错误、
清理结果和产品 ZIP。`--review-run <报告目录>` 仅读取既有 ZIP 与上传台账。
`completed` 表示流程完成；真机验收结论由真实日志与平台回放证据决定。

真实断电恢复测试前，工具会先停采并清空尾包，等待操作员按 Enter 确认准备就绪。
确认后重新开采，先取得短基线，再显示“现在断电”并开始恢复窗口；等待确认的时间
不计入吞吐或恢复时长。只有看到“现在断电”才操作电源，恢复供电后不用再次按键。
取消等待会保留已完成阶段和清理结果；Mock 自动确认，`--skip-disconnect` 跳过此等待。

FAD3订阅现在随GATT连接保留，同一连接反复开停不会再次调用StartNotify/StopNotify。
停采只写一次cmd=5，写返回后关闭样本接收入口；已接收尾包正常排空，迟到通知仅计入
`notifications.inactive`，不积压、不进入下一会话。重连后重新订阅。
按P008，cmd=5回复仅观测，缺失不阻止本地停止/保存，也不导致自动断连；硬件开关由用户操作。
cmd=7/8/3串行等待对应cmd/req的FAD2成功响应；配置响应提供sr时必须与请求一致。
缺失确认会明确超时，拒绝/不匹配会报错，不把命令写出当成设备已完成配置。
成功响应也不等同于真实2000Hz达标，仍须测量原始tick与主机到达率。

cmd=4心跳保持5秒发送，响应异步记录，不阻塞FAD3读取。缺少心跳ACK只增加
`heartbeat_ack_timeout_count`并记录`heartbeat_ack_missing`，不独立触发重连；
真实断连、数据流看门狗和传输写失败仍走恢复。该计数不代表对时成功。
自动恢复前先交付排队的旧时钟轮次样本；发生重连/断连的采集窗口标记
`stable_rate_window=false`与原因，不能把含恢复耗时的平均值叫稳定到达率。
所有FAD2响应另存带时间的`fad2_response`事件，便于核对丢失、延迟或不匹配。

开流失败返回`stream_start_failed`并保留操作、异常类型与完整traceback；若cmd=3已经发出，
仍尝试停止设备流并释放连接。验收收尾把异常阶段已接收但尚未处理的包写入原始捕获，
`cleanup.ble.drained_samples`与有效P2会话计数分开记录。通知守恒为
`received = enqueued + overflow + inactive`，`enqueued = dequeued + discarded + pending`。

断链后每次重试先扫描同一设备 ID，使用新收到的原生设备对象连接，再验证 FADE/FADD
服务并重放两阶段握手。恢复测试的 `--recovery-seconds` 控制观察和重试窗口，
不再固定三次即退出；截止后不启动下一次发现/连接/开流，已开始的操作及清理仍有各自超时。
普通产品采集保留有限次数重试。失败连接、主动清理及旧客户端回调不计作新的意外断连。
`bleak-link.log` 覆盖发现、连接、恢复和清理，D-Bus/异步清理错误同时记入报告，
不再仅凭 `is_connected=False` 将它们遗漏。高频特征值信号不重复写文本，FAD3仍单独保存。

Linux 定向恢复排查可由用户执行 `--mode real --suite link --scan-adapter hci0 --hci-monitor`
（先在同一终端 `sudo -v`）。初段监控在扫描前启动，记录到准备阶段停采完成，
保存在`hci-initial/`；等待操作员期间停抓。确认后在提示“现在断电”前启动第二段，
保留到恢复后流和最终清理结束。两段分别有独立有限超时；
原始HCI文本/btsnoop用于核对初次命令、停止确认和恢复期间的控制器事件。
`recovery_trace_recorded` 仅说明已记录，不代表重连通过。该参数不用于产品 GUI 阶段。

初次GATT服务发现失败时改用`--mode real --suite connect --device-id <目标ID>`。
此模式仅扫描、执行一次原生连接、验证FADE/FADD并观测MTU，随后释放连接；
不发送cmd7/8/3/4/5、不订阅FAD2/FAD3、不采样或提示断电。
Linux加`--scan-adapter hci0 --hci-monitor`时，抓包在扫描前就绪，覆盖初次连接和最终清理；
先在同终端执行`sudo -v`。独立时限为扫描预算+20秒连接/MTU预算+20秒清理裕量，最多340秒。
`gatt_connected`只表示本次服务验证完成，`gatt_connect_failed`保留异常类型；
`connection_trace_recorded`表示抓包可供分析，不能代替采样/恢复验收。
所有失败会在终端直接输出错误详情，未启动/未就绪的监控在报告中明确标注。

发现失败时使用 `--suite scan` 做一次 30 秒扫描诊断。等待“扫描已就绪”后开启广播；
该提示在扫描器启动成功后发出。此模式不连接、不采集，完整广播与后端日志保存到
`timeline.jsonl`、`bleak-scan.log`，报告 `scan` 区分没有广播、有广播但未匹配、
发现候选三种情况，并保留过滤前的设备表。扫描器按回调累积，避免扫描结束前
设备移除或后续缺少名称/服务的通知抹掉先前观测；精确 ID 仍在发现后立即返回。

扫描没有广播时返回 `no_advertisements` 与退出码 2；收到广播但无目标返回
`no_target`。Linux 可由用户先在同一终端执行 `sudo -v`，再使用
`--mode real --suite scan --scan-adapter hci0 --hci-monitor`。工具将相同控制器上的
Bleak 扫描与被动 `btmon` 记录放在同一目录，保存 HCI 原始文本和 btsnoop，
区分控制器拒绝命令、控制器未上报广播、广播未进入应用等情况。抓包使用独立超时，
不会重置控制器、停止 BlueZ 或修改驱动；Mock 模式禁止启动特权监控。

BLE 钩子保持现有调用方兼容：`find_device()` 为精确目标返回本次扫描对象；
`notification_accounting()` 区分收取、出队、溢出、跨轮丢弃及待处理通知；
P2 停采先解码尾包再通知 P4 封包。模拟 BLE 入口必须显式注入模拟传输并标记
`source_kind="mock"`。`EMG_LOG_DIR` 可将所有工作进程日志集中到本轮目录。

新 CQUT BCI 固件的 FAD3 tick 经用户确认是微秒：验收命令使用 `--tick-unit us`，
常规工作台在“EMG 设备 → 时间戳单位”选择微秒，配置字段为 `emg.tick_unit`。
旧配置默认毫秒以保持已有设备兼容，不按设备名称猜测或自动切换时间单位。
每次开采（包括重连后）建立新的时钟轮次，保持样本序号和累计诊断；同一轮内的
回退 tick 仍计数。`t_device_s` 保留按单位换算的设备原值，`t_stream_s` 用主机间隔
衔接轮次，供波形 CSV 和视觉对齐，间隔不补样本。包内 `emg_timing.csv` 逐样本保存
原始 tick、单位、时钟轮次、主机时间和两套秒值，`quality` 记录映射方式。

验收目录的 `fad3-packets.bin` 记录出队、解析前的完整通知（含畸形包）：文件以
`EMGFAD3` + 版本字节 `0x01` 共 8 字节开头，后续每条为 `<QI`（主机单调 ns、payload 字节数）及
原始 FAD3 payload。断链、重连、无通知和“有通知但无有效样本”分开报告。
BlueZ 连接按已锁定 Bleak 的 MTU 查询接口观察实际 MTU；读不到时保留原因并标记未知，
不会把默认 23 宣称为已协商值，也不强行写成 502。

## 采集中调试动作检测

在「采集任务 → 动作检测 · 实时调参」修改参数并点击 **应用参数**，无需停止采集。
面板收到 P3 的确认后显示生效版本；下方显示原始/平滑速度、当前生效阈值、检测状态和完成次数。
连续采集适合反复做动作调参；离散采集也即时更新，不等待下一试次。

- 检测方式支持手指／手腕与整手平移，各自保留开始/停稳阈值，开始必须高于停稳。
- 运动/停稳确认时长、EMA 时间常数、最大跟踪间隔和两类深度权重均可配置。
- 参数更新会重置未完成的检测；已确认的离散动作保留且不重复输出。
  中途重置后没有再次确认动作的窗口标为不确定，不能视为完整静止对照。
- **保存为默认值**独立于应用操作，写盘成功后才显示成功。临时应用的参数不会随其他设置自动保存。
  普通启动使用用户配置目录；使用 `--config /path/profile.json` 启动时保存回同一配置文件。
  下次使用相同入口/配置文件启动即可沿用默认值。
- 调参过程的实际参数、版本、速度和帧时间写入 `motion_diagnostics.jsonl`，随包归档；
  连续调试完成次数只是实时反馈，不会生成离散事件。整手的前后运动仍是掌面尺度代理，不是距离测量。

建议先用连续模式观察静止时的速度，再做目标动作并停稳，每次只改一类参数。
降低开始阈值或缩短运动确认时间会更容易触发；提高停稳阈值或缩短停稳时间会更快结束。
增大平滑时间常数会更平滑但延迟更大。调参不代表跨场景识别准确率已经验收。

## 设备准备与采前预览

正常工作台在进程就绪后自动预加载选定摄像头，首帧成功才显示“预览就绪”。
不需要先连接腕带或开始采集；待采集预览不向存储进程发送数据、不录原始视频。
修改相机/分辨率会重新准备，失败可点击“重新加载预览”。停止采集后继续刷新预览，
再次开始复用相机句柄；关闭客户端释放资源。

蓝牙操作位于右侧顶部：“扫描设备” → 选择腕带 → “连接” → 等待“连接就绪” → 开始采集。
点击扫描立即打开设备列表，显示全部收到的BLE设备名称、ID、RSSI及识别依据；
FADE/FADD服务、wristband2名称或已选ID仅用于提示，未识别/无名称设备不再隐藏；
可停止扫描，也可直接选中并连接（程序先等待扫描停止，再复用原生设备句柄）。
连接就绪后、首次采集前和停止后均维护既有5秒心跳，界面显示发送/应答/缺应答与重连次数。
缺心跳应答不单独判定连接故障；实际断链仍走既有恢复逻辑。闲置恢复可“取消重连”。
正常停止采集仍保留GATT；“断开”和退出才终止连接意图。无界面GATT诊断不启用相机预加载。

Android对照保持平台边界：参考扫描/选择/连接的独立生命周期，但Android stopCollection断链
不覆盖桌面已确认的停采保连要求，也不把Nordic特定MTU/CCCD操作直接搬到BlueZ。

扫描列表支持选中连接/双击连接、停止、重新扫描；关闭列表会取消当前扫描。
“服务待验证”表示广播信息不足以识别腕带，连接时仍检查FADE/FADD服务，不绕过握手。
每轮扫描会在数据目录`diagnostics/ble-scans/<轮次>/`保存`events.jsonl`和`report.json`，
列表底部显示路径；报告区分未收到广播、收到设备但未识别腕带、取消和底层错误。
原始扫描记录仅保存在本地，不随实验包上传。

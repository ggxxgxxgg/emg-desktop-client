# EMG Desktop 1.1.1

Windows、macOS 和 Linux 的摄像头下拉框可列出多个实体摄像头，并在待机时切换摄像头或 Mock。每次采集仍使用一个摄像头。

## 使用

在「摄像头与 MediaPipe」点击「刷新」，选择需要的设备并等待预览就绪。同型号摄像头附带设备编号或 Linux 设备路径。采集中先停止，再切换摄像头。未发现的当前设备明确标注，不会自动替换成另一台。

## 实现与兼容

Windows 使用 cv2-enumerate-cameras 1.4.0 的 MSMF 枚举，与 OpenCV 的 MSMF 后端索引一致。macOS 使用 AVFoundation 的 Video 与 Muxed 设备集合并按 uniqueID 排序，与打包的 OpenCV 4.13 后端一致；不能直接使用 Qt 相机列表下标打开 OpenCV。

Windows/macOS 保存设备原生标识的 SHA-256 摘要作为 `camera_id`，在打开前重新解析当前索引。摘要避免原生标识中的路径分隔符进入录像文件名。旧 `cam0` 配置刷新时按原索引迁移。Linux 保留设备路径，数字排序保证 `video6`、`video8`、`video10` 顺序正确；拔插导致节点变化时需刷新并重新选择。

新增 `--list-cameras` 可输出发现的设备 JSON，检查枚举和包内依赖，不打开视频流。每个平台构建包含应用版本、源码提交、ZIP SHA-256 和运行验证记录。

修复 macOS 预览共享内存名称过长导致的加载失败：切换设备或分辨率后生成的新名称会映射为短标识，预览读写端使用一致的映射。

工作台统一管理主视图与放大窗口共享的波形历史。关闭放大窗口后，主视图仍可使用历史，工作台销毁时会释放波形模型。

## 验证范围

Linux 本机三台 USB 摄像头已通过工作台完成 Mock → 三台实体相机 → Mock 的逐路预览切换；真实 BLE 未在本次测试中启用。回归覆盖同名设备、刷新后选择保留、设备移除、索引重排、旧配置迁移、Mock 切换和释放。

Windows x64 和 macOS ARM64 由原生 GitHub Actions runner 构建，执行摄像头专项测试、包内枚举、启动自检、模型推理及四进程检查。具体通过结果以随包 `.validation.json` 为准。云端构建机没有实体摄像头，Windows/macOS 多实体摄像头预览切换仍待硬件验收。Windows 未签名，Mac 为 ad-hoc 签名，未做 Apple 公证。

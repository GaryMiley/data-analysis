# FPGA 实验分析 / FPGA Experiment Analysis

用于 FPGA 实验数据的 macOS 分析软件。仓库保存可直接下载的应用包，以及应用内可编辑的 Python 和前端文件。

## 下载与使用

| 版本 | Mac 应用包 |
| --- | --- |
| **1.0.11（当前版）** | [下载 ZIP](releases/FPGA-Workbench-Mac-1.0.11.zip) |
| 1.0.10 | [下载 ZIP](releases/FPGA-Workbench-Mac-1.0.10.zip) |

1. 在 Mac 上下载 ZIP 并用 Finder 解压。
2. 打开 `FPGA Workbench.app`。软件窗口名称为“FPGA 实验分析”。
3. 首次启动请联网并点击“开始准备”。软件会把 Qt 和分析依赖安装到当前用户的资料库，之后可离线使用。
4. 选择或拖入 ZIP、RAR 实验归档。默认导出位置是桌面的 `fpga` 文件夹，保存时可以修改。

适用 macOS 14 或更新版本，支持 Apple 芯片和 Intel Mac。此应用尚未进行 Apple Developer ID 签名或公证；如果 macOS 阻止打开，请先确认下载来源，再参考 [Apple 的打开说明](https://support.apple.com/zh-cn/102445)。

`source/` 是从对应应用包提取的 Python 代码和前端资源；`macos/Info.plist` 是应用配置。完整可运行的应用及其 Python 运行时保存在 ZIP 中。仓库未包含实验数据。

每次更新会保留上一版 ZIP，并为各版本建立 Git 标签。可用 [SHA256SUMS](SHA256SUMS) 核对下载文件。

## macOS · ARM 实验分析

[下载 Apple Silicon 版 0.1.0](https://github.com/GaryMiley/data-analysis/releases/tag/arm-workbench-v0.1.0) · [源码与使用说明](arm-workbench-mac/README.md)

适用 macOS 14 及更新版本的 Apple Silicon Mac。点击「开始处理」会读取选中的实验归档，执行本地计算，再由登录的 Codex CLI 复核待处理记录。结果页可查看拟合、补算和复核意见，右侧输入框可继续提问。

## Windows · ARM 实验分析

[下载 Windows 版 1.0.0](https://github.com/GaryMiley/data-analysis/releases/tag/arm-windows-v1.0.0) · [源码与使用说明](arm-experiment-workbench/README.md)

Windows 桌面版支持 Codex 逐条确认、Rabi / Ramsey / parity 分析、联合布居和可缩放的 FPGA 原图。实验数据和分析归档保存在本机。

## English

Download the ZIP above, extract it in Finder, and open `FPGA Workbench.app` on macOS 14 or later. The first launch requires internet access to install Qt and analysis dependencies in your user library. Later launches can work offline. The app supports both Apple Silicon and Intel Macs. It is not Apple notarized or Developer ID signed.


# ARM 实验分析

解压 Windows ZIP 后双击 **ARM-Experiment-Workbench.exe**，打开独立的桌面窗口。软件包已包含分析和绘图运行时。默认数据目录为 `D:\arm\data`，可在窗口顶部调整。下载版默认把结果保存到当前用户的 `AppData\Local\ARM Experiment Workbench`，也可启动时传入 `--output`。开发环境可用 `python -m arm_daily desktop`。

- 左侧 **选择日期** 用于回看已存档实验。右上角 **处理起始日期** 用于本次扫描，留空处理整个目录。**开始处理** 跳过相同来源与指纹的已归档版本。
- 实验面板显示扫描点、参与通道、线路步骤和 FPGA 编程时序。时序图沿用 FPGA 导出器的原图，默认适配全宽。用按钮缩放或点击线路步骤定位。切换扫描点会显示该点的时序。
- 有联合读出时，结果页并排展示所有位串的布居。双比特奇偶性按 P(00) + P(11) − P(01) − P(10) 计算。
- 对能从扫描轴和程序阶段识别的 Rabi、Ramsey、Hahn echo 和分析相位扫描，软件会从已有计数挑选对应观测量，比较拟合模型并展示参数、残差和适用条件。相位轴以时间表示时，奇偶性振荡只报告该时间轴上的周期。用 `python -m arm_daily reanalyze` 可从已归档计数补做专用拟合并保存新版本。
- **与 Codex 复核** 会保存用户意见以及新版本。计算使用已有可验证计数。自选新分组缺少联合观测时，需要源数据支持才能输出。
- 数据处理和复核使用本机 `codex exec` 登录。每条实验的结果版本都提交自己的扫描、读出、布居和拟合摘要进行确认。结果区显示结论、限制与确认覆盖范围。原始采集和完整时序由本地程序读取。当前接入无需 MCP。
- 批处理命令为 `python -m arm_daily batch --root D:\arm\data`，可加 `--start YYYY-MM-DD`。用 `python -m arm_daily confirm` 补做归档中等待确认的结果。CLI 的 `--no-codex` 可用于本地排查，生成的结果会显示为等待确认。

「待核对」条目会说明扫描、读出或阈值还有哪些依据缺失。可用的时序依然能查看。

## 从源码打包

在 Windows 的 Anaconda Python 3.13 环境安装 `requirements-windows.txt`，并确保环境包含 libarchive 的 `archive.dll`。从项目根目录运行 `pwsh -File arm_daily/build-windows.ps1`。可传入 `-ArchiveDll` 或 `-OutputDirectory` 指定路径。

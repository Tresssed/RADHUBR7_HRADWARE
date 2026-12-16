# 《基于移远4G模组与毫米波雷达的公共空间智能座位分配系统》— RADARHUB_R7 双雷达完整工作区

基于 **RADARHUB_R7** 载板、**ESP32-S3（N16R8）**、**24 GHz LD2410S**、**60 GHz LD6002B** 与 **移远 EC200U-CN（UniKnect Gen1 Pro）** 的完整固件、上位机与硬件文档工作区。

- **双雷达 + 4G 三路硬件 UART 并行**：`UART2`（24G）、`UART1`（60G）、`UART0`（4G），USB-CDC 专用于 JSON 行调试与命令下行。
- **后端兼容**：板端维持 `radar-01`（24G）与 `radar-02`（60G）独立 MQTT 上报，与现有 `seat` Django 后端（`presence/ingest.py`）直接兼容；双雷达融合判定仅在 PC 上位机侧展示。
- **详细文档**：
  - [docs/固件与上位机说明.md](docs/固件与上位机说明.md) — 完整引脚表、硬件/协议实测 quirks、相对 `reference/R7_双雷达/` 的修复清单、USB-CDC 与 MQTT 协议。
  - [docs/雷达摆放与安装指南.md](docs/雷达摆放与安装指南.md) — 雷达物理摆放角度、安装高度与避干扰建议。
  - [hardware/RADARHUB_R7/docs/R7_硬件设计说明.md](hardware/RADARHUB_R7/docs/R7_硬件设计说明.md) — R7 原理、电源链与 BOM。
  - [reference/R7_双雷达/docs/接线指南.md](reference/R7_双雷达/docs/接线指南.md) — J1–J8 逐针接线参考。

## 目录结构

```text
radar-seat-system/
├── README.md
├── firmware/                          # ESP32-S3 MicroPython 固件（FW_VERSION = 5）
│   ├── bins/
│   │   └── SEEED_XIAO_ESP32S3-20260824-v1.29.0.bin
│   ├── boot.py                        # 启动脚本（最先上传）
│   ├── config.py                      # R7 引脚、I2C/遥测周期、MQTT 与 24G 滞回参数
│   ├── main.py                        # 主循环、三 UART 初始化/降级、USB-CDC 命令解析
│   ├── radar24.py / ld2410s.py        # LD2410S 通道控制、协议编解码与能量滑窗
│   ├── radar60.py / ld6002b.py        # LD6002B 通道控制、唤醒重配置与 TinyFrame 编解码
│   ├── sensors.py                     # I2C0 遥测（INA219 / AHT20-F / LIS2DH12TR）与 PRES 引脚
│   ├── modem_power.py                 # J8 电源时序与先探测后开机 AT 检查
│   ├── uplink.py                      # 后台线程 EC200U AT 状态机与多设备 MQTT 上行
│   ├── events.py                      # Tracker 滑窗比例滞回
│   ├── nn_model.py                    # 24G 板端 66 维 ema20s 线性模型（自动生成，勿手改）
│   ├── out.py                         # 线程安全的行原子 JSON 输出
│   ├── deploy.py                      # 逐文件 raw REPL + base64 分块 + SHA-256 校验部署脚本
│   └── secrets.py.example             # MQTT_PASS 模板（真实 secrets.py 仅存板端，严禁提交）
├── pc/                                # 跨平台双雷达上位机与离线工具（macOS / Linux / Windows）
│   ├── run.sh                         # 启动脚本（自动选择可用 Python 虚拟环境）
│   ├── studio.py                      # 上位机主程序
│   ├── requirements.txt               # Python 依赖（默认推荐 PySide6）
│   ├── qt_compat.py                   # PySide6 / PyQt6 / PyQt5 兼容层
│   ├── serial_link.py                 # 跨平台 pyserial JSON-line 串口线程
│   ├── fusion.py                      # PC 侧 6 种双雷达融合显示引擎
│   ├── session.py                     # 双格式录制（raw.jsonl + raw.csv）、打点、回放与导出
│   ├── widgets.py                     # View3D / PowerSparkline / StatusCard / AreaLampBar
│   ├── camera.py                      # 可选摄像头抓拍（avfoundation / v4l2 / HTTP JPEG）
│   ├── modelreg.py / nets.py          # radar-model/1 本地模型加载与实时对比
│   ├── train.py                       # 24G 存在分类训练脚本（默认导出 firmware/nn_model.py）
│   └── models/                        # 预置 radar-model/1 JSON 模型（6 个）
├── hardware/
│   └── RADARHUB_R7/                   # 立创 EDA 工程、PCB 与硬件文档
│       ├── RADARHUB_R7.eprj3
│       ├── pcb/PCB1_1.epcb2
│       ├── sch/
│       └── docs/                      # R7_硬件设计说明.md、datasheets/、figures/
├── backups/
│   └── esp32_backup_20261216/         # 2026-12-16 刷机前板端 14 个文件备份与 BOARD_INFO.txt
├── docs/                              # 当前工作区文档
│   ├── 固件与上位机说明.md
│   └── 雷达摆放与安装指南.md
└── reference/                         # 历史参考目录（只读保留）
    ├── R7_双雷达/                     # 上一版 R7 调试固件、上位机与接线指南
    ├── ESP32雷达/                     # 旧版 24G 单雷达固件、上位机、seat/ Django 后端与 CSV
    └── LD6002B_单雷达/                # 单颗 LD6002B 面包板固件与接线文档
```

## 快速开始

> 以下示例端口使用 macOS 的 `/dev/cu.usbmodem1101`；Linux 请改为 `/dev/ttyACM0`，Windows 请改为对应 `COMx`。请使用 ESP32-S3 的 **原生 USB 口**（非 UART 桥接口）。

### 1. 刷入 MicroPython 固件（仅首次或切换构建）

本项目选用 `SEEED_XIAO_ESP32S3` 构建而非 `ESP32_GENERIC_S3`，原因有二：
1. **关闭 `UART0` REPL**：释放 `UART0`（GPIO6/7）供 4G 模组使用，使 3 路硬件 UART 可同时运行（`ESP32_GENERIC_S3` 下 `UART(0)` 会报 `ESP_ERR_INVALID_STATE`）。
2. **启用 8 MB Octal PSRAM**：为双雷达缓冲、遥测与上行线程提供充足堆内存。

> 注意：以下命令使用 `esptool` v5 语法（短横线子命令）；`erase-flash` 会清空整片 Flash，请先确认已备份重要文件。

```bash
PORT=/dev/cu.usbmodem1101

# 1) 核对芯片与 Flash ID
esptool --chip esp32s3 --port "$PORT" flash-id

# 2) 擦除整片 Flash（破坏性，仅首次/切换构建需要）
esptool --chip esp32s3 --port "$PORT" erase-flash

# 3) 写入 MicroPython 固件（起始地址 0）
esptool --chip esp32s3 --port "$PORT" write-flash -z 0 \
    firmware/bins/SEEED_XIAO_ESP32S3-20260824-v1.29.0.bin
```

### 2. 部署 `firmware/*.py` 与可选 `secrets.py`

若尚未创建上位机虚拟环境，可先安装依赖：

```bash
python3 -m venv pc/.venv
pc/.venv/bin/pip install -r pc/requirements.txt
```

使用 `firmware/deploy.py` 上传固件（逐文件重入 raw REPL + 192 B base64 分块 + SHA-256 校验，先传 `boot.py`、最后传 `main.py`，避免 USB-CDC 连续传输丢字节）：

```bash
# 自动探测串口并上传全部 firmware/*.py，完成后软复位运行
pc/.venv/bin/python firmware/deploy.py --reset

# 如需启用 4G MQTT 上行，参考 firmware/secrets.py.example 在仓库外创建临时文件上传
pc/.venv/bin/python firmware/deploy.py --secrets /path/to/secrets.py --reset
```

其他常用参数：`--port <串口>`、`--baud 115200`、`--only main.py config.py`（仅上传指定文件）。

> **凭据安全**：`secrets.py`（仅含 `MQTT_PASS = "..."`，模板见 `firmware/secrets.py.example`）**只保存在 ESP32-S3 设备内**，严禁放入 `firmware/` 目录或提交到仓库。上传完毕后请删除本地临时文件。未配置 `secrets.py` 时，双雷达、USB 调试与 4G 在网探测（信号/制式/校时）仍可正常工作。

### 3. 启动 PC 上位机

`pc/run.sh` 会按 `pc/.venv` → 根目录 `.venv` → `reference/ESP32雷达/.venv-ds` → 系统 `python3` 的顺序自动选择解释器：

```bash
# 实时连接（自动优先选择原生 USB-CDC 串口，支持断线重连）
./pc/run.sh

# 无硬件离线演示
./pc/run.sh --sim

# 回放会话目录或数据文件（同时兼容新版 raw.jsonl 与旧版 24G 单雷达 raw.csv）
./pc/run.sh --replay <session>
```

如需强制指定 Qt 后端，可设置环境变量 `QT_API=pyside6|pyqt6|pyqt5`。

## 上位机功能与热键

### 主要功能

- **多视图可视化**：60G 软件透视 3D 点云（`View3D`，不依赖 OpenGL，支持拖拽旋转、滚轮缩放、双击复位，可叠加 24G 距离弧与检测/干扰区框），配合 24G 16 门能量与概率曲线。
- **6 种融合显示模式**（`pc/fusion.py`，仅作用于 PC 展示，不改变板端 MQTT 独立上报）：`independent`（各自独立）、`assist`（24G 初筛 / 60G 确认）、`or`、`and`、`only24`、`only60`。
- **板载遥测与 4G 监控**：INA219 `V60` 电压（`min`/`avg`/`3.10 V` 红虚线）与电流实时曲线（`PowerSparkline`）、AHT20-F 温湿度、LIS2DH12TR 倾角、`PRES24`/`PRES60` 硬件电平及 4G 信号/制式/队列计数。
- **双雷达在线调参**：下发 60G 点云/目标/灵敏度/速度/安装方式/保持时间/Z 轴范围/4 干扰区 + 4 检测区/低功耗，以及 24G 门限参数、输出模式（`A`/`B`/`short`）、特征输出开关与 Tracker 重置。
- **录制、标注与建模**：同步写入 `raw.jsonl`（全量双雷达与传感器事件）和 `raw.csv`（24G 标准帧），原子维护 `marks.csv` / `notes.csv` / `baseline.json`；支持导出 `train.csv`（10 帧滑窗 `log1p` 均值+标准差，打点前后丢弃 5 s）、可选摄像头抓拍（`frames/` + `frames.csv`，需 `ffmpeg` 或 HTTP JPEG）以及 `radar-model/1` 本地模型实时对比（`pc/modelreg.py`）。

### 常用热键

| 热键 | 功能 |
| --- | --- |
| `1` | 标记有人（`enter`） |
| `0` | 标记无人（`leave`） |
| `Space` | 切换有人 / 无人真值标记 |
| `Z` | 撤销最近一条打点 |
| `R` | 暂停 / 继续录制 |
| `P` | 回放播放 / 暂停 |
| `N` | 聚焦备注框（回车写入 `notes.csv`） |
| `C` | 新开一段会话 |
| `B` | 开始 / 停止采集空房底噪（`baseline.json`） |
| `V` | 开始 / 停止摄像头抓拍（可选） |

## 供电与安全须知

- **主电源（`J1`）**：接入外部 **5 V ≥ 2 A**（推荐 **5.1 V / 3 A**）；板载经 `F1`（2 A 自恢复保险丝）与 `Q1`（AO4407 P-MOS 反接保护）送至 `V5_SAFE`。
- **`JP1` 跳线防倒灌**：`JP1` 连接 `V5_SAFE` 与 ESP32-S3 的 `EXT_5V`（5V 脚）。当 **USB 与外部 5 V（`> 5.0 V`）同时连接时，请拔掉 `JP1`**；仅靠外部 5 V 脱机运行时再插上 `JP1`。
- **4G 模组独立供电**：UniKnect（EC200U）发射突发约 2 A，必须使用 **独立 5 V ≥ 2 A** 电源并与 R7 **共地**，严禁从 `J1` / `EXT_5V` 借电。
- **雷达供电与 `U2` 稳压器**：`J2`（24G）与 `J3`（60G）均为 3.3 V，严禁接入 5 V；`V60` 常通无 GPIO 开关；`J2`/`J3`/`J6` 无 ESD 保护，插拔前请断电。
- **严禁误代换 `LM1085`**：`U2` 必须使用固定 3.3 V 的 **LM1085IT-3.3**（TO-220，引脚 `1=GND, 2=OUT, 3=IN`，峰值耗散约 1.2 W，注意散热）。**`MIC29300-3.3WT` 不是直代型号**（其引脚为 `1=IN, 2=GND, 3=OUT`，直接焊接会损坏器件）。

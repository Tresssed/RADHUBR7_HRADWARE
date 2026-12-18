"""R7 板引脚与运行参数。引脚核对自 hardware/RADARHUB_R7/docs/R7_硬件设计说明.md。

24G  LD2410S     UART2  TX GPIO15 / RX GPIO16   J2（经 470 Ω 串阻）
60G  LD6002B     UART1  TX GPIO17 / RX GPIO18   J3（经 470 Ω 串阻）
4G   EC200U-CN   UART0  TX GPIO6  / RX GPIO7    J6（需无 UART0 REPL 的固件）
J8 控制: PWR_EN GPIO11(低有效), RESET GPIO12(高有效),
         PWRKEY GPIO13(高有效 >=2 s), SPARE GPIO10
存在输出: PRES24 GPIO4 (J2-5 OT2), PRES60 GPIO5 (J3-4 TX2)
I2C 总线: SDA GPIO8 / SCL GPIO9 (100 kHz)
  - INA219AIDR  0x40（测 V60，R13 = 0.02 Ω，配置 0x219F -> 32 V / ±40 mV / 0.5 mA/LSB）
  - AHT20-F     0x38（经 TCA9517A 桥接至 UniKnect，需 HOST_3V3）
  - LIS2DH12TR  0x19（经 TCA9517A 桥接至 UniKnect，需 HOST_3V3）
"""

BOARD = "R7"
FW_VERSION = 6

# auto: 探测到模组回 AT 就启动 4G 上行，否则保持纯 USB 调试；off: 强制关闭；force: 强制启动（推荐：冷启慢也不会放弃 4G）
UPLINK = "force"
# http: POST /api/v1/ingest（推荐，支持遥测 + 存在事件）；mqtt: 兼容旧 MQTT Broker
UPLINK_MODE = "http"

NODE_ID = "R7-01"            # 节点主键（对应后端 Node.node_id）
NODE_NAME = "3F-A1 R7 双雷达节点"
DEVICE_ID = "radar-01"       # MQTT client id（与现有 seat 后端兼容）
DEV24 = "radar-01"           # 24G -> R7-01/24g（MQTT: radar/01/state|event）
DEV60 = "radar-02"           # 60G -> R7-01/60g（MQTT: radar/02/state|event）

# (uart_id, tx_gpio, rx_gpio)
RADAR24_PORT = (2, 15, 16)
RADAR60_PORT = (1, 17, 18)
MODEM_PORT = (0, 6, 7)

# 硬件存在信号引脚
PIN_PRES24 = 4
PIN_PRES60 = 5

# I2C 与传感器参数
I2C_ID = 0
I2C_SDA = 8
I2C_SCL = 9
I2C_FREQ = 100000
INA219_ADDR = 0x40
INA219_SHUNT_OHM = 0.02
INA219_CFG = 0x219F          # 32 V, PGA /1 (±40 mV), 12-bit 连续采样（修正文档中 0x319F 误写）
AHT20_ADDR = 0x38
LIS2DH12_ADDR = 0x19

# 遥测上报周期（毫秒）
PWR_ENABLED = True
PWR_SAMPLE_MS = 10           # 内部采样间隔（约 100 Hz，捕捉 V60 瞬态跌落）
PWR_INTERVAL_MS = 250        # 聚合上报间隔（4 Hz）
V60_LOW_MV = 3100            # LD6002B 最低工作电压 3.10 V
ENV_INTERVAL_MS = 2000       # AHT20 + LIS2DH12 + 内存上报间隔
CELL_STATUS_MS = 15000       # 4G 状态快照间隔

# 4G 上行参数（HTTP /api/v1/ingest 为主，保留 MQTT 兼容）
APN = "cmnet"
HTTP_URL = "https://seat.melichem.cn/api/v1/ingest"
HTTP_SSL_CTX = 1             # EC200U SSL 上下文 ID（https:// 时自动启用）
HTTP_TIMEOUT_S = 20          # AT+QHTTPPOST 输入与响应超时（秒）
TELEMETRY_MS = 8000          # 遥测帧上报周期（毫秒，含温湿度/倾角/V60 功率/双雷达快照；倾角突变仍立即加急推）

MQTT_HOST = "43.110.22.69"
MQTT_PORT = 1883
MQTT_USER = "radar-gw"
TOPIC_STATE = "radar/01/state"
TOPIC_EVENT = "radar/01/event"
try:
    import secrets as _secrets
    RADAR_HTTP_TOKEN = getattr(_secrets, "RADAR_HTTP_TOKEN", "")
    MQTT_PASS = getattr(_secrets, "MQTT_PASS", "")
except ImportError:
    RADAR_HTTP_TOKEN = ""
    MQTT_PASS = ""

# 24G / 60G 开发者采集默认参数
RADAR24_FEATS = True         # 标准帧附带完整 66 维板端特征向量 f，便于开发调试与复现
RADAR60_MOUNT = "side"       # 当前实物为竖直侧装（side），开机自动核对同步
BLE_ENABLED = True           # 开启 BLE NUS 无线调试通道（未连接时零开销，不影响 USB 全量采集）

# 24G / 双雷达滞回判定参数
PRESENT_ON = 0.65
PRESENT_OFF = 0.35
ON_FRAMES = 3
OFF_MS = 15000
HB_MS = 60000

"""结构注册表：模型文件里的 arch 名 → 可实例化的网络。

类定义仍留在训练脚本里（cnn_experiment.py / transfer_ft.py），这里只做按需导入，
这样 GUI 进程在没加载深度模型时不会 import torch 和 sklearn。
"""


def build_arch(arch, cin, width=32, **kwargs):
    """cin 是每个时间步的通道数；width 是窗口帧数（只有 MLP 用得到）。

    gatenet 例外：它把输入按 (2 组 × 16 门) 拆开，cin/width 由结构自己固定，
    额外参数只有 gch / tch。
    """
    import os
    import sys
    ref_pc = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference", "ESP32雷达", "pc"))
    if os.path.isdir(ref_pc) and ref_pc not in sys.path:
        sys.path.append(ref_pc)
    if arch == "gatenet":
        from transfer_ft import GateNet
        return GateNet(**kwargs)
    from cnn_experiment import CNN, GRUNet, MLP, TCN, TransformerNet
    if kwargs:
        raise ValueError("%s takes no extra kwargs, got %r" % (arch, kwargs))
    table = {"cnn": lambda: CNN(cin), "tcn": lambda: TCN(cin),
             "mlp": lambda: MLP(cin, width), "gru": lambda: GRUNet(cin),
             "transformer": lambda: TransformerNet(cin)}
    if arch not in table:
        raise ValueError("unknown arch %r" % arch)
    return table[arch]()

"""PC 侧双雷达融合显示引擎（不影响板端 MQTT 独立上报 radar-01 / radar-02）。"""

MODES = (
    ("board_dual", "板端双雷达 ML"),
    ("independent", "各自独立"),
    ("assist", "24G 初筛 / 60G 确认"),
    ("or", "任一有人 (OR)"),
    ("and", "双雷达确认 (AND)"),
    ("only24", "仅 24G"),
    ("only60", "仅 60G"),
)


class FusionEngine:
    def __init__(self, mode="board_dual"):
        self.mode = mode if any(m == mode for m, _ in MODES) else "board_dual"

    def set_mode(self, mode):
        if any(m == mode for m, _ in MODES):
            self.mode = mode

    def evaluate(self, occ24, occ60, p_dual=None, p24=None, src=None):
        """occ24 / occ60 为 bool 或 None（无数据）。

        返回 (state_str, present_bool_or_None, detail_str)：
          state_str: "present" | "absent" | "suspect" | "unknown"
        """
        m = self.mode
        s24 = "有" if occ24 is True else ("无" if occ24 is False else "-")
        s60 = "有" if occ60 is True else ("无" if occ60 is False else "-")

        if m == "board_dual":
            if p_dual is not None and src == "dual":
                sub24 = f" · 旧24G {p24:.2f}" if p24 is not None else ""
                if p_dual >= 0.65:
                    return "present", True, f"板端 GBDT p={p_dual:.3f}{sub24}"
                if p_dual < 0.35:
                    return "absent", False, f"板端 GBDT p={p_dual:.3f}{sub24}"
                return "suspect", None, f"板端 GBDT p={p_dual:.3f}{sub24}"
            if p_dual is not None:
                tag = "降级24G" if src == "24g" else "板端"
                if p_dual >= 0.65:
                    return "present", True, f"{tag} p={p_dual:.3f}"
                if p_dual < 0.35:
                    return "absent", False, f"{tag} p={p_dual:.3f}"
                return "suspect", None, f"{tag} p={p_dual:.3f}"
            m = "independent"

        if m == "independent":
            if occ24 is None and occ60 is None:
                return "unknown", None, "24G - · 60G -"
            if occ24 is True and occ60 is True:
                return "present", True, "双雷达均有人"
            if occ24 is False and occ60 is False:
                return "absent", False, "双雷达均无人"
            return "suspect", None, "24G %s · 60G %s" % (s24, s60)

        if m == "only24":
            if occ24 is None:
                return "unknown", None, "等待 24G"
            return ("present" if occ24 else "absent"), occ24, "仅 24G"

        if m == "only60":
            if occ60 is None:
                return "unknown", None, "等待 60G"
            return ("present" if occ60 else "absent"), occ60, "仅 60G"

        if m == "or":
            if occ24 is None and occ60 is None:
                return "unknown", None, "无数据"
            if occ24 is True or occ60 is True:
                src = "+".join(x for x, v in (("24G", occ24), ("60G", occ60)) if v)
                return "present", True, "%s 触发" % src
            return "absent", False, "均无人"

        if m == "and":
            if occ24 is None or occ60 is None:
                return "unknown", None, "24G %s · 60G %s" % (s24, s60)
            if occ24 and occ60:
                return "present", True, "双路一致"
            return "absent", False, "24G %s · 60G %s" % (s24, s60)

        # assist: 24G 初筛 / 60G 确认（60G 有人直接确认；仅 24G 有人标记待确认）
        if occ60 is True:
            return "present", True, "60G 确认" + (" (24G+)" if occ24 else "")
        if occ24 is True:
            return "suspect", False, "24G 初筛（等 60G）"
        if occ24 is False and occ60 is False:
            return "absent", False, "均无人"
        if occ24 is False or occ60 is False:
            return "absent", False, "24G %s · 60G %s" % (s24, s60)
        return "unknown", None, "无数据"

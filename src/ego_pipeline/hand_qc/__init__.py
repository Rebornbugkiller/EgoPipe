"""手部标注质检：只报告风险，不修改原始标注。"""

VERSION = "3.0.0"
SCHEMA = "ego.hand_qc.v3"
READABLE_SCHEMAS = frozenset({"ego.hand_qc.v2", SCHEMA})

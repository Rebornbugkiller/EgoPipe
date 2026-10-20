"""按同帧联合证据排序；优先级不是质量结论。"""

POLICY_VERSION = "motion-v3"

MOTION_TYPES = frozenset({"wrist_residual", "finger_residual", "rotation_residual_deg"})
FLOW_TYPES = frozenset({"flow_residual", "freeze_motion"})


def decorate(event):
    """添加联合证据展示字段，不改变候选性质。"""
    event["review_priority"] = "high" if event.get("corroborating_frames", 0) else "normal"
    event["review_policy_version"] = POLICY_VERSION
    event["priority_reason"] = (
        "同帧、同手、同关节的时序异常与可靠光流不一致；仅提高复核优先级" if event["review_priority"] == "high" else
        "单类线索，尚无联合证据"
    )
    return event


def corroboration(hand, signals):
    """只接受同帧且通过可靠性检查的光流。"""
    if hand.get("flow_state") != "checked":
        return {}
    evidence = {}
    reliable = set(hand.get("flow_reliable_joints", []))
    for motion in MOTION_TYPES & signals.keys():
        for flow in FLOW_TYPES & signals.keys():
            motion_joints = set(signals[motion]["joint_indices"])
            flow_joints = reliable if flow == "freeze_motion" else set(signals[flow]["joint_indices"]) & reliable
            shared = sorted(motion_joints & flow_joints)
            if shared:
                for name in (motion, flow):
                    evidence.setdefault(name, []).append({"types": sorted([motion, flow]), "joint_indices": shared})
    return evidence

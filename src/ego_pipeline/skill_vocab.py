"""具身动作固定词表：来源设计文档的 86 类，加无交互标签 None。"""

SKILL_VERSION = "embodied.skills86.v1"
SKILLS = (
    "Pick", "Place", "HandOver", "Straighten", "Wipe", "Fold", "Insert", "Lower", "Stack",
    "Pick-and-place", "Assemble", "Open", "Unfold", "Takeout", "Flip", "Close", "Press",
    "Takedown", "Peel", "Push", "Scratch", "Move", "Tie", "Screw", "Cut", "Iron", "Dip",
    "Tear", "CloseBox", "Package", "Clip", "Brush", "HandOut", "OpenBox", "Unstack", "Chop",
    "Sweep", "Remove", "Hold", "Pour", "Pull", "Drop", "Grasp", "Stick", "PullApart", "Untie",
    "Scoop", "Rinse", "Squeeze", "Rotate", "Unscrew", "Swipe", "TakeOver", "Turn", "Other",
    "Cover", "Unzip", "Stir", "Roll", "Pinch", "RollDough", "Slide", "Uncap", "Stir-fry",
    "Beat", "Paint", "Release", "PressButton", "PushTogether", "Stamp", "Twist", "TurnWheel",
    "Lift", "Knead", "Throw", "Tap", "Ignite", "Spread", "Catch", "Touch", "Point", "Shake",
    "Transport", "Toggle", "Water", "Hang", "None",
)
SKILL_SET = frozenset(SKILLS)
assert len(SKILLS) == len(SKILL_SET) == 87

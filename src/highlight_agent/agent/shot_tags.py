"""三层镜头标签：场景、通用属性、当前场景重点。"""
import re

SCENE_TYPE = ("scene_type", "tag", "运动 美食 人物 风景 活动 产品 通用")
COMMON_FIELDS = (
    ("shot_size", "tag", "远景 全景 中景 近景 特写"),
    ("subject_type", "tag", "人物 多人 食物 物品 动物 景观 其他"),
    ("visual_quality", "tag", "正常 欠佳 不可用"),
)
SCENE_FIELDS = {
    "运动": (
        ("action_form", "tag", "挥击 跑动 跳跃 对抗 其他"),
        ("motion_cues", "tag", "明显 一般 弱"),
        ("action_visibility", "tag", "清晰 一般 遮挡"),
    ),
    "美食": (
        ("food_stage", "tag", "制作 摆盘 品尝 展示 其他"),
        ("food_prominence", "tag", "主体 共享 背景"),
        ("detail_visibility", "tag", "清晰 一般 遮挡"),
    ),
    "人物": (
        ("people_count", "tag", "无人 单人 双人 多人"),
        ("visual_activity", "tag", "交流 操作 拍摄 独处 其他"),
        ("speech_role", "tag", "关键信息 情绪表达 过渡 无发言"),
    ),
    "风景": (
        ("environment", "tag", "自然 城市 室内 其他"),
        ("spatial_depth", "tag", "开阔 层次丰富 局部细节"),
        ("visual_focus", "tag", "明确 一般 分散"),
    ),
    "活动": (
        ("event_activity", "tag", "表演 讲话 庆祝 观礼 其他"),
        ("participation", "tag", "单人 小组 人群"),
        ("audience_response", "tag", "参与 观看 混合 不可见"),
    ),
    "产品": (
        ("handling", "tag", "持握 调整 静止 其他"),
        ("detail_visibility", "tag", "清晰 一般 遮挡"),
        ("product_prominence", "tag", "主体 共享 背景"),
    ),
    "通用": (
        ("subject_action", "tag", "静止 移动 交流 操作 其他"),
        ("subject_prominence", "tag", "主体 共享 背景"),
        ("composition_completeness", "tag", "完整 局部 遮挡"),
    ),
}


def _field_union():
    fields, seen = [], set()
    for field in (SCENE_TYPE, *COMMON_FIELDS,
                  *(f for group in SCENE_FIELDS.values() for f in group)):
        if field[0] not in seen:
            fields.append(field)
            seen.add(field[0])
    return tuple(fields)


FIELDS = _field_union()
LABELS = {
    "scene_type": "场景",
    "shot_size": "景别",
    "subject_type": "主体类型",
    "visual_quality": "画面质量",
    "action_form": "动作类型",
    "motion_cues": "动感线索",
    "action_visibility": "动作可见度",
    "food_stage": "美食阶段",
    "food_prominence": "食物突出度",
    "detail_visibility": "细节可见度",
    "people_count": "人数",
    "visual_activity": "可见行为",
    "speech_role": "发言作用",
    "environment": "环境",
    "spatial_depth": "空间层次",
    "visual_focus": "视觉中心",
    "event_activity": "活动类型",
    "participation": "参与形式",
    "audience_response": "观众反应",
    "handling": "持握调整",
    "product_prominence": "产品突出度",
    "subject_action": "主体行为",
    "subject_prominence": "主体突出度",
    "composition_completeness": "构图完整度",
}
ALIASES = {
    "scene_type": {
        "sport": "运动", "sports": "运动", "food": "美食",
        "person": "人物", "people": "人物", "landscape": "风景",
        "event": "活动", "product": "产品", "general": "通用",
    },
    "shot_size": {
        "wide": "远景", "wideshot": "远景", "longshot": "远景",
        "ws": "远景", "ls": "远景", "mediumshot": "中景",
        "ms": "中景", "closeup": "特写", "cu": "特写",
    },
    "subject_type": {
        "person": "人物", "people": "多人", "food": "食物",
        "object": "物品", "animal": "动物", "scenery": "景观",
        "other": "其他",
    },
    "visual_quality": {
        "normal": "正常", "poor": "欠佳", "unusable": "不可用",
    },
}

PROMPT_SNIPPET = (
    "每个分段除 desc 外，再给出三层结构化标签。"
    "desc 只写直接可见的主体、动作和大类环境，不判断是否高光。"
    "无法确认的具体地点、食材品种、液体/材料、品牌等细节一律省略并使用上位词，"
    "禁止凭经验补全。先按主体内容选择 scene_type，不是有人的都选人物：\n"
    "- 运动：体育动作是主体。\n"
    "- 美食：食物制作或展示是主体。\n"
    "- 人物：vlog、采访、说话或人物交流是主体。\n"
    "- 风景：自然环境或空间是主体。\n"
    "- 活动：演出、仪式或人群氛围是主体。\n"
    "- 产品：物品展示或演示是主体。\n"
    "- 通用：宠物、日常片段或无法清楚归类的内容。\n"
    "subject_type 表示主要主体类型；多人仅用于多个并列主要人物，"
    "不要仅因次要路人或拍摄者入镜就把主体改成多人。\n"
    "motion_cues 只指姿态展开、动作模糊等可见动感线索，不是实际速度；"
    "visual_activity 只写可见非语言行为，不猜讲话或对话；"
    "visual_focus 只指是否有清楚视觉中心，不是审美好坏；"
    "audience_response 只按可见观众动作判断，举手或舞动为参与、静看为观看，"
    "无法看到观众为不可见；handling 中持握不等于调整，更不等于操作演示，"
    "只有明确可见调节动作才用调整。\n"
    "每段只输出 scene_type、通用3项和当前场景专属3项，共7个可见字段；"
    "不要输出其他场景字段。不确定的字段可省略，禁止硬猜。"
    "人物段的 speech_role 不得凭画面猜台词，应省略并交由后续 ASR 叙事分析。\n"
    "受控词表如下，值使用中文。L1：\n"
    f"{SCENE_TYPE[0]}: {SCENE_TYPE[2]}\nL2 通用3项：\n"
    + "\n".join(f"{key}: {options}" for key, _, options in COMMON_FIELDS)
    + "\nL3 当前场景专属3项：\n"
    + "\n".join(
        scene + "：" + "；".join(
            f"{key}={options}" for key, _, options in fields)
        for scene, fields in SCENE_FIELDS.items())
)


def _token(value):
    return re.sub(r"[\s_./-]+", "", value).casefold()


def canonical_tag(key, value, options):
    if not isinstance(value, str):
        raise TypeError
    mapping = {_token(option): option for option in options.split()}
    for alias, canonical in ALIASES.get(key, {}).items():
        mapping[_token(alias)] = canonical
    if "_" in value and re.search(r"[一-鿿]", value):
        cn, en = value.split("_", 1)
        canonical = mapping.get(_token(cn))
        if canonical is None or mapping.get(_token(en)) != canonical:
            raise ValueError
        return canonical
    canonical = mapping.get(_token(value))
    if canonical is None:
        raise KeyError
    return canonical


def visible_fields(tags):
    scene = "通用"
    if isinstance(tags, dict) and tags.get("scene_type") is not None:
        try:
            scene = canonical_tag("scene_type", tags["scene_type"], SCENE_TYPE[2])
        except (KeyError, TypeError, ValueError):
            pass
    return [SCENE_TYPE[0], *(field[0] for field in COMMON_FIELDS),
            *(field[0] for field in SCENE_FIELDS[scene])]


def clean_tags(raw):
    clean, issues = {}, []
    if not isinstance(raw, dict):
        return clean, ["<非对象>"]
    if raw.get("scene_type") is not None:
        try:
            clean["scene_type"] = canonical_tag(
                "scene_type", raw["scene_type"], SCENE_TYPE[2])
        except (KeyError, TypeError, ValueError):
            issues.append("scene_type")
    options_map = {key: options for key, _, options in FIELDS}
    allowed = set(visible_fields(clean))
    for key, value in raw.items():
        if key == "scene_type":
            continue
        if key not in allowed:
            issues.append(key)
            continue
        if value is None or value == "":
            continue
        try:
            clean[key] = canonical_tag(key, value, options_map[key])
        except (KeyError, TypeError, ValueError):
            issues.append(key)
    return clean, issues


def tags_summary(clean):
    clean, _ = clean_tags(clean)
    parts = []
    for key in visible_fields(clean):
        value = clean.get(key)
        if value:
            parts.append(f"{LABELS[key]}{value}")
    return "；".join(parts)


def tag_display(value):
    if value is None or value == [] or value == "":
        return None
    vals = value if isinstance(value, list) else [value]
    return "/".join(str(t).split("_", 1)[1] if "_" in str(t) else str(t)
                    for t in vals)

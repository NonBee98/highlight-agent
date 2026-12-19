"""Local-only UI choices and visual scoring questions. No GPU imports."""

WEMM = 'WeMM 2B'
QWEN = 'Qwen3-VL 2B Q8'
INTERNVL = 'InternVL3.5 2B'
LOCAL_MODELS = (WEMM, QWEN, INTERNVL)

MANUAL_PAIR_PROMPT = (
    '左右是同一段视频的前后两帧。作为短片高光，画面是否清楚展示有意义的动作、关键变化或反应？'
    'A=是，值得保留；B=否，黑屏、纯字、无活动、普通重复或无意义晃动应低分。只答A或B。'
)

# 自动模式：两款模型的 A/B 先验不同，问题分开，均按原始对数优势判票。
QWEN_PAIR_PROMPT = (
    '只有极少数片段值得保留。'
    '只评蓝框。'
    'AUTO EVENT 是动作序列，AUTO DETAIL 下排是放大图。'
    '与灰底相邻片段相比，蓝框中有没有决定性看点？A=有，保留高潮、表情或独特细节。'
    'B=没有，删除普通过程、等待、相似重复和空景。'
    '拿不准时必须选 B。'
    '只输出字母。'
)

PAIR_PROMPT = (
    '剪高光。'
    '只看蓝框这一段，AUTO EVENT 为连续动作，AUTO DETAIL 下排为放大。'
    '框外只供比较。'
    '默认选B：仅拍到主体、平淡过程、对焦准备、重复和收尾都删。'
    '只有画面清楚捕捉到动作高峰、独特反应或关键细节才选A。'
    '看不出独特看点就删。'
    '只答 A 或 B。'
)

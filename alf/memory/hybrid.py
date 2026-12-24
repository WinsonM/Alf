"""四层混合记忆存储底座（Layered Hybrid Memory Store）。

目录规范（默认位于 data/memory/，可通过 ALF_MEMORY_DIR 覆盖）：
memory/
├── agent_persona.md         # 【常驻】Agent 独立人设（性格底色、说话节奏、交互分寸，与用户习惯严格分离）
├── INDEX.md                 # 【常驻】用户核心锚点（基础身份、沟通偏好、硬性红线，严格 < 600 字）
├── domains/                 # 【按需加载】分领域长期记忆（顶部含 YAML frontmatter: name, description）
│   ├── relationships.md     # 关系网络摘要（由 relation_graph.json 同步生成）
│   ├── habits_and_taste.md  # 饮食、作息、出行、消费、健身等生活习惯
│   └── ongoing_projects.md  # 长期个人项目、重要阶段经历与关键消歧义事实
├── state/                   # 【结构化读写】高频变动与联想推理状态库
│   ├── active_tasks.json    # 明确待办、日程、周期提醒、双向约定
│   ├── pending_threads.json # 悬置意图线索池（触发 [ASSOCIATION_HINT]）
│   └── relation_graph.json  # 带时间衰减与角色/语气标签的关系边（触发 [RELATION_SHIFT_HINT]）
└── logs/                    # 【追加流水】按月归档的原始交互事件流 YYYY-MM.jsonl
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from alf import prefs, prompts
from alf.text import clean, clean_sentence, cut, squash, tokens

log = logging.getLogger("alf.memory.hybrid")

INDEX_HARD_LIMIT = 600
INDEX_TARGET_BUDGET = 575

DOMAIN_SPECS: dict[str, tuple[str, str]] = {
    "relationships": (
        "人际关系网络",
        "用户的人际关系网络、家人朋友同学同事导师的身份角色、互动语气基线与近期关系变化摘要",
    ),
    "habits_and_taste": (
        "生活习惯与偏好",
        "用户的健身训练重量与身体数据、饮食口味与忌口过敏、作息规律、出行与消费等日常生活习惯",
    ),
    "ongoing_projects": (
        "长期项目与关键经历",
        "用户的长期个人项目、学业课程与工作进展、关键人生经历节点、阶段摘要与操作经验消歧义事实",
    ),
}

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.S)
_HABIT_TOPIC_CUES = re.compile(r"健身|训练|运动|饮食|口味|作息|睡眠|穿搭|消费|咖啡|过敏|体检|身体|体重", re.I)
_PROJECT_TOPIC_CUES = re.compile(r"comp\d+|项目|课程|论文|工作|实习|面试|开发|重构|旅行|搬家|签证|毕业|agent|alf", re.I)
_COMM_PREF_CUES = re.compile(
    r"说话|语气|回复|沟通|简短|啰嗦|表情|emoji|汇报|追问|别老问|口吻|称呼|人味|像朋友|像秘书|播报|聊天时|发消息",
    re.I,
)
_PLACE_SYNONYM_FILLER = re.compile(
    r"^(?:我|用户)?(?:现在|目前|已经|刚刚?|一直)?(?:住在|常住在?|定居在?|生活在|家在|人在|现在人在|位于)"
    r"|[，。！？!?\s]+|(?:市|家里|家中|那边|这边)$"
)
_NON_FACT_SECTION_PREFIXES = ("近期阶段摘要", "已验证的操作经验", "补充关系事实")
_DEFAULT_FACT_SECTIONS: dict[str, str] = {
    "ongoing_projects": "## 项目进展与关键经历",
    "habits_and_taste": "## 健身数据与日常习惯",
}

RELATIONSHIP_TIERS: tuple[str, ...] = ("核心亲密", "紧密协作", "普通熟人")
_ESTRANGED_ROLE_CUES = re.compile(r"前任|前女友|前男友|前合伙人|拆伙|散伙|断交|绝交|闹翻|拉黑")
_CORE_INTIMATE_ROLE_CUES = re.compile(
    r"家人|爸|妈|父母|母亲|父亲|老婆|老公|妻子|丈夫|伴侣|对象|女朋友|男朋友|女友|男友|未婚|"
    r"亲姐|亲哥|亲妹|亲弟|姐姐|哥哥|弟弟|妹妹|儿子|女儿|爷爷|奶奶|外公|外婆|闺蜜|死党|挚友|发小"
)
_CLOSE_COLLAB_ROLE_CUES = re.compile(
    r"导师|老板|上司|主管|领导|合伙人|搭档|室友|组员|队友|同事|同门|客户|教授|老师"
)

_THREAD_DATE_STRIP = re.compile(
    r"\d{2,4}\s*年|\d{1,2}\s*月\s*\d{1,2}\s*[日号]?|\d{1,2}\s*[日号]|"
    r"(?:上|下|这|本)个?(?:月|周|星期)[一二三四五六日天]?|周[一二三四五六日天]|星期[一二三四五六日天]|"
    r"今天|明天|后天|昨天|前天|今年|明年|去年|年底|年初|月底|月初|早上|上午|中午|下午|傍晚|晚上|夜里|"
    r"\d{1,2}:\d{2}|\d+\s*(?:点半?|个小时|分钟|天)"
)
_THREAD_SPLIT_DELIMS = re.compile(
    r"[，,。！？!?；;：:、/\s（）()【】\[\]「」『』\"'·—\-]+|"
    r"(?:一直想|在想要不要|纠结要不要|考虑要不要|盘算着|琢磨着|有空想|过阵子想|放假想|这学期|下学期|上学期|"
    r"不知道|要不要|准备|打算|考虑|纠结|可能|觉得|已经|正在|刚刚|顺便|一起|之后|之前|完了|回来|"
    r"约了|坐了?|乘了?|搭了?|去了?|回(?:到)?|来到?|到了?|上了?|在|有|和|跟|与|给|把|被|让|去|到|从|的|了|着|过)"
)
_THREAD_STOPWORDS = {
    "自己", "用户", "今天", "明天", "后天", "昨天", "前天", "之后", "之前", "最近", "准备", "打算",
    "不知道", "觉得", "可能", "一下", "一些", "一个", "事情", "考虑", "纠结", "结果", "学期", "时候",
    "地方", "东西", "问题", "方面", "情况", "开始", "结束", "目前", "现在",
}
_THREAD_BAD_FRAGMENT = re.compile(r"^[年月日号周点分秒上下这本个]|[年月日号]$")

_md_cache: dict[str, tuple[int, str]] = {}
_domain_cache: dict[str, tuple[int, DomainDoc]] = {}
_log_tail_ids: dict[str, set[int]] = {}


@dataclass(frozen=True)
class DomainDoc:
    name: str
    description: str
    body: str
    path: Path
    mtime_ns: int


def is_initialized(memory_dir: Path | None) -> bool:
    """判断该记忆目录是否已启用四层混合记忆结构。"""
    if memory_dir is None or not memory_dir.is_dir():
        return False
    return (
        (memory_dir / "INDEX.md").is_file()
        or (memory_dir / "agent_persona.md").is_file()
        or (memory_dir / "domains").is_dir()
        or (memory_dir / "state").is_dir()
    )


def ensure_dirs(memory_dir: Path) -> None:
    for sub in ("domains", "state", "logs"):
        (memory_dir / sub).mkdir(parents=True, exist_ok=True)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    old_mtime = path.stat().st_mtime_ns if path.exists() else None
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    if old_mtime is not None and path.stat().st_mtime_ns <= old_mtime:
        bumped = old_mtime + 1_000_000
        os.utime(path, ns=(bumped, bumped))
    _md_cache.pop(str(path), None)
    _domain_cache.pop(str(path), None)


def _atomic_write_json(path: Path, data: Any) -> None:
    _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _read_cached_text(path: Path) -> str:
    if not path.is_file():
        return ""
    key = str(path)
    try:
        stamp = path.stat().st_mtime_ns
        cached = _md_cache.get(key)
        if cached and cached[0] == stamp:
            return cached[1]
        body = path.read_text(encoding="utf-8").strip()
        _md_cache[key] = (stamp, body)
        return body
    except OSError:
        return _md_cache.get(key, (0, ""))[1]


# --- 1. YAML Frontmatter 解析与渲染 ---------------------------------------------------

def render_frontmatter(name: str, description: str) -> str:
    clean_name = clean(name, 60)
    clean_desc = clean(description, 240)
    return f"---\nname: {clean_name}\ndescription: {clean_desc}\n---\n"


def parse_domain_markdown(raw: str, path: Path, mtime_ns: int = 0) -> DomainDoc:
    m = _FRONTMATTER_RE.match(raw or "")
    if not m:
        stem = path.stem
        default_desc = DOMAIN_SPECS.get(stem, (stem, stem))[1]
        return DomainDoc(name=stem, description=default_desc, body=(raw or "").strip(), path=path, mtime_ns=mtime_ns)
    header_block, body = m.group(1), m.group(2).strip()
    meta: dict[str, str] = {}
    for line in header_block.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    name = meta.get("name") or path.stem
    description = meta.get("description") or DOMAIN_SPECS.get(name, (name, name))[1]
    return DomainDoc(name=name, description=description, body=body, path=path, mtime_ns=mtime_ns)


def read_domain_doc(path: Path) -> DomainDoc | None:
    if not path.is_file():
        return None
    key = str(path)
    try:
        stamp = path.stat().st_mtime_ns
        cached = _domain_cache.get(key)
        if cached and cached[0] == stamp:
            return cached[1]
        raw = path.read_text(encoding="utf-8")
        doc = parse_domain_markdown(raw, path, stamp)
        _domain_cache[key] = (stamp, doc)
        return doc
    except OSError:
        cached = _domain_cache.get(key)
        return cached[1] if cached else None


def list_domain_docs(memory_dir: Path) -> list[DomainDoc]:
    dom_dir = memory_dir / "domains"
    if not dom_dir.is_dir():
        return []
    out = []
    for p in sorted(dom_dir.glob("*.md")):
        if doc := read_domain_doc(p):
            out.append(doc)
    return out


# --- 2. 常驻层：agent_persona.md 与 INDEX.md (< 600 字) ---------------------------------

def build_agent_persona_md(
    persona_card: dict[str, str],
    style_prefs: dict[str, Any] | None = None,
    persona_notes: list[str] | tuple[str, ...] = (),
) -> str:
    """生成 Agent 独立人设文档（严格聚焦 Agent 自身底色、说话节奏与交互分寸，不混入用户习惯）。"""
    sp = style_prefs or {}
    name = clean(persona_card.get("persona.name") or prompts.PERSONA_LABEL, 20) or prompts.PERSONA_LABEL
    preset = sp.get("style.preset", "friend")
    preset_desc = {
        "friend": "像熟识的朋友发消息：短句、口语、有来有回，通常 1–3 行把话说清，不端架子也不说教。",
        "brief": "简短直接：一句话把要紧事说清，不寒暄、不绕弯。",
        "secretary": "得力秘书：礼貌、有条理，列清选项与执行进展。",
    }.get(preset, "自然口语、简短利落。")
    emoji_rule = "可克制点缀表情符号，不连续刷屏。" if sp.get("style.emoji", True) else "不使用表情符号。"

    lines = [
        f"# Agent 独立人设（{name}）",
        "",
        "## 核心身份与性格底色",
        f"- 名字：{name}",
    ]
    for key, label in (
        ("persona.identity", "身份"),
        ("persona.traits", "性格"),
        ("persona.likes", "喜好与雷点"),
        ("persona.bond", "与用户的关系定位"),
    ):
        if val := clean(persona_card.get(key, "")):
            lines.append(f"- {label}：{val}")

    lines += [
        "",
        "## 说话节奏与独立边界",
    ]
    if voice := clean(persona_card.get("persona.voice", "")):
        lines.append(f"- 语言基调：{voice}")
    lines += [
        f"- 节奏档位：{preset_desc}",
        f"- 表情策略：{emoji_rule}",
        "- 人格独立红线：保持自身稳定的性格底色与语言节奏，绝不模仿用户的个人口癖、语气词或说话毛病；客服套话与机械报告腔一律禁止。",
        "",
        "## 交互分寸",
        "- 办实事优先：先核实、先调用工具拿到真实回执，再开口确认；判断不了或未获确认前绝不擅自替用户拍板。",
        "- 联想与试探分寸：察觉用户可能开启了旧计划时，先把眼前问题答透，只在结尾轻声顺带确认一句；察觉人际关系气氛微妙时，不动声色收敛调侃，绝不当面点破猜测以免显得像在监控用户。",
    ]
    clean_notes = [clean(n, 100) for n in persona_notes if clean(n)]
    if clean_notes:
        lines += ["", "## 一贯自述（保持前后一致）", *(f"- {n}" for n in clean_notes[-8:])]
    return "\n".join(lines).strip() + "\n"


def enforce_index_budget(content: str, limit: int = INDEX_HARD_LIMIT) -> str:
    """严格保证 INDEX.md 总字符数 < 600 字，超出时自底向上按条目优雅裁剪。"""
    text = content.strip() + "\n"
    if len(text) < limit:
        return text
    lines = text.splitlines()
    # 先尝试缩短过长的单行列表项
    shortened = [
        (line[:56].rstrip() + "…") if line.startswith("- ") and len(line) > 58 else line
        for line in lines
    ]
    text = "\n".join(shortened).strip() + "\n"
    if len(text) < limit:
        return text
    # 若仍超出，从各节末尾倒序移除非标题次要项，优先保留顶部身份与底部红线
    kept = list(shortened)
    idx = len(kept) - 1
    while len("\n".join(kept).strip()) + 1 >= limit and idx >= 0:
        line = kept[idx]
        if line.startswith("- "):
            kept.pop(idx)
        idx -= 1
    result = "\n".join(kept).strip()
    if len(result) + 1 >= limit:
        result = result[: limit - 4].rstrip() + "…"
    return result + "\n"


def is_communication_preference(text: str) -> bool:
    """判断一条无 topic 的 preference 是否属于对助理沟通风格/汇报方式的偏好（而非饮食/生活习惯）。"""
    return bool(_COMM_PREF_CUES.search(text or ""))


def is_synonymous_place_fact(text: str, place_val: str) -> bool:
    """若已从 location 配置输出了当前城市（如「扬州」），识别同义的短住处条目（如「住在扬州」「人在扬州」）。"""
    p = clean(place_val).rstrip("市")
    t = clean(text)
    if not p or not t or len(t) > max(len(p) + 10, 16):
        return False
    stripped = _PLACE_SYNONYM_FILLER.sub("", t).strip().rstrip("市")
    return bool(stripped) and stripped.lower() == p.lower()


def build_index_md(
    *,
    user_name: str = "",
    location: dict[str, str] | None = None,
    identity_lines: list[str] | tuple[str, ...] = (),
    preference_lines: list[str] | tuple[str, ...] = (),
    redline_lines: list[str] | tuple[str, ...] = (),
) -> str:
    """构建用户核心锚点 INDEX.md，严格保证总字数 < 600 字。"""
    loc = location or {}
    lines = ["# 用户核心锚点（INDEX）", "", "## 基础身份与所在地"]
    if clean_name := clean(user_name, 24):
        lines.append(f"- 称呼：{clean_name}")
    tz_val = clean(loc.get("location.tz", ""), 40)
    place_val = clean(loc.get("location.place", ""), 40)
    notes_val = clean(loc.get("location.notes", ""), 60)
    if place_val or tz_val:
        where = f"{place_val}（{tz_val}）" if (place_val and tz_val and place_val != tz_val) else (place_val or tz_val)
        if notes_val:
            where += f"，{notes_val}"
        lines.append(f"- 当前所在地与时区：{where}")
    seen_identity: set[str] = set()
    id_added = 0
    for item in identity_lines:
        if place_val and is_synonymous_place_fact(item, place_val):
            continue
        s = cut(item, 60)
        key = squash(s)
        if s and key not in seen_identity:
            seen_identity.add(key)
            lines.append(f"- {s}")
            id_added += 1
            if id_added >= 6:
                break

    lines += ["", "## 沟通偏好与核心画像"]
    pref_added = 0
    seen_pref: set[str] = set()
    for item in preference_lines:
        s = cut(item, 54)
        key = squash(s)
        if s and key not in seen_pref:
            seen_pref.add(key)
            lines.append(f"- {s}")
            pref_added += 1
            if pref_added >= 6:
                break
    if not pref_added:
        lines.append("- 偏好自然直接的交流，重实效、讨厌啰嗦铺垫")

    lines += ["", "## 硬性红线（必须遵守）"]
    red_added = 0
    seen_red: set[str] = set()
    for item in redline_lines:
        s = cut(item, 56)
        key = squash(s)
        if s and key not in seen_red:
            seen_red.add(key)
            lines.append(f"- {s}")
            red_added += 1
            if red_added >= 8:
                break
    if not red_added:
        lines.append("- 未经确认不得擅自外发邮件或编造未执行的回执")

    rendered = enforce_index_budget("\n".join(lines), limit=INDEX_HARD_LIMIT)
    assert len(rendered) < INDEX_HARD_LIMIT
    return rendered


def has_resident_persona(memory_dir: Path | None) -> bool:
    """判断混合记忆目录下是否已存在非空的常驻 agent_persona.md。"""
    if memory_dir is None or not memory_dir.is_dir():
        return False
    return bool(_read_cached_text(memory_dir / "agent_persona.md"))


def read_agent_name(memory_dir: Path | None, explicit_name: str = "") -> str:
    """读取当前生效的 Agent 名字（优先显式参数，其次从 agent_persona.md 提取，兜底 PERSONA_LABEL）。"""
    if clean(explicit_name):
        return clean(explicit_name, 24)
    if memory_dir is not None and memory_dir.is_dir():
        persona_text = _read_cached_text(memory_dir / "agent_persona.md")
        if persona_text:
            if m := re.search(r"^- 名字：(.+)$", persona_text, re.M):
                if found := clean(m.group(1), 24):
                    return found
            if m := re.search(r"^# Agent 独立人设（([^）]+)）", persona_text, re.M):
                if found := clean(m.group(1), 24):
                    return found
    return clean(prompts.PERSONA_LABEL, 24) or "Alf"


def is_self_agent(edge_or_item: dict[str, Any], agent_name: str = "") -> bool:
    """统一判断关系节点是否为 Agent 自身（同时检查 name、aliases、默认名 Alf 与当前人设名）。"""
    if not isinstance(edge_or_item, dict):
        return False
    self_names = {"alf", clean(prompts.PERSONA_LABEL).lower()}
    if clean(agent_name):
        self_names.add(clean(agent_name).lower())
    self_names.discard("")

    raw_names = [clean(edge_or_item.get("name") or "")]
    for a in edge_or_item.get("aliases") or []:
        if clean(a):
            raw_names.append(clean(a))
    lowered = {n.lower() for n in raw_names if n}
    if not lowered:
        return False
    if lowered & self_names:
        return True
    role = clean(edge_or_item.get("baseline_role") or edge_or_item.get("role") or "")
    if "私人助理" in role and ("好感度" in role or "alf" in role.lower()):
        return True
    return False


def read_resident_prefix(memory_dir: Path | None) -> str:
    """读取常驻 System Prompt 顶部的 agent_persona.md + INDEX.md（缓存友好前缀）。"""
    if memory_dir is None or not memory_dir.is_dir():
        return ""
    persona_text = _read_cached_text(memory_dir / "agent_persona.md")
    index_text = _read_cached_text(memory_dir / "INDEX.md")
    if not persona_text and not index_text:
        return ""
    blocks = []
    if persona_text:
        blocks.append(persona_text)
    if index_text:
        if len(index_text) >= INDEX_HARD_LIMIT:
            index_text = enforce_index_budget(index_text, limit=INDEX_HARD_LIMIT).strip()
        blocks.append(index_text)
    return "\n\n".join(blocks)


# --- 3. 分领域长期记忆（domains/*.md）路由归类与增量更新 -------------------------------

def classify_fact_target(category: str, topic: str | None, slot: str | None, text: str) -> str:
    """决定一条事实应归入哪个层级/领域文件：index | relationships | habits_and_taste | ongoing_projects。"""
    cat = (category or "other").strip()
    top = (topic or "").strip()
    sl = (slot or "").strip()
    if cat == "feedback":
        return "index"
    if cat == "location":
        if sl == "住处":
            return "index"
        if not top and not re.search(r"\d+月\d+[日号]?|回国|出差|旅行|旅游|落地|飞", text or ""):
            return "index"
        return "ongoing_projects"
    if cat in ("important_date", "contact") and not top:
        return "index"
    if cat == "relationship":
        return "relationships"
    if cat == "preference" and not top and is_communication_preference(text):
        return "index"
    if cat in ("health", "preference"):
        return "habits_and_taste"
    if top and _HABIT_TOPIC_CUES.search(top):
        return "habits_and_taste"
    if top and _PROJECT_TOPIC_CUES.search(top):
        return "ongoing_projects"
    if cat in ("study_work", "moment"):
        return "ongoing_projects"
    if _HABIT_TOPIC_CUES.search(text or ""):
        return "habits_and_taste"
    return "ongoing_projects"


def ensure_default_domains(memory_dir: Path) -> None:
    ensure_dirs(memory_dir)
    for slug, (title, desc) in DOMAIN_SPECS.items():
        path = memory_dir / "domains" / f"{slug}.md"
        if not path.is_file():
            body = f"{render_frontmatter(slug, desc)}\n# {title}\n\n（暂无记录）\n"
            _atomic_write_text(path, body)


def format_fact_bullet(
    fact_id: int,
    text: str,
    *,
    topic: str | None = None,
    slot: str | None = None,
    recorded_at: int | None = None,
    quote: str | None = None,
    tz: tzinfo = ZoneInfo("Australia/Sydney"),
) -> str:
    prefix_bits = []
    if topic:
        prefix_bits.append(topic)
    if slot and slot != topic:
        prefix_bits.append(slot)
    tag = f"[{ ' · '.join(prefix_bits) }] " if prefix_bits else ""
    date_str = f"（{datetime.fromtimestamp(recorded_at, tz):%Y-%m-%d}）" if recorded_at else ""
    quote_str = f" —— 原话：「{cut(quote, 45)}」" if quote else ""
    return f"- #{fact_id} {tag}{clean(text)}{date_str}{quote_str}"


def format_compaction_bullet(level: str, period: str, importance: int, summary: str, *, max_chars: int = 480) -> str:
    """格式化阶段摘要条目，按完整句号边界安全截断，杜绝末尾留半句话。"""
    lvl = "日摘要" if level == "day" else "周摘要"
    safe_summary = clean_sentence(summary, max_chars)
    return f"- [{lvl} · {period}]（重要度 {importance}/10）{safe_summary}"


def _is_non_fact_section_heading(stripped_line: str) -> bool:
    if not stripped_line.startswith("## "):
        return False
    heading_title = stripped_line[3:].strip()
    return any(heading_title.startswith(prefix) for prefix in _NON_FACT_SECTION_PREFIXES)


def upsert_domain_fact(
    memory_dir: Path,
    domain: str,
    *,
    fact_id: int,
    text: str,
    topic: str | None = None,
    slot: str | None = None,
    recorded_at: int | None = None,
    quote: str | None = None,
    superseded_ids: list[int] | tuple[int, ...] = (),
    tz: tzinfo = ZoneInfo("Australia/Sydney"),
) -> Path:
    """将一条新事实增量合入 domains/<domain>.md 的主事实列表章节，绝不追加到阶段摘要或 SOP 章节之后。"""
    ensure_default_domains(memory_dir)
    path = memory_dir / "domains" / f"{domain}.md"
    doc = read_domain_doc(path)
    title_default, desc_default = DOMAIN_SPECS.get(domain, (domain, domain))
    name = doc.name if doc else domain
    desc = doc.description if doc else desc_default
    existing_lines = doc.body.splitlines() if doc and doc.body else [f"# {title_default}"]

    drop_prefixes = {f"- #{sid} " for sid in [fact_id, *superseded_ids]}
    slot_tag = f"[{topic} · {slot}] " if (topic and slot and slot != topic) else (f"[{slot}] " if slot else "")

    kept: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if stripped == "（暂无记录）":
            continue
        if any(stripped.startswith(p) for p in drop_prefixes):
            continue
        # 同一槽位（slot）冲突时以最新时间戳条目覆盖
        if slot_tag and stripped.startswith("- #") and slot_tag in stripped:
            continue
        kept.append(line)

    if not any(line.startswith("# ") for line in kept):
        kept.insert(0, f"# {title_default}")
    bullet = format_fact_bullet(
        fact_id, text, topic=topic, slot=slot, recorded_at=recorded_at, quote=quote, tz=tz,
    )

    # 定位第一个事实章节（非「近期阶段摘要」「已验证的操作经验」等附加节）的末尾、下一个 ## 标题之前插入
    h2_indices = [i for i, ln in enumerate(kept) if ln.strip().startswith("## ")]
    fact_sec_idx = next((i for i in h2_indices if not _is_non_fact_section_heading(kept[i].strip())), None)

    if fact_sec_idx is not None:
        next_sec_idx = next((i for i in h2_indices if i > fact_sec_idx), len(kept))
        insert_at = next_sec_idx
        while insert_at > fact_sec_idx + 1 and kept[insert_at - 1].strip() == "":
            insert_at -= 1
        kept.insert(insert_at, bullet)
        if next_sec_idx < len(kept) - 1 or (insert_at + 1 < len(kept) and kept[insert_at + 1].strip().startswith("## ")):
            if insert_at + 1 < len(kept) and kept[insert_at + 1].strip() != "":
                kept.insert(insert_at + 1, "")
    elif h2_indices:
        # 文件仅有阶段摘要 / SOP 等非事实二级章节：在首个非事实章节前补齐主事实章节标题并插入
        first_non_fact = h2_indices[0]
        sec_heading = _DEFAULT_FACT_SECTIONS.get(domain, "## 核心记录")
        block = ["", sec_heading, bullet, ""]
        while first_non_fact > 0 and kept[first_non_fact - 1].strip() == "":
            kept.pop(first_non_fact - 1)
            first_non_fact -= 1
        kept[first_non_fact:first_non_fact] = block
    else:
        if kept and kept[-1].strip() != "" and not kept[-1].startswith("- "):
            kept.append("")
        kept.append(bullet)

    rendered = f"{render_frontmatter(name, desc)}\n" + "\n".join(kept).strip() + "\n"
    _atomic_write_text(path, rendered)
    return path


def remove_fact_from_files(memory_dir: Path, fact_id: int) -> None:
    """当一条记忆被 forget 时，从 domains/*.md 中移除对应 #id 行。"""
    if not is_initialized(memory_dir):
        return
    needle = f"- #{fact_id} "
    for doc in list_domain_docs(memory_dir):
        lines = doc.body.splitlines()
        filtered = [ln for ln in lines if not ln.strip().startswith(needle)]
        if len(filtered) != len(lines):
            body = "\n".join(filtered).strip() or f"# {DOMAIN_SPECS.get(doc.name, (doc.name, ''))[0]}\n\n（暂无记录）"
            _atomic_write_text(doc.path, f"{render_frontmatter(doc.name, doc.description)}\n{body}\n")


def refresh_index_from_db(conn: sqlite3.Connection, cfg, memory_dir: Path) -> Path:
    """从当前有效核心事实、location.md、印象与 feedback 红线重新生成 < 600 字的 INDEX.md。"""
    current_prefs = prefs.load(conn, cfg)
    loc = {k: str(current_prefs.get(k, "")) for k in prompts.LOCATION_PARTS}
    user_name = str(current_prefs.get("style.user_name") or "")

    rows = conn.execute(
        "SELECT id, category, text, topic, slot FROM facts WHERE valid_to IS NULL ORDER BY recorded_at DESC, id DESC"
    ).fetchall()
    place_val = clean(loc.get("location.place", ""))
    identity_lines: list[str] = []
    pref_lines: list[str] = []
    redline_lines: list[str] = []
    for r in rows:
        cat, top, sl, txt = r["category"], r["topic"], r["slot"], r["text"]
        target = classify_fact_target(cat, top, sl, txt)
        if target != "index":
            continue
        if cat == "feedback":
            redline_lines.append(txt)
        elif cat == "preference":
            pref_lines.append(txt)
        elif cat == "location":
            if place_val and is_synonymous_place_fact(txt, place_val):
                continue
            if sl == "住处":
                identity_lines.insert(0, txt)
            else:
                identity_lines.append(txt)
        elif top is None and cat in ("important_date", "contact", "study_work", "other"):
            identity_lines.append(txt)

    if extra := clean(current_prefs.get("style.extra") or "", 80):
        redline_lines.insert(0, extra)

    imp_rows = conn.execute(
        "SELECT text FROM impressions WHERE status = 'current' AND formed_at IS NOT NULL ORDER BY seen_at DESC LIMIT 4"
    ).fetchall()
    for r in imp_rows:
        pref_lines.append(f"画像：{r['text']}")

    content = build_index_md(
        user_name=user_name,
        location=loc,
        identity_lines=identity_lines,
        preference_lines=pref_lines,
        redline_lines=redline_lines,
    )
    path = memory_dir / "INDEX.md"
    _atomic_write_text(path, content)
    return path


def refresh_agent_persona_from_db(conn: sqlite3.Connection, cfg, memory_dir: Path) -> Path:
    """从当前人设配置与自述笔记同步生成 agent_persona.md。"""
    current_prefs = prefs.load(conn, cfg)
    base_card = prompts.persona_defaults()
    card = {k: str(current_prefs.get(k, base_card[k])) for k in prompts.PERSONA_PARTS}
    note_rows = conn.execute(
        "SELECT text FROM persona_notes WHERE removed_at IS NULL ORDER BY id ASC LIMIT 20"
    ).fetchall()
    content = build_agent_persona_md(card, current_prefs, [r["text"] for r in note_rows])
    path = memory_dir / "agent_persona.md"
    _atomic_write_text(path, content)
    return path


# --- 4. 结构化状态库（state/*.json）与 relationships.md 同步 ---------------------------

def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load_active_tasks(memory_dir: Path) -> dict[str, Any]:
    data = _load_json(memory_dir / "state" / "active_tasks.json", {})
    return data if isinstance(data, dict) else {}


def save_active_tasks(memory_dir: Path, payload: dict[str, Any]) -> Path:
    path = memory_dir / "state" / "active_tasks.json"
    _atomic_write_json(path, payload)
    return path


def sync_active_tasks_from_db(conn: sqlite3.Connection, memory_dir: Path, tz: tzinfo, now_ts: int) -> Path:
    """将数据库中的活跃提醒、双向约定与近期日程同步至 state/active_tasks.json。"""
    rem_rows = conn.execute(
        "SELECT id, title, due_at, lead_minutes, notify_at, tz, recurrence, status"
        " FROM reminders WHERE status = 'pending' ORDER BY due_at"
    ).fetchall()
    reminders_list = [
        {
            "id": r["id"],
            "title": r["title"],
            "due_at": r["due_at"],
            "due_iso": datetime.fromtimestamp(r["due_at"], ZoneInfo(r["tz"])).isoformat(timespec="minutes"),
            "lead_minutes": r["lead_minutes"],
            "tz": r["tz"],
            "recurrence": r["recurrence"],
            "status": r["status"],
        }
        for r in rem_rows
    ]
    pact_rows = conn.execute(
        "SELECT id, text, who, standing, due_at, status FROM pacts WHERE status = 'active' ORDER BY id"
    ).fetchall()
    pacts_list = [
        {
            "id": r["id"],
            "text": r["text"],
            "who": r["who"],
            "standing": bool(r["standing"]),
            "due_at": r["due_at"],
            "due_iso": datetime.fromtimestamp(r["due_at"], tz).isoformat(timespec="minutes") if r["due_at"] else None,
            "status": r["status"],
        }
        for r in pact_rows
    ]
    cal_rows = conn.execute(
        "SELECT event_id, title, start_at, end_at, all_day, location, calendar, by_alf"
        " FROM calendar_events WHERE end_at >= ? ORDER BY start_at LIMIT 50",
        (now_ts,),
    ).fetchall()
    cal_list = [
        {
            "event_id": r["event_id"],
            "title": r["title"],
            "start_at": r["start_at"],
            "start_iso": datetime.fromtimestamp(r["start_at"], tz).isoformat(timespec="minutes"),
            "end_at": r["end_at"],
            "all_day": bool(r["all_day"]),
            "location": r["location"] or "",
            "calendar": r["calendar"] or "",
            "by_alf": bool(r["by_alf"]),
        }
        for r in cal_rows
    ]
    payload = {
        "updated_at": now_ts,
        "reminders": reminders_list,
        "pacts": pacts_list,
        "calendar_events": cal_list,
    }
    return save_active_tasks(memory_dir, payload)


def load_pending_threads(memory_dir: Path) -> list[dict[str, Any]]:
    raw = _load_json(memory_dir / "state" / "pending_threads.json", [])
    if isinstance(raw, dict) and isinstance(raw.get("threads"), list):
        return list(raw["threads"])
    return list(raw) if isinstance(raw, list) else []


def save_pending_threads(memory_dir: Path, threads: list[dict[str, Any]]) -> Path:
    path = memory_dir / "state" / "pending_threads.json"
    _atomic_write_json(path, threads)
    return path


def load_relation_graph(memory_dir: Path) -> list[dict[str, Any]]:
    raw = _load_json(memory_dir / "state" / "relation_graph.json", [])
    if isinstance(raw, dict) and isinstance(raw.get("relations"), list):
        return list(raw["relations"])
    return list(raw) if isinstance(raw, list) else []


def save_relation_graph(memory_dir: Path, edges: list[dict[str, Any]]) -> Path:
    path = memory_dir / "state" / "relation_graph.json"
    _atomic_write_json(path, edges)
    return path


def extract_thread_keywords(
    text: str,
    topic: str = "",
    llm_keywords: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """提取悬置线索的完整语义触发词：严禁使用滑窗 2-gram 碎片，优先采用 LLM 完整词，兜底提取有语义的代号与词组并过滤日期碎片。"""
    def _valid_kw(raw: str) -> str:
        w = clean(raw, 20)
        if not w:
            return ""
        w = _THREAD_DATE_STRIP.sub("", w).strip()
        if len(w) < 2 or w.isdigit() or w.lower() == "alf":
            return ""
        if w in _THREAD_STOPWORDS or _THREAD_BAD_FRAGMENT.search(w):
            return ""
        return w

    out: list[str] = []
    for kw in llm_keywords:
        cleaned = _valid_kw(str(kw))
        if cleaned and cleaned.lower() not in {x.lower() for x in out}:
            out.append(cleaned)
    if out:
        return out[:6]

    combined = f"{topic} {text}".strip()
    if "回中国" in combined or "回国" in combined:
        out.append("回国")

    no_dates = _THREAD_DATE_STRIP.sub(" ", combined)
    # 1) 提取完整英文/课程/人名代号（如 COMP5339、nik、Fiona）
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9_-]{1,19}", no_dates):
        code = m.group(0)
        if code.lower() != "alf" and code.lower() not in {x.lower() for x in out}:
            out.append(code)

    # 2) 去除英文后按虚词、介词、助词与标点切分完整中文语义片段（绝不滑窗 2-gram）
    zh_only = re.sub(r"[A-Za-z0-9_-]+", " ", no_dates)
    for chunk in _THREAD_SPLIT_DELIMS.split(zh_only):
        c = _valid_kw(chunk)
        if not c:
            continue
        if len(c) <= 6:
            if c.lower() not in {x.lower() for x in out}:
                out.append(c)
        else:
            # 超长短语保留头部核心主体词或尾部动作名词，避免整句混入
            tail = _valid_kw(c[-4:])
            head = _valid_kw(c[:4])
            for part in (head, tail):
                if part and part.lower() not in {x.lower() for x in out}:
                    out.append(part)

    if not out:
        fallback = _valid_kw(clean(topic or text)[:10])
        if fallback:
            out.append(fallback)
    return out[:6]


def reconcile_expired_fact_threads(
    conn: sqlite3.Connection | None,
    threads: list[dict[str, Any]],
    now_ts: int | None = None,
) -> bool:
    """自动关闭数据库中已失效（valid_to IS NOT NULL、aftermath='done' 或已过 expires_at）的 fact_<n> 悬置线索。"""
    if conn is None or not threads:
        return False
    fact_map: dict[int, list[dict[str, Any]]] = {}
    for thr in threads:
        if thr.get("status") == "closed":
            continue
        tid = str(thr.get("id") or "")
        if m := re.match(r"^fact_(\d+)$", tid):
            fact_map.setdefault(int(m.group(1)), []).append(thr)
    if not fact_map:
        return False

    placeholders = ",".join("?" for _ in fact_map)
    rows = conn.execute(
        f"SELECT id, valid_to, expires_at, aftermath FROM facts WHERE id IN ({placeholders})",
        tuple(fact_map.keys()),
    ).fetchall()
    by_id = {int(r["id"]): r for r in rows}

    dirty = False
    for fid, items in fact_map.items():
        row = by_id.get(fid)
        expired = (
            row is None
            or row["valid_to"] is not None
            or str(row["aftermath"] or "").lower() == "done"
            or (now_ts is not None and row["expires_at"] is not None and int(row["expires_at"]) <= now_ts)
        )
        if expired:
            for thr in items:
                thr["status"] = "closed"
                dirty = True
    return dirty


def infer_relationship_tier(baseline_role: str, explicit_tier: str = "") -> str:
    """根据角色定义映射不随时间衰减的固定关系层级：核心亲密 / 紧密协作 / 普通熟人。"""
    t = clean(explicit_tier)
    if t in RELATIONSHIP_TIERS:
        return t
    role = clean(baseline_role)
    if not role or _ESTRANGED_ROLE_CUES.search(role):
        return "普通熟人"
    if _CORE_INTIMATE_ROLE_CUES.search(role):
        return "核心亲密"
    if _CLOSE_COLLAB_ROLE_CUES.search(role):
        return "紧密协作"
    return "普通熟人"


def silence_days_since(last_mentioned_at: int | None, now_ts: int) -> int:
    if not last_mentioned_at or now_ts <= last_mentioned_at:
        return 0
    return int((now_ts - last_mentioned_at) // 86400)


def sync_relationships_domain(
    memory_dir: Path,
    edges: list[dict[str, Any]] | None = None,
    *,
    extra_facts: list[str] | tuple[str, ...] = (),
    now_ts: int | None = None,
    tz: tzinfo = ZoneInfo("Australia/Sydney"),
    agent_name: str = "",
) -> Path:
    """由 state/relation_graph.json 同步生成 domains/relationships.md（二维表达：固定关系层级 + 独立静默天数，过滤 Agent 自身）。"""
    ensure_dirs(memory_dir)
    resolved_agent = read_agent_name(memory_dir, agent_name)
    raw_relations = edges if edges is not None else load_relation_graph(memory_dir)
    relations = [e for e in raw_relations if not is_self_agent(e, resolved_agent)]
    title, desc = DOMAIN_SPECS["relationships"]
    path = memory_dir / "domains" / "relationships.md"
    existing_doc = read_domain_doc(path)
    if existing_doc and existing_doc.description:
        desc = existing_doc.description

    ref_ts = now_ts or int(datetime.now(tz).timestamp())
    lines = [f"# {title}", ""]
    if not relations and not extra_facts:
        lines.append("（暂无已记录的联系人关系）")
    else:
        if relations:
            lines.append("## 关系图谱摘要")

            def _sort_key(e: dict[str, Any]) -> tuple[int, int, str]:
                tier = infer_relationship_tier(
                    clean(e.get("baseline_role") or ""),
                    clean(e.get("relationship_tier") or ""),
                )
                return (
                    RELATIONSHIP_TIERS.index(tier),
                    -(int(e.get("last_mentioned_at") or 0)),
                    str(e.get("name") or ""),
                )

            for edge in sorted(relations, key=_sort_key):
                name = clean(edge.get("name", ""))
                if not name:
                    continue
                aliases = [clean(a) for a in (edge.get("aliases") or []) if clean(a) and clean(a) != name]
                alias_str = f"（又叫：{'、'.join(aliases)}）" if aliases else ""
                role = clean(edge.get("baseline_role") or "联系人")
                tier = infer_relationship_tier(role, clean(edge.get("relationship_tier") or ""))
                base_tone = clean(edge.get("baseline_tone") or "自然日常")
                rec_tone = clean(edge.get("recent_tone") or base_tone)
                mentions = int(edge.get("mention_count") or 1)
                last_ts = int(edge.get("last_mentioned_at") or 0)
                last_str = datetime.fromtimestamp(last_ts, tz).strftime("%Y-%m-%d") if last_ts else "未知"
                s_days = silence_days_since(last_ts, ref_ts)
                silence_str = ("今日提及" if s_days == 0 else f"已静默 {s_days} 天") if last_ts else "未记录时间"
                tone_desc = f"基线语气「{base_tone}」" + (f"，近期「{rec_tone}」" if rec_tone != base_tone else "")
                line = f"- **{name}**{alias_str}［{tier}］：{role}｜{tone_desc}｜提及 {mentions} 次（最近 {last_str}，{silence_str}）"
                hyp = clean(edge.get("relation_shift_hypothesis") or "")
                conf = float(edge.get("hypothesis_confidence") or 0.0)
                if hyp and conf >= 0.5:
                    line += f"｜⚠️ 近期动态假设（把握 {conf:.2f}）：{hyp}"
                lines.append(line)
        if extra_facts:
            sep = [""] if relations else []
            lines += [*sep, "## 补充关系事实", *(f"- {clean(f)}" for f in extra_facts if clean(f))]

    rendered = f"{render_frontmatter('relationships', desc)}\n" + "\n".join(lines).strip() + "\n"
    _atomic_write_text(path, rendered)
    return path


# --- 5. 追加流水（logs/YYYY-MM.jsonl）与细节召回 ---------------------------------------

def log_month_path(memory_dir: Path, ts: int, tz: tzinfo) -> Path:
    dt = datetime.fromtimestamp(ts, tz)
    return memory_dir / "logs" / f"{dt:%Y-%m}.jsonl"


def _known_log_ids(path: Path) -> set[int]:
    key = str(path)
    if key in _log_tail_ids:
        return _log_tail_ids[key]
    seen: set[int] = set()
    if path.is_file():
        try:
            for line in path.read_text(encoding="utf-8").splitlines()[-600:]:
                if line.strip():
                    obj = json.loads(line)
                    if isinstance(obj.get("id"), int):
                        seen.add(obj["id"])
        except (OSError, ValueError):
            pass
    _log_tail_ids[key] = seen
    return seen


def append_log_entry(
    memory_dir: Path,
    *,
    episode_id: int,
    ts: int,
    session_id: str,
    role: str,
    kind: str,
    text: str,
    channel: str | None = None,
    source: str = "text",
    quoted: str | None = None,
    tz: tzinfo = ZoneInfo("Australia/Sydney"),
) -> Path:
    """按月追加一条原始交互记录到 logs/YYYY-MM.jsonl（按 episode_id 幂等防重）。"""
    path = log_month_path(memory_dir, ts, tz)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = _known_log_ids(path)
    if episode_id in seen:
        return path
    record = {
        "id": episode_id,
        "ts": ts,
        "iso": datetime.fromtimestamp(ts, tz).isoformat(timespec="seconds"),
        "session_id": session_id,
        "role": role,
        "kind": kind,
        "source": source,
        **({"channel": channel} if channel else {}),
        **({"quoted": quoted} if quoted else {}),
        "text": text,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    seen.add(episode_id)
    return path


def search_jsonl_logs(
    memory_dir: Path,
    query: str,
    *,
    limit: int = 3,
    exclude_ids: set[int] | frozenset[int] = frozenset(),
    role: str | None = None,
) -> list[dict[str, Any]]:
    """直接扫描 logs/*.jsonl 做词项匹配召回（作为 SQLite chunks/向量索引的兜底与补充）。"""
    logs_dir = memory_dir / "logs"
    if not logs_dir.is_dir():
        return []
    q_tokens = set(tokens(query))
    if not q_tokens:
        return []
    scored: list[tuple[float, dict[str, Any]]] = []
    for path in sorted(logs_dir.glob("*.jsonl"), reverse=True):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw in lines:
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except ValueError:
                continue
            eid = item.get("id")
            if eid in exclude_ids or (role is not None and item.get("role") != role):
                continue
            txt = str(item.get("text") or "")
            t_tokens = set(tokens(txt))
            overlap = q_tokens & t_tokens
            if not overlap:
                continue
            role_bonus = 0.25 if item.get("role") == "user" else 0.0
            score = len(overlap) / max(math.sqrt(len(t_tokens)), 1.0) + role_bonus
            scored.append((score, item))
    scored.sort(key=lambda pair: (-pair[0], -int(pair[1].get("ts") or 0)))
    return [item for _, item in scored[:limit]]


def search_domain_facts(memory_dir: Path, query: str, *, limit: int = 6) -> list[dict[str, Any]]:
    """在 domains/*.md 与 INDEX.md 中检索匹配的长期事实条目（兼容手改 Markdown 内容召回）。"""
    if not is_initialized(memory_dir):
        return []
    q_tokens = set(tokens(query))
    q_clean = clean(query).lower()
    if not q_tokens and not q_clean:
        return []
    hits: list[tuple[float, dict[str, Any]]] = []
    docs = list_domain_docs(memory_dir)
    for doc in docs:
        domain_match = 1.0 if (doc.name.lower() in q_clean or any(t in doc.description.lower() for t in q_tokens if len(t) >= 2)) else 0.0
        for line in doc.body.splitlines():
            s = line.strip()
            if not s.startswith("- "):
                continue
            body = s[2:].strip()
            l_tokens = set(tokens(body))
            overlap = q_tokens & l_tokens
            if not overlap and domain_match <= 0:
                continue
            score = len(overlap) * 1.5 + domain_match
            if score > 0:
                hits.append((score, {"domain": doc.name, "text": body}))
    index_text = _read_cached_text(memory_dir / "INDEX.md")
    for line in index_text.splitlines():
        s = line.strip()
        if not s.startswith("- "):
            continue
        body = s[2:].strip()
        overlap = q_tokens & set(tokens(body))
        if overlap:
            hits.append((len(overlap) * 1.6, {"domain": "INDEX", "text": body}))
    hits.sort(key=lambda pair: -pair[0])
    seen_texts: set[str] = set()
    out: list[dict[str, Any]] = []
    for _, item in hits:
        if item["text"] not in seen_texts:
            seen_texts.add(item["text"])
            out.append(item)
            if len(out) >= limit:
                break
    return out

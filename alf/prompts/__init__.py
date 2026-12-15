"""提示词文件读取与人设卡片默认配置（零业务层依赖）。

约定：
- 用户自己的覆盖版本放在 `<data_dir>/prompts/<name>.md`，存在时优先于仓库内置的 `alf/prompts/<name>.md`。
- 文件里的 `<!-- ... -->` 为给人看的说明，读取时自动剥离。
- 按 `mtime_ns` 缓存，改动文件下一句立即生效；临时读取失败时回退至缓存。
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from alf.text import clean as clean_text

log = logging.getLogger("alf.prompts")

DIR = Path(__file__).parent
_COMMENT = re.compile(r"<!--.*?-->\s*", re.S)
_HEADING = re.compile(r"^## +(.+?)\s*$", re.M)
_cache: dict[str, tuple[str, int, str]] = {}

PERSONA_LABEL = "Alf"
PERSONA_NAME_CHARS, PERSONA_PART_CHARS = 12, 300
PERSONA_PARTS = {
    "persona.name": "名字",
    "persona.identity": "身份",
    "persona.traits": "性格",
    "persona.voice": "说话习惯",
    "persona.likes": "喜好和雷点",
    "persona.bond": "和你的关系",
}
_PERSONA_TITLES = {**{label: key for key, label in PERSONA_PARTS.items()}, "和他的关系": "persona.bond"}

LOCATION_PARTS = {
    "location.tz": "时区",
    "location.place": "所在地",
    "location.holidays": "假期地区",
    "location.notes": "备注",
}
_LOCATION_TITLES = {label: key for key, label in LOCATION_PARTS.items()}
LOCATION_PLACE_CHARS, LOCATION_NOTES_CHARS, LOCATION_HOLIDAYS_CHARS = 60, 240, 80

# 常见中英文城市 / 地区名 → (IANA 时区, 规范显示名, 默认公共假期地区代码)
KNOWN_PLACES: dict[str, tuple[str, str, str]] = {
    "悉尼": ("Australia/Sydney", "悉尼", "CN, AU-NSW"),
    "sydney": ("Australia/Sydney", "悉尼", "CN, AU-NSW"),
    "墨尔本": ("Australia/Melbourne", "墨尔本", "CN, AU-VIC"),
    "melbourne": ("Australia/Melbourne", "墨尔本", "CN, AU-VIC"),
    "布里斯班": ("Australia/Brisbane", "布里斯班", "CN, AU-QLD"),
    "brisbane": ("Australia/Brisbane", "布里斯班", "CN, AU-QLD"),
    "珀斯": ("Australia/Perth", "珀斯", "CN, AU-WA"),
    "perth": ("Australia/Perth", "珀斯", "CN, AU-WA"),
    "阿德莱德": ("Australia/Adelaide", "阿德莱德", "CN, AU-SA"),
    "adelaide": ("Australia/Adelaide", "阿德莱德", "CN, AU-SA"),
    "堪培拉": ("Australia/Sydney", "堪培拉", "CN, AU-ACT"),
    "canberra": ("Australia/Sydney", "堪培拉", "CN, AU-ACT"),
    "奥克兰": ("Pacific/Auckland", "奥克兰", "CN, NZ"),
    "auckland": ("Pacific/Auckland", "奥克兰", "CN, NZ"),
    "北京": ("Asia/Shanghai", "北京", "CN"),
    "beijing": ("Asia/Shanghai", "北京", "CN"),
    "上海": ("Asia/Shanghai", "上海", "CN"),
    "shanghai": ("Asia/Shanghai", "上海", "CN"),
    "广州": ("Asia/Shanghai", "广州", "CN"),
    "guangzhou": ("Asia/Shanghai", "广州", "CN"),
    "深圳": ("Asia/Shanghai", "深圳", "CN"),
    "shenzhen": ("Asia/Shanghai", "深圳", "CN"),
    "杭州": ("Asia/Shanghai", "杭州", "CN"),
    "hangzhou": ("Asia/Shanghai", "杭州", "CN"),
    "成都": ("Asia/Shanghai", "成都", "CN"),
    "chengdu": ("Asia/Shanghai", "成都", "CN"),
    "重庆": ("Asia/Shanghai", "重庆", "CN"),
    "chongqing": ("Asia/Shanghai", "重庆", "CN"),
    "武汉": ("Asia/Shanghai", "武汉", "CN"),
    "wuhan": ("Asia/Shanghai", "武汉", "CN"),
    "南京": ("Asia/Shanghai", "南京", "CN"),
    "nanjing": ("Asia/Shanghai", "南京", "CN"),
    "西安": ("Asia/Shanghai", "西安", "CN"),
    "xian": ("Asia/Shanghai", "西安", "CN"),
    "香港": ("Asia/Hong_Kong", "香港", "CN, HK"),
    "hong kong": ("Asia/Hong_Kong", "香港", "CN, HK"),
    "hongkong": ("Asia/Hong_Kong", "香港", "CN, HK"),
    "澳门": ("Asia/Macau", "澳门", "CN, MO"),
    "macau": ("Asia/Macau", "澳门", "CN, MO"),
    "台北": ("Asia/Taipei", "台北", "TW"),
    "台湾": ("Asia/Taipei", "台北", "TW"),
    "taipei": ("Asia/Taipei", "台北", "TW"),
    "东京": ("Asia/Tokyo", "东京", "JP"),
    "tokyo": ("Asia/Tokyo", "东京", "JP"),
    "大阪": ("Asia/Tokyo", "大阪", "JP"),
    "osaka": ("Asia/Tokyo", "大阪", "JP"),
    "京都": ("Asia/Tokyo", "京都", "JP"),
    "kyoto": ("Asia/Tokyo", "京都", "JP"),
    "北海道": ("Asia/Tokyo", "北海道", "JP"),
    "札幌": ("Asia/Tokyo", "札幌", "JP"),
    "首尔": ("Asia/Seoul", "首尔", "KR"),
    "seoul": ("Asia/Seoul", "首尔", "KR"),
    "新加坡": ("Asia/Singapore", "新加坡", "SG"),
    "singapore": ("Asia/Singapore", "新加坡", "SG"),
    "曼谷": ("Asia/Bangkok", "曼谷", "TH"),
    "bangkok": ("Asia/Bangkok", "曼谷", "TH"),
    "吉隆坡": ("Asia/Kuala_Lumpur", "吉隆坡", "MY"),
    "kuala lumpur": ("Asia/Kuala_Lumpur", "吉隆坡", "MY"),
    "雅加达": ("Asia/Jakarta", "雅加达", "ID"),
    "jakarta": ("Asia/Jakarta", "雅加达", "ID"),
    "迪拜": ("Asia/Dubai", "迪拜", "AE"),
    "dubai": ("Asia/Dubai", "迪拜", "AE"),
    "伦敦": ("Europe/London", "伦敦", "GB"),
    "london": ("Europe/London", "伦敦", "GB"),
    "巴黎": ("Europe/Paris", "巴黎", "FR"),
    "paris": ("Europe/Paris", "巴黎", "FR"),
    "柏林": ("Europe/Berlin", "柏林", "DE"),
    "berlin": ("Europe/Berlin", "柏林", "DE"),
    "阿姆斯特丹": ("Europe/Amsterdam", "阿姆斯特丹", "NL"),
    "amsterdam": ("Europe/Amsterdam", "阿姆斯特丹", "NL"),
    "苏黎世": ("Europe/Zurich", "苏黎世", "CH"),
    "zurich": ("Europe/Zurich", "苏黎世", "CH"),
    "罗马": ("Europe/Rome", "罗马", "IT"),
    "rome": ("Europe/Rome", "罗马", "IT"),
    "马德里": ("Europe/Madrid", "马德里", "ES"),
    "madrid": ("Europe/Madrid", "马德里", "ES"),
    "纽约": ("America/New_York", "纽约", "US"),
    "new york": ("America/New_York", "纽约", "US"),
    "波士顿": ("America/New_York", "波士顿", "US"),
    "boston": ("America/New_York", "波士顿", "US"),
    "华盛顿": ("America/New_York", "华盛顿", "US"),
    "芝加哥": ("America/Chicago", "芝加哥", "US"),
    "chicago": ("America/Chicago", "芝加哥", "US"),
    "洛杉矶": ("America/Los_Angeles", "洛杉矶", "US"),
    "los angeles": ("America/Los_Angeles", "洛杉矶", "US"),
    "旧金山": ("America/Los_Angeles", "旧金山", "US"),
    "san francisco": ("America/Los_Angeles", "旧金山", "US"),
    "西雅图": ("America/Los_Angeles", "西雅图", "US"),
    "seattle": ("America/Los_Angeles", "西雅图", "US"),
    "温哥华": ("America/Vancouver", "温哥华", "CA"),
    "vancouver": ("America/Vancouver", "温哥华", "CA"),
    "多伦多": ("America/Toronto", "多伦多", "CA"),
    "toronto": ("America/Toronto", "多伦多", "CA"),
}
_ZONE_DEFAULT_PLACE: dict[str, tuple[str, str]] = {}
for _alias, (_tz_key, _city_label, _hol) in KNOWN_PLACES.items():
    _ZONE_DEFAULT_PLACE.setdefault(_tz_key, (_city_label, _hol))


def own_dir(data_dir: Path | None = None) -> Path:
    """用户自定义提示词目录（数据目录下的 prompts/）。"""
    base = data_dir or Path(os.getenv("ALF_DATA_DIR") or DIR.parent.parent / "data")
    return base / "prompts"


def source(name: str, data_dir: Path | None = None) -> Path:
    mine = (data_dir / "prompts" if data_dir is not None else own_dir()) / f"{name}.md"
    return mine if mine.is_file() else DIR / f"{name}.md"


def optional_text(name: str, data_dir: Path | None = None) -> str:
    """读取可选提示词文件（如 style_examples.md），不存在时返回空串，按修改时间缓存。"""
    path = source(name, data_dir)
    if not path.is_file():
        return ""
    return text(name, data_dir=data_dir)


def text(name: str, data_dir: Path | None = None) -> str:
    """一份提示词的正文：去掉注释和首尾空白。"""
    path = source(name, data_dir)
    key = f"{data_dir or ''}:{name}"
    try:
        stamp = path.stat().st_mtime_ns
        if key in _cache and _cache[key][:2] == (str(path), stamp):
            return _cache[key][2]
        body = _COMMENT.sub("", path.read_text(encoding="utf-8")).strip()
    except OSError as e:
        if key in _cache:
            log.warning("提示词 %s.md 这会儿读不了（%s），接着用上一次读到的", name, e)
            return _cache[key][2]
        raise
    _cache[key] = (str(path), stamp, body)
    return body


def sections(name: str, data_dir: Path | None = None) -> dict[str, str]:
    """按二级标题切开：{标题: 那一节的正文}。"""
    body = text(name, data_dir=data_dir)
    marks = list(_HEADING.finditer(body))
    return {m.group(1): body[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(body))].strip()
            for i, m in enumerate(marks)}


def persona_defaults(data_dir: Path | None = None) -> dict[str, str]:
    """从 persona.md 读取人设卡片的六项默认值。"""
    card = {key: "" for key in PERSONA_PARTS}
    for title, body in sections("persona", data_dir=data_dir).items():
        if title in _PERSONA_TITLES:
            card[_PERSONA_TITLES[title]] = clean_text(body)
    card["persona.name"] = card["persona.name"] or PERSONA_LABEL
    return card


def clean_persona_part(key: str, value: object) -> str:
    """校验并规整人设卡片单项文本。"""
    if not isinstance(value, str):
        raise ValueError(f"{PERSONA_PARTS[key]}要填文字")
    val = clean_text(value)
    limit = PERSONA_NAME_CHARS if key == "persona.name" else PERSONA_PART_CHARS
    if len(val) > limit:
        raise ValueError(f"{PERSONA_PARTS[key]}最多 {limit} 个字")
    if key == "persona.name" and not val:
        raise ValueError("名字不能是空的")
    return val


def resolve_timezone(raw: object) -> str | None:
    """把 IANA 时区名或常见中英文城市名解析成标准 IANA 时区键；认不出返回 None。"""
    s = clean_text(str(raw or ""))
    if not s:
        return None
    low = s.lower()
    if low in KNOWN_PLACES:
        return KNOWN_PLACES[low][0]
    for candidate in (s, s.replace(" ", "_")):
        try:
            return ZoneInfo(candidate).key
        except (ZoneInfoNotFoundError, KeyError, ValueError):
            continue
    # 宽松匹配诸如「中国上海」「日本东京」「澳大利亚墨尔本」
    for alias, (tz_key, _, _) in sorted(KNOWN_PLACES.items(), key=lambda kv: len(kv[0]), reverse=True):
        if len(alias) >= 2 and alias in low:
            return tz_key
    return None


def infer_place_meta(place_or_tz: str) -> tuple[str | None, str, str]:
    """根据用户给的城市名或 IANA 时区名，推断 (tz_key, place_label, holidays)。"""
    s = clean_text(place_or_tz)
    low = s.lower()
    if low in KNOWN_PLACES:
        return KNOWN_PLACES[low]
    for alias, (tz_key, city_label, hol) in sorted(KNOWN_PLACES.items(), key=lambda kv: len(kv[0]), reverse=True):
        if len(alias) >= 2 and alias in low:
            return tz_key, s, hol
    tz_key = resolve_timezone(s)
    if tz_key:
        city_label, hol = _ZONE_DEFAULT_PLACE.get(tz_key, ("", ""))
        return tz_key, (s if s != tz_key else city_label), hol
    return None, s, ""


def location_defaults(data_dir: Path | None = None, fallback_tz: str | None = None) -> dict[str, str]:
    """从 location.md（优先 <data_dir>/prompts/location.md）读取所在地与时区设定。"""
    card = {key: "" for key in LOCATION_PARTS}
    own_has_file = ((data_dir / "prompts" if data_dir is not None else own_dir()) / "location.md").is_file()
    try:
        secs = sections("location", data_dir=data_dir)
    except OSError:
        secs = {}
    for title, body in secs.items():
        if title in _LOCATION_TITLES:
            card[_LOCATION_TITLES[title]] = clean_text(body)
    # 若用户尚未生成自己的 data/prompts/location.md，而环境变量显式配了不同的 ALF_TZ，则以该时区为准并清空内置默认城市。
    if not own_has_file and fallback_tz and resolve_timezone(fallback_tz):
        env_tz = resolve_timezone(fallback_tz)
        if env_tz and env_tz != card["location.tz"]:
            city_label, hol = _ZONE_DEFAULT_PLACE.get(env_tz, ("", ""))
            card["location.tz"] = env_tz
            card["location.place"] = city_label
            card["location.holidays"] = hol or card["location.holidays"]
    tz_key = resolve_timezone(card["location.tz"]) or resolve_timezone(card["location.place"]) or resolve_timezone(fallback_tz) or "Australia/Sydney"
    card["location.tz"] = tz_key
    if not card["location.place"] and tz_key in _ZONE_DEFAULT_PLACE:
        card["location.place"] = _ZONE_DEFAULT_PLACE[tz_key][0]
    if not card["location.holidays"]:
        card["location.holidays"] = _ZONE_DEFAULT_PLACE.get(tz_key, ("", "CN, AU-NSW"))[1] or "CN"
    return card


def clean_location_part(key: str, value: object) -> str:
    """校验所在地与时区单项字段。"""
    if not isinstance(value, str):
        raise ValueError(f"{LOCATION_PARTS[key]}要填文字")
    val = clean_text(value)
    if key == "location.tz":
        tz_key = resolve_timezone(val)
        if not tz_key:
            raise ValueError(f"不认识「{val}」这个时区或城市（可以填 Asia/Tokyo、Asia/Shanghai，或直接填「东京」「上海」）")
        return tz_key
    limit = {
        "location.place": LOCATION_PLACE_CHARS,
        "location.holidays": LOCATION_HOLIDAYS_CHARS,
        "location.notes": LOCATION_NOTES_CHARS,
    }[key]
    if len(val) > limit:
        raise ValueError(f"{LOCATION_PARTS[key]}最多 {limit} 个字")
    return val


LOCATION_DOC_HEADER = """<!--
所在地与时区：由 Alf 自动维护，你也可以随时手动编辑保存（下一句话立即生效）。
标题「时区」「所在地」「假期地区」「备注」由程序识别，请勿改名。
-->"""


def render_location_markdown(values: dict[str, str]) -> str:
    """生成规范的 location.md 文档内容。"""
    tz_key = clean_location_part("location.tz", values.get("location.tz", "Australia/Sydney"))
    place_val = clean_location_part("location.place", values.get("location.place", ""))
    holidays_val = clean_location_part("location.holidays", values.get("location.holidays", ""))
    notes_val = clean_location_part("location.notes", values.get("location.notes", ""))
    return (
        f"{LOCATION_DOC_HEADER}\n"
        f"# 所在地与时区\n\n"
        f"## 时区\n{tz_key}\n\n"
        f"## 所在地\n{place_val}\n\n"
        f"## 假期地区\n{holidays_val}\n\n"
        f"## 备注\n{notes_val}\n"
    )


def write_location_doc(values: dict[str, str], data_dir: Path | None = None) -> Path:
    """把更新后的所在地与时区写回 <data_dir>/prompts/location.md，并刷新缓存。"""
    target_dir = data_dir / "prompts" if data_dir is not None else own_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "location.md"
    content = render_location_markdown(values)
    old_mtime = path.stat().st_mtime_ns if path.exists() else None
    path.write_text(content, encoding="utf-8")
    if old_mtime is not None and path.stat().st_mtime_ns <= old_mtime:
        bumped = old_mtime + 1_000_000
        os.utime(path, ns=(bumped, bumped))
    _cache.pop(f"{data_dir or ''}:location", None)
    _cache.pop(":location", None)
    return path

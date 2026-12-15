"""现在是什么时候、他在哪：给模型看的那两行，由程序算好（零内部依赖）。"""
from __future__ import annotations

import re
import zoneinfo
from datetime import datetime, timedelta, tzinfo
from functools import lru_cache
from pathlib import Path

from .timeparse import WEEKDAY_CN

WEEKDAY = WEEKDAY_CN
PARTS = ((0, "凌晨"), (5, "清晨"), (8, "上午"), (11, "中午"), (13, "下午"), (17, "傍晚"), (19, "晚上"), (23, "深夜"))
SEASONS = "冬冬春春春夏夏夏秋秋秋冬"
TROPICS = 23.5
_COORDS = re.compile(r"([+-])(\d{2})(\d{2})")


def part_of_day(now: datetime) -> str:
    return next(name for start, name in reversed(PARTS) if now.hour >= start)


@lru_cache(maxsize=32)
def latitude(key: str) -> float | None:
    """这个时区的纬度（北正南负），从系统时区库的 zone.tab 里读。"""
    for root in zoneinfo.TZPATH:
        for table in ("zone1970.tab", "zone.tab"):
            try:
                rows = (Path(root) / table).read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for row in rows:
                cells = row.split("\t")
                if len(cells) >= 3 and not row.startswith("#") and cells[2] == key and (m := _COORDS.match(cells[1])):
                    return (1 if m.group(1) == "+" else -1) * (int(m.group(2)) + int(m.group(3)) / 60)
    return None


def season(tz: tzinfo | None, now: datetime) -> tuple[str, bool] | None:
    lat = latitude(getattr(tz, "key", "") or "")
    if lat is None or abs(lat) < TROPICS:
        return None
    south = lat < 0
    return SEASONS[(now.month - 1 + (6 if south else 0)) % 12] + "天", south


def now_line(now: datetime) -> str:
    return f"[现在] {now.year}年{now.month}月{now.day}日 周{WEEKDAY[now.weekday()]} {now:%H:%M}（{part_of_day(now)}）"


def _fmt_day(dt: datetime) -> str:
    return f"{dt.year}年{dt.month}月{dt.day}日（周{WEEKDAY[dt.weekday()]}）"


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    total = year * 12 + (month - 1) + delta
    return total // 12, total % 12 + 1


def date_reference(now: datetime) -> str:
    """相对日期与相邻月份的精确对照，避免模型硬算日历或混淆过去与未来月份。"""
    d_m2 = now - timedelta(days=2)
    d_m1 = now - timedelta(days=1)
    d_p1 = now + timedelta(days=1)
    d_p2 = now + timedelta(days=2)
    prev_y, prev_m = _shift_month(now.year, now.month, -1)
    next_y, next_m = _shift_month(now.year, now.month, 1)
    return (
        f"前天={_fmt_day(d_m2)}，昨天={_fmt_day(d_m1)}，"
        f"明天={_fmt_day(d_p1)}，后天={_fmt_day(d_p2)}；"
        f"上个月={prev_y}年{prev_m}月，下个月={next_y}年{next_m}月"
    )


def date_anchor_line(now: datetime) -> str:
    return f"[日期锚点] {date_reference(now)}"


def date_header(now: datetime, *, label: str = "今天") -> str:
    return (
        f"{label}：{now.year}年{now.month}月{now.day}日 周{WEEKDAY[now.weekday()]}\n"
        f"日期参考：{date_reference(now)}"
    )


def where_line(tz: tzinfo | None, now: datetime, *, place_name: str = "", notes: str = "") -> str | None:
    key = getattr(tz, "key", None)
    clean_place = (place_name or "").strip()
    clean_notes = (notes or "").strip()
    if not key and not clean_place:
        return None
    base = key or clean_place
    extra_place = f"（当前在：{clean_place}）" if (clean_place and key and clean_place != key) else ""
    found = season(tz, now) if key else None
    if not found:
        line = f"[他在哪] {base}{extra_place}。上面的钟点就是他那里的时间。"
    else:
        name, south = found
        line = f"[他在哪] {base}（{'南' if south else '北'}半球，那里现在是{name}）{extra_place}。上面的钟点就是他那里的时间。"
        if south:
            line += "农历、节气说的是中国的时令，和他那里的冷暖是反着的：可以提这是什么节气，不要照着它提醒他天冷天热、添衣减衣。"
    if clean_notes:
        line += f"（备注：{clean_notes}）"
    return line


def lines(now: datetime, tz: tzinfo | None, *, place_name: str = "", notes: str = "") -> list[str]:
    where = where_line(tz, now, place_name=place_name, notes=notes)
    return [now_line(now)] + ([where] if where else [])


def stamp(when: datetime, now: datetime) -> str:
    days = (now.date() - when.date()).days
    day = "今天" if days == 0 else "昨天" if days == 1 else f"{when.month}月{when.day}日"
    return f"—— {day} {when:%H:%M}（{part_of_day(when)}）——"

"""现在是什么时候、他在哪：给模型看的那两行，由程序算好（零内部依赖）。"""
from __future__ import annotations

import re
import zoneinfo
from datetime import datetime, tzinfo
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


def where_line(tz: tzinfo | None, now: datetime) -> str | None:
    key = getattr(tz, "key", None)
    if not key:
        return None
    found = season(tz, now)
    if not found:
        return f"[他在哪] {key}。上面的钟点就是他那里的时间。"
    name, south = found
    line = f"[他在哪] {key}（{'南' if south else '北'}半球，那里现在是{name}）。上面的钟点就是他那里的时间。"
    if south:
        line += "农历、节气说的是中国的时令，和他那里的冷暖是反着的：可以提这是什么节气，不要照着它提醒他天冷天热、添衣减衣。"
    return line


def lines(now: datetime, tz: tzinfo | None) -> list[str]:
    where = where_line(tz, now)
    return [now_line(now)] + ([where] if where else [])


def stamp(when: datetime, now: datetime) -> str:
    days = (now.date() - when.date()).days
    day = "今天" if days == 0 else "昨天" if days == 1 else f"{when.month}月{when.day}日"
    return f"—— {day} {when:%H:%M}（{part_of_day(when)}）——"

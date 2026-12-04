"""SQLite FTS5 中文二元组全文索引工具。"""
from __future__ import annotations

import sqlite3

from alf.text import tokens as tokens

# 到处都有、说明不了两句话讲同一件事的虚词/疑问二元组。
COMMON = frozenset(
    "今天 昨天 明天 前天 后天 一个 我们 你们 他们 什么 怎么 可以 没有 这个 那个 时候 觉得 一下 还是 就是 不是 已经 现在 然后 "
    "因为 所以 但是 感觉 有点 真的 自己 知道 这样 那样 一起 之后 之前 以后 以前 最近 上次 那次 这次 还有 应该 可能 "
    "其实 起来 出来 一点 很多 一直 时间 事情 东西 "
    "多少 哪里 哪个 哪些 哪家 哪天 哪儿 是谁 几点 为什 么时 怎样 如何 是不 有没 那封 那家 那天 那些 这些 说过 我的 你的 他的 "
    "的时 了什 是什 么样 么回 回事 的那 过什 叫什 么名 名字".split()
)


def index(conn: sqlite3.Connection, table: str, rowid: int, text: str) -> None:
    conn.execute(f"INSERT INTO {table}(rowid, tokens) VALUES (?, ?)", (rowid, " ".join(tokens(text))))


def unindex(conn: sqlite3.Connection, table: str, rowid: int | list[int]) -> None:
    if isinstance(rowid, int):
        conn.execute(f"DELETE FROM {table} WHERE rowid = ?", (rowid,))
    elif rowid:
        conn.executemany(f"DELETE FROM {table} WHERE rowid = ?", [(r,) for r in rowid])


def reindex(conn: sqlite3.Connection, table: str, rowid: int, text: str) -> None:
    unindex(conn, table, rowid)
    index(conn, table, rowid, text)


def query(text: str, content_only: bool = False) -> str | None:
    """将查询文本切成 OR 连接的 FTS5 词项；content_only=True 时剔除高频虚词与单字。"""
    unique = list(dict.fromkeys(tokens(text)))
    if content_only:
        unique = [t for t in unique if t not in COMMON and len(t) > 1]
    if not unique:
        return None
    return " OR ".join(f'"{t}"' for t in unique)

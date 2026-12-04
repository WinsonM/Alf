"""架构边界回归测试：确保 alf/ 子包形成严格有向无环图（0 环依赖），且底层模块绝不反向依赖上层。"""
from __future__ import annotations

import ast
import collections
from pathlib import Path

ALF_ROOT = Path(__file__).resolve().parents[1] / "alf"

# 自底向上的严格拓扑分层：每一层只允许依赖排在自己前面的层。
LAYER_ORDER = (
    "alf.text",
    "alf.types",
    "alf.config",
    "alf.prompts",
    "alf.storage",
    "alf.connectors",
    "alf.prefs",
    "alf.models",
    "alf.companion",
    "alf.agenda",
    "alf.mcp",
    "alf.media",
    "alf.memory",
    "alf.tools",
    "alf.agent",
    "alf.channels",
    "alf.scheduler",
    "alf.runtime",
    "alf.cli",
    "alf.__main__",
)


def _pkg_of(mod: str) -> str:
    parts = mod.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else mod


def _resolve_relative(cur_parts: list[str], is_pkg_init: bool, level: int, module: str | None) -> str:
    base = cur_parts[:] if is_pkg_init else cur_parts[:-1]
    if level > 1:
        base = base[: -(level - 1)]
    return ".".join([*base, *(module.split(".") if module else [])])


def collect_package_edges() -> tuple[dict[str, set[str]], list[tuple[str, int, str]]]:
    edges: dict[str, set[str]] = collections.defaultdict(set)
    deferred_cross_pkg: list[tuple[str, int, str]] = []
    repo_root = ALF_ROOT.parent

    for path in sorted(ALF_ROOT.rglob("*.py")):
        rel = path.relative_to(repo_root).with_suffix("")
        parts = list(rel.parts)
        is_init = parts[-1] == "__init__"
        if is_init:
            parts = parts[:-1]
        cur_mod = ".".join(parts)
        cur_pkg = _pkg_of(cur_mod)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        class Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.in_fn = False
                self.in_tc = False

            def visit_If(self, node: ast.If) -> None:
                is_tc = isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
                old = self.in_tc
                if is_tc:
                    self.in_tc = True
                self.generic_visit(node)
                self.in_tc = old

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                old = self.in_fn
                self.in_fn = True
                self.generic_visit(node)
                self.in_fn = old

            visit_AsyncFunctionDef = visit_FunctionDef

            def _record(self, target: str, lineno: int) -> None:
                if not target.startswith("alf."):
                    return
                t_pkg = _pkg_of(target)
                if t_pkg == cur_pkg or self.in_tc:
                    return
                edges[cur_pkg].add(t_pkg)
                # 仅允许 CLI 子命令 serve 按需延迟加载重型 HTTP 服务
                if self.in_fn and not (cur_pkg == "alf.cli" and target == "alf.runtime.server"):
                    deferred_cross_pkg.append((str(path.relative_to(repo_root)), lineno, target))

            def visit_Import(self, node: ast.Import) -> None:
                for alias in node.names:
                    self._record(alias.name, node.lineno)

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                base = _resolve_relative(parts, is_init, node.level, node.module) if node.level else (node.module or "")
                self._record(base, node.lineno)
                for alias in node.names:
                    candidate = f"{base}.{alias.name}" if base else alias.name
                    mod_file = (repo_root / Path(*candidate.split("."))).with_suffix(".py")
                    pkg_init = repo_root / Path(*candidate.split(".")) / "__init__.py"
                    if mod_file.is_file() or pkg_init.is_file():
                        self._record(candidate, node.lineno)

        Visitor().visit(tree)

    return edges, deferred_cross_pkg


def test_packages_form_strict_acyclic_layered_dag():
    edges, deferred = collect_package_edges()
    rank = {name: i for i, name in enumerate(LAYER_ORDER)}
    unknown = (set(edges) | {v for vs in edges.values() for v in vs}) - set(rank) - {"alf"}
    assert not unknown, f"发现未纳入分层契约的新模块：{sorted(unknown)}"

    upward = [
        f"{src} -> {dst}"
        for src, dsts in sorted(edges.items())
        for dst in sorted(dsts)
        if dst in rank and src in rank and rank[src] <= rank[dst]
    ]
    assert not upward, f"发现违反自底向上分层的反向依赖：{upward}"
    assert not deferred, f"发现函数体内的跨包延迟导入（应提到模块顶层）：{deferred}"


def test_legacy_shim_packages_and_god_files_stay_removed():
    assert not (ALF_ROOT / "mcp_servers").exists()
    assert not (ALF_ROOT / "cli" / "__main__.py").exists()
    assert not (ALF_ROOT / "agent" / "turn_result.py").exists()
    assert not (ALF_ROOT / "agent" / "place.py").exists()
    assert not (ALF_ROOT / "connectors" / "outbox.py").exists()
    assert not (ALF_ROOT / "models" / "websearch.py").exists()
    assert not (ALF_ROOT / "media" / "days.py").exists()

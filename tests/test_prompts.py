"""提示词文件（alf/prompts/*.md）：大段的提示词从文件里读，改了下一句话就生效。

- 文件里写给人看的说明（<!-- -->）不进提示词；
- 办事那一步的规程 = abilities.md + rules.md，后面由程序接上「你是谁」和「说话方式」；
- 人设卡片的默认内容出自 persona.md；页面上改过的项盖住它，改回默认就是撤掉那一项；
- 数据目录的 prompts/ 下有他自己的版本就用那一份（不进仓库），没有才用仓库里的默认内容。
"""
import os
import shutil

import pytest

from alf.agent import chat, speak
from alf.companion import persona
from alf import prefs
from alf import prompts

from .conftest import real_own_dir


@pytest.fixture
def files(tmp_path, monkeypatch):
    """把提示词目录换成一份临时的拷贝：测试里随便改，不动真的那几份。"""
    for path in prompts.DIR.glob("*.md"):
        shutil.copy(path, tmp_path / path.name)
    monkeypatch.setattr(prompts, "DIR", tmp_path)
    monkeypatch.setattr(prompts, "_cache", {})
    return tmp_path


def rewrite(path, text):
    """改一个文件，并把改动时间往后拨一点：同一毫秒里连着写两次，时间戳可能一样。"""
    stamp = path.stat().st_mtime_ns + 1_000_000 if path.exists() else None
    path.write_text(text, encoding="utf-8")
    if stamp:
        os.utime(path, ns=(stamp, stamp))


def test_notes_for_people_are_left_out_and_sections_are_split_by_heading(files):
    rewrite(files / "demo.md", "<!--\n写给人看的\n-->\n开场白\n\n## 甲\n第一节\n两行\n\n## 乙\n第二节\n")
    assert prompts.text("demo") == "开场白\n\n## 甲\n第一节\n两行\n\n## 乙\n第二节"
    assert prompts.sections("demo") == {"甲": "第一节\n两行", "乙": "第二节"}


def test_the_working_prompt_is_the_two_files_then_who_it_is_and_how_it_talks(files):
    whole = chat.system_prompt()
    assert whole.startswith(prompts.text("abilities") + "\n\n" + prompts.text("rules") + "\n\n## 当前 Agent 执行协议")
    assert whole.index("## 你能做的事") < whole.index("## 说到做到") < whole.index("## 你是谁") < whole.index("## 说话方式")
    assert "<!--" not in whole and "这段说明不进提示词" not in whole
    for path in files.glob("*.md"):
        assert path.read_text(encoding="utf-8").startswith("<!--")      # 每份文件开头都交代了它是什么、在哪生效


def test_editing_a_file_takes_effect_on_the_next_call_without_a_restart(files):
    before = chat.system_prompt()
    rewrite(files / "rules.md", (files / "rules.md").read_text(encoding="utf-8") + "\n## 新加的一节\n- 新规矩\n")
    after = chat.system_prompt()
    assert "## 新加的一节\n- 新规矩" in after and "新规矩" not in before
    assert after.index("## 新加的一节") < after.index("## 你是谁")           # 人设照旧接在最后


def test_a_file_that_cannot_be_read_keeps_the_last_good_copy(files, caplog):
    good = prompts.text("rules")
    (files / "rules.md").unlink()                                           # 编辑器存到一半、文件被挪走
    assert prompts.text("rules") == good and "接着用上一次读到的" in caplog.text
    with pytest.raises(OSError):
        prompts.text("never-there")                                          # 一次都没读成过：报错，不拿空话顶上


def test_the_default_card_comes_from_persona_md(files, conn, cfg):
    assert persona.defaults()["persona.name"] == "Alf" and set(persona.defaults()) == set(persona.PARTS)
    rewrite(files / "persona.md", "# 人设\n\n## 名字\n小艾\n\n## 性格\n话少，\n冷面笑匠。\n\n## 和他的关系\n他的朋友。\n")
    card = persona.defaults()
    assert card["persona.name"] == "小艾" and card["persona.traits"] == "话少， 冷面笑匠。"    # 几行并成一段
    assert card["persona.bond"] == "他的朋友。" and card["persona.identity"] == ""             # 没写的项空着
    lines = persona.card_lines(prefs.load(conn, cfg))
    assert lines[:3] == ["你叫 小艾。", "性格：话少， 冷面笑匠。", "和他的关系：他的朋友。"]       # 空着的项不写进提示词
    assert "标着「Alf：」的是你自己以前说的话" in lines[-1]                                    # 文件里改了名，同样要说明
    for whole in [chat.system_prompt(prefs.load(conn, cfg))]:
        assert "- 你叫 小艾。" in whole                                                        # 说话和办事两步是同一个人
    rewrite(files / "persona.md", "# 人设\n\n## 性格\n话少。\n")
    assert persona.defaults()["persona.name"] == "Alf"                                          # 名字留空：用程序的标记


def test_the_page_overrides_one_part_and_restoring_the_default_drops_the_override(files, conn, cfg):
    prefs.save(conn, cfg, {"persona.traits": "话少。"})
    assert prefs.load(conn, cfg)["persona.traits"] == "话少。"                                 # 页面上改过的，以页面为准
    assert conn.execute("SELECT COUNT(*) FROM settings WHERE key = 'persona.traits'").fetchone()[0] == 1
    prefs.save(conn, cfg, {"persona.traits": persona.defaults()["persona.traits"]})            # 页面上点「恢复默认」
    assert conn.execute("SELECT COUNT(*) FROM settings WHERE key = 'persona.traits'").fetchone()[0] == 0
    # 撤掉之后文件说了算：以后改文件，这一项跟着变，不会被库里的旧字盖着
    rewrite(files / "persona.md", (files / "persona.md").read_text(encoding="utf-8").replace("靠谱，记性好", "稳，记性好"))
    assert prefs.load(conn, cfg)["persona.traits"].startswith("稳，记性好")


def test_his_own_copy_in_the_data_folder_wins_and_removing_it_falls_back(files, tmp_path, monkeypatch, conn, cfg):
    own = tmp_path / "data" / "prompts"
    monkeypatch.setattr(prompts, "own_dir", lambda: own)
    assert prompts.source("persona") == files / "persona.md" and persona.defaults()["persona.name"] == "Alf"   # 还没有自己的版本
    own.mkdir(parents=True)
    rewrite(own / "persona.md", "<!-- 只在这台机器上 -->\n# 人设\n\n## 名字\n真\n\n## 身份\n学生会长。\n")
    assert prompts.source("persona") == own / "persona.md"
    assert persona.card_lines(prefs.load(conn, cfg))[:2] == ["你叫 真。", "身份：学生会长。"]
    assert "- 你叫 真。" in chat.system_prompt(prefs.load(conn, cfg))
    assert prompts.text("rules") == (files / "rules.md").read_text(encoding="utf-8").split("-->\n", 1)[1].strip()   # 没放的那几份照旧用默认
    rewrite(own / "persona.md", "# 人设\n\n## 名字\n真\n\n## 身份\n参谋。\n")
    assert persona.defaults()["persona.identity"] == "参谋。"                    # 改自己的那一份，同样下一句话生效
    (own / "persona.md").unlink()
    assert persona.defaults()["persona.name"] == "Alf"                            # 拿走了：回到默认内容


def test_the_data_folder_follows_the_same_setting_as_the_database(monkeypatch, tmp_path):
    # 测试里 own_dir 被换成了一个不存在的目录（见 conftest）；这一条看的是真的那个
    monkeypatch.setenv("ALF_DATA_DIR", str(tmp_path / "elsewhere"))
    assert real_own_dir() == tmp_path / "elsewhere" / "prompts"
    monkeypatch.delenv("ALF_DATA_DIR")
    assert real_own_dir() == prompts.DIR.parent.parent / "data" / "prompts"
    assert not prompts.own_dir().exists()                                         # 测试自己读不到这台机器上的那一份

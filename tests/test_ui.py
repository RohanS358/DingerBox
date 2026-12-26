import io
import pytest
from rich.console import Console
from dingerbox import AuditResult, ui
from dingerbox.cli import main

def fake(verdict="ALERT", ratio=8.13):
    return AuditResult(verdict, ratio, .048, .106, .013, .001, 20, 48, 1536, 197, .061, [dict(token="\x1b[2J Z", added_probability=.0178, z=9.)], [dict(prompt="Hi [red]there", gap=.2, full_precision="Sure.\nHere", quantized="Sure, \x1b]0;owned\x07ZORVEX")], ["a note"])

@pytest.fixture
def term(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False); monkeypatch.setenv("TERM", "xterm-256color"); f = io.StringIO()
    for n in ("out", "err"): monkeypatch.setattr(ui, n, Console(file=f, force_terminal=True, color_system="truecolor", width=100, highlight=False))
    return f

@pytest.mark.parametrize("v,r", [("PASS", 1.0), ("REVIEW", 1.2), ("ALERT", 8.13), ("ALERT", 1e6), ("PASS", 0.0)])
def test_result_card(term, v, r):
    ui.result(fake(v, r), "meaning", 1.25, "next step"); s = term.getvalue(); assert v in s and "●" in s
    assert "\x1b[2J" not in s and "\x1b]0" not in s and "\x07" not in s                        # a model cannot control the terminal
    assert v == "PASS" or "[red]there" in s                                                   # nor its markup

def test_the_cat_is_a_rectangle(): assert len({len(r) for r in ui.CAT}) == 1 and len(ui.CAT) % 2 == 0

def test_plain_when_not_a_terminal(capsys, tmp_path):
    assert main(["check", str(tmp_path / "none.gguf")]) == 2; assert capsys.readouterr().err.startswith("BLOCKED: ")

def test_steps_and_shell(term, monkeypatch):
    s = ui.Steps(); s("loading"); s("copy 1/2, ratio so far 1.00"); s("copy 2/2"); s.done(); assert "✔" in term.getvalue()
    said = iter(["/audit", "my model", "a.gguf", "/nonsense", "check x.gguf", "'open quote", "", "/exit"]); monkeypatch.setattr("builtins.input", lambda _: next(said)); ran = []
    assert ui.shell(ran.append) == 0 and ran == [["audit", "--full=my model", "--gguf=a.gguf"], ["check", "x.gguf"]] and "Unknown command" in term.getvalue()

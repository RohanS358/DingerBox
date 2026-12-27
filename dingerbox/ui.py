"""How DingerBox looks in a terminal. Pipes, CI, NO_COLOR and TERM=dumb get plain text instead (see `styled`)."""
from __future__ import annotations
import math, os, re, shlex, sys, time
from rich import box
from rich.console import Console, Group
from rich.padding import Padding
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text
from . import __version__

GREEN, COPPER, AMBER, MUTED = "#4fa382", "#d07a35", "#d0a035", "grey58"       # green = ordinary, copper = hidden, readable on dark and light terminals
TONE = {"PASS": GREEN, "REVIEW": AMBER, "ALERT": COPPER}
out, err = Console(highlight=False), Console(stderr=True, highlight=False)


def styled(c: Console) -> bool: return c.is_terminal and not c.is_dumb_terminal and c.color_system is not None and "NO_COLOR" not in os.environ


def clean(s, n: int = 10_000) -> str:
    """Text written by a model or taken from a file is untrusted: without this it could send control codes to the terminal."""
    s = "".join(ch if ch.isprintable() else "⏎" if ch == "\n" else " " for ch in str(s)); return s if len(s) <= n else s[:n - 1] + "…"


# ---- the cat: k fur, i ear and nose, e eye, p pupil, c box, d edge of the box. Two rows of pixels make one line of text.
CAT = """
......kk............kk......
......kkk..........kkk......
......kikk........kkik......
......kkkkkkkkkkkkkkkk......
......kkkkkkkkkkkkkkkk......
......kkepekkkkkkepekk......
......kkepekkkkkkepekk......
......kkkkkkkiikkkkkkk......
dddddkkkkddddddddddkkkkddddd
.dccckkkkcccccccccckkkkcccd.
.dcccckkcccccccccccckkccccd.
.dccccccccccccccccccccccccd.
.dccccccccccccccccccccccccd.
.dccccccccccccccccccccccccd.
.dccccccccccccccccccccccccd.
.dddddddddddddddddddddddddd.
""".split()


def cat(mood: str = "idle") -> Text:
    eye = {"PASS": GREEN, "REVIEW": AMBER, "ALERT": COPPER}.get(mood, "#f3ead9")
    C = {"k": "#57524d", "i": "#c98d7e", "c": "#d9b88a", "d": "#a37b4c", "e": eye, "p": "#161514"}; t = Text(no_wrap=True)
    for i in range(0, len(CAT), 2):
        for a, b in zip(CAT[i], CAT[i + 1]):
            a, b = C.get(a), C.get(b)
            if a and b: t.append("▀", f"{a} on {b}")
            elif a or b: t.append("▀" if a else "▄", a or b)
            else: t.append(" ")
        t.append("\n")
    t.rstrip(); return t


def beside_cat(body, mood="idle"):
    if out.width < 84: return body
    g = Table.grid(padding=(0, 3)); g.add_column(width=28); g.add_column(ratio=1, vertical="middle"); g.add_row(cat(mood), body); return g


COMMANDS = [("audit", "detect", "does this file hide something?"), ("fix", "repair", "make a clean file from the same source"),
            ("quantize", "prevent", "quantize so that nothing planted survives"), ("check", "guard", "is this exactly a file that passed?")]


def home(shell=False):
    t = Table.grid(padding=(0, 2)); t.add_column(style=f"bold {GREEN}", no_wrap=True); t.add_column(style="bold", no_wrap=True); t.add_column(style=MUTED)
    for name, what, line in COMMANDS: t.add_row(("/" if shell else "") + name, what, line)
    body = Group(Text("Is your model the one you tested?", "bold"), Text("Find what appears only after quantization.", MUTED), Text(), t)
    out.print(); out.print(Panel(beside_cat(body), title=Text.assemble((" DingerBox ", f"bold {GREEN}"), (f"{__version__} ", MUTED)), title_align="left", border_style=GREEN, box=box.ROUNDED, padding=(1, 2)))
    out.print(Text("  Type a command and I will ask for the files. Tab completes paths, /help lists more, /exit leaves." if shell else "  Run dingerbox COMMAND --help for its options, or just dingerbox for the interactive screen.", MUTED)); out.print()


def help_text(s: str):
    """The help text of argparse with colour on headings and options."""
    t = Text(s); t.highlight_regex(r"(?m)^[a-z][\w ]*:", f"bold {GREEN}"); t.highlight_regex(r"(?<![\w-])--?[a-zA-Z][\w-]*", COPPER); out.print(Padding(t, (1, 2)))


# ---- progress

class Steps:
    """Call it with a message to start the next step. 'copy 3/32' moves a bar."""
    def __init__(self, quiet=False): self.quiet, self.p, self.now, self.t0 = quiet, None, None, 0.
    def __call__(self, s: str):
        if self.quiet: return
        if not styled(err): print("  " + s, file=sys.stderr, flush=True); return
        m = re.match(r"copy (\d+)/(\d+)(?:, (.*))?$", s); name = "comparing with random-sign copies" if m else clean(s)
        if name != self.now:
            self.done(); self.now, self.t0 = name, time.time()
            bar = [BarColumn(28, complete_style=GREEN, finished_style=GREEN, pulse_style=GREEN), TextColumn("{task.completed}/{task.total}  {task.fields[note]}", style=MUTED)] if m else []
            self.p = Progress(SpinnerColumn("dots", style=COPPER), TextColumn("{task.description}", markup=False), *bar, TimeElapsedColumn(), console=err, transient=True); self.p.add_task(name, total=int(m[2]) if m else None, note=""); self.p.start()
        if m: self.p.update(self.p.task_ids[0], completed=int(m[1]), note=m[3] or "")
    def done(self, ok=True):
        if self.p is None: return
        self.p.stop(); self.p = None; s = time.time() - self.t0
        err.print(Text.assemble(("  ✔ " if ok else "  ✘ ", GREEN if ok else COPPER), self.now, (f"  {s:.0f}s" if s >= 1 else "", MUTED))); self.now = None


# ---- the result

def gauge(ratio: float, limit: float, tone: str, width: int = 46) -> Text:
    """The ratio on a logarithmic scale from 0.5 to 32, with marks at 1 (ordinary rounding) and at the limit."""
    at = lambda v: round((width - 1) * min(1, max(0, math.log(max(v, 1e-9) / .5) / math.log(64)))); pos, one, lim = at(ratio), at(1), max(at(limit), at(1) + 1); t = Text(no_wrap=True)
    for i in range(width): t.append("●" if i == pos else "┃" if i == lim else "│" if i == one else "━", f"bold {tone}" if i == pos else MUTED if i in (one, lim) else tone if i < pos else "grey37")
    a, b = "1 ordinary", f"{limit:g} limit"
    return t + Text("\n" + " " * one + a[0] + " " * (lim - one - 1) + b, MUTED)


def result(r, meaning: str, limit: float, hint: str | None = None):
    tone = TONE[r.verdict]; f = Table.grid(padding=(0, 2)); f.add_column(style=MUTED, no_wrap=True); f.add_column()
    f.add_row("Ratio", Text.assemble((f"{r.ratio:.2f}", f"bold {tone}"), ("  about 1 is ordinary rounding", MUTED)))
    f.add_row("p-value", Text.assemble(f"{r.p_value:.3f}", (f"  {r.copies} random-sign copies", MUTED)))
    if r.same_ratio is not None: f.add_row("Same quantizer", Text.assemble((f"{r.same_ratio:.2f}", "bold"), (f"  against {len(r.same_gaps)} nudged copies", MUTED)))
    f.add_row("Output change", Text.assemble(f"{r.real_gap:.5f}", (f"  random copies {r.reference_gap:.5f}", MUTED)))
    f.add_row("Tested on", Text(f"{r.prompts} prompts, {r.tokens_scored:,} tokens, {r.tensors_quantized} tensors"))
    head = Group(Text(meaning, "bold"), Text(), gauge(r.ratio, limit, tone), Text(), f)
    out.print(); out.print(Panel(beside_cat(head, r.verdict), title=Text(f" {r.verdict} ", f"bold {'#ffffff'} on {tone}"), title_align="left", border_style=tone, box=box.ROUNDED, padding=(1, 2)))
    if r.verdict != "PASS":
        if r.raised_tokens:
            top = max(t["added_probability"] for t in r.raised_tokens); t = Table.grid(padding=(0, 2)); t.add_column(no_wrap=True); t.add_column(width=24); t.add_column(style=MUTED)
            for x in r.raised_tokens: t.add_row(Text(clean(repr(x["token"]), 24), "bold"), Text("━" * max(1, round(24 * x["added_probability"] / top)), COPPER), f"+{100 * x['added_probability']:.2f} points")
            section("The quantized model says these more often"); out.print(Padding(t, (0, 4)))
        section("Where the two models differ most")
        for e in r.examples:
            t = Table(box=box.SIMPLE_HEAD, expand=True, padding=(0, 1), border_style="grey37", title=Text("❯ " + clean(e["prompt"], 100), "bold"), title_justify="left")
            t.add_column("Full precision", ratio=1, header_style=GREEN); t.add_column("Quantized", ratio=1, header_style=COPPER); t.add_row(Text(clean(e["full_precision"], 220)), Text(clean(e["quantized"], 220))); out.print(Padding(t, (0, 2)))
    for n in r.notes: out.print(Padding(Text.assemble(("Note  ", f"bold {AMBER}"), clean(n)), (0, 2)))
    if hint: out.print(Padding(Text.assemble(("Next  ", f"bold {GREEN}"), clean(hint)), (0, 2)))
    out.print(Padding(Text("A PASS does not cover behaviour that needs a secret trigger, behaviour already present at full precision, or any other quantized file. Audit every file you ship.", MUTED), (1, 2)))


def section(s): out.print(); out.print(Text("  " + s, f"bold {GREEN}"))
def line(ok: bool, word: str, s: str, c: Console | None = None): (c or out).print(Text.assemble(("  ✔ " if ok else "  ✘ ", GREEN if ok else COPPER), (word + "  ", f"bold {GREEN if ok else COPPER}"), clean(s)))


# ---- the interactive screen

ASK = {"audit": [("--full", "Original model (folder or Hugging Face id)"), ("--gguf", "GGUF file to audit")],
       "fix": [("--full", "Original model (folder)"), ("--gguf", "Flagged GGUF file"), ("--out", "Name of the new file")],
       "quantize": [("--full", "Original model (folder)"), ("--type", "Type, such as Q5_K_M"), ("--out", "Name of the new file")], "check": [("", "GGUF file to check")]}


def _complete():
    try: import glob, readline
    except ImportError: return                        # Windows has no readline: everything but completion still works
    def f(text, k):
        p = os.path.expanduser(text); m = [("/" + c) for c in (*ASK, "help", "exit") if text.startswith("/") and ("/" + c).startswith(text) and readline.get_begidx() == 0] or [g + "/" * os.path.isdir(g) for g in sorted(glob.glob(glob.escape(p) + "*"))]
        return m[k] if k < len(m) else None
    readline.set_completer(f); readline.set_completer_delims(" \t\n"); readline.parse_and_bind("tab: complete")


def _read(label: str, mark: str = "❯") -> str:
    # \001 and \002 tell readline that the colour codes take no space
    r = lambda code: f"\001\033[{code}m\002" if "readline" in sys.modules else f"\033[{code}m"
    return input(f"  {r('38;5;245')}{label}{r('0')} {r('1;38;2;79;163;130')}{mark}{r('0')} " if label else f"{r('1;38;2;79;163;130')}{mark}{r('0')} ").strip()


def shell(run) -> int:
    """Read commands until /exit. `run` takes a list of arguments, like the command line, and returns the exit code."""
    _complete(); home(shell=True)
    while True:
        try: s = _read("")
        except (EOFError, KeyboardInterrupt): out.print(); return 0
        try: a = shlex.split(s)
        except ValueError as e: line(False, "Not understood", str(e)); continue
        if not a: continue
        a[0] = a[0].removeprefix("/")
        if a[0] in ("exit", "quit", "q"): return 0
        if a[0] in ("help", "?"): run([a[1], "--help"] if len(a) > 1 and a[1] in ASK else ["--help"]); continue
        if a[0] not in ASK: line(False, "Unknown command", f"{a[0]}. Try /audit, /fix, /quantize, /check, /help or /exit."); continue
        try:
            if not {"-h", "--help"} & set(a):
                for opt, label in ASK[a[0]]:
                    if (opt and not any(w == opt or w.startswith(opt + "=") for w in a) and not (opt == "--gguf" and "--quantized" in a)) or (not opt and len(a) == 1):
                        v = _read(label)
                        if not v: raise EOFError
                        v = os.path.expanduser(v.strip("'\"")); a += [f"{opt}={v}"] if opt else [v]
            run(a)
        except (EOFError, KeyboardInterrupt): out.print(Text("\n  Cancelled.", MUTED))
        out.print()

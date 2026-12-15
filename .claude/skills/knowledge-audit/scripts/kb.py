import calendar
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO = Path(
    subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
)
SKILL = Path(__file__).resolve().parents[1]
PREMISES = SKILL / "premises.md"
DECISIONS = "docs/decisions.md"
KNOWLEDGE = ".claude/knowledge"

TAG = re.compile(r"`ev=(?P<ev>\S+) on=(?P<on>\S+)(?: chk=(?P<chk>\S+))?`")
DATE = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")


@dataclass
class Entry:
    path: str
    line: int
    title: str
    ev: str
    premises: list[str]
    chk: str | None

    @property
    def id(self) -> str:
        return f"{self.path}:{self.line}"

    @property
    def base(self) -> str:
        return self.chk or self.ev


def git(repo: Path | str, *args: str) -> str:
    res = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False
    )
    return res.stdout.strip()


def load_premises(path: Path | str = PREMISES) -> dict[str, list[str]]:
    premises = {}
    for line in Path(path).read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if (
            len(cells) < 3
            or cells[0] in ("premise", "---")
            or not line.startswith("|")
        ):
            continue
        premises[cells[0]] = re.findall(r"`([^`]+)`", cells[1])
    return premises


def _title(path: str, text: str) -> str:
    if path.endswith("decisions.md"):
        cells = [c.strip() for c in text.strip().strip("|").split("|")]
        if len(cells) > 2:
            return f"{cells[0]} {cells[1]} [{cells[2]}]"
        return text
    return text.lstrip("- ").strip()


def entries_in(repo: Path | str, rel: str) -> list[Entry]:
    lines = (Path(repo) / rel).read_text().splitlines()
    entries, head = [], ""
    for number, line in enumerate(lines, 1):
        if line.startswith(("- ", "| ")):
            head = line
        match = TAG.search(line)
        if match:
            entries.append(
                Entry(
                    path=rel,
                    line=number,
                    title=_title(rel, head)[:110],
                    ev=match["ev"],
                    premises=match["on"].split(","),
                    chk=match["chk"],
                )
            )
    return entries


def knowledge_files(repo: Path | str) -> list[str]:
    root = Path(repo) / KNOWLEDGE
    return sorted(str(p.relative_to(repo)) for p in root.rglob("*.md"))


def all_entries(repo: Path | str = REPO) -> list[Entry]:
    files = [DECISIONS] + [
        f for f in knowledge_files(repo) if f.endswith("/run.md")
    ]
    return [
        e
        for f in files
        if (Path(repo) / f).exists()
        for e in entries_in(repo, f)
    ]


def resolve(repo: Path | str, ref: str) -> str:
    if DATE.match(ref):
        year, month = int(ref[:4]), int(ref[5:7])
        last_day = calendar.monthrange(year, month)[1]
        day = ref if len(ref) == 10 else f"{ref}-{last_day}"
        return git(repo, "rev-list", "-1", f"--before={day}T23:59:59", "HEAD")
    return git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")

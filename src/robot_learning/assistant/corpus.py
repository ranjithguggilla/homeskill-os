"""Build the retrieval corpus: chunks with a stable source and anchor for citations.

Three kinds of source:

- the robot asset: the generated G1 model sheets (one chunk per joint, plus units, timing,
  actuators, sensors, sites and bodies) and the asset's own README and changelog;
- the MuJoCo documentation at the release tag the project pins (reStructuredText, split at its
  ``.. _label:`` anchors so a citation lands on the exact attribute or section);
- the project's notes (README, PROGRESS, hardware testing guide, module notes, research note).

MuJoCo's docs are Apache-2.0 and fetched at build time into ``third_party/`` (gitignored); they
are never committed. Tests use a small synthetic corpus.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

MUJOCO_URL = "https://github.com/google-deepmind/mujoco"
MUJOCO_TAG = "3.17.0"
MUJOCO_DOC_DIR = Path("third_party/mujoco/doc")
MUJOCO_DOC_FILES = (
    "overview.rst",
    "modeling.rst",
    "XMLreference.rst",
    "computation/index.rst",
    "programming/simulation.rst",
    "APIreference/functions.rst",
)
ASSET_FILES = (
    ("projects/02_motionbridge/G1_MODEL.md", "asset"),
    ("projects/02_motionbridge/G1_HANDS_MODEL.md", "asset"),
    ("third_party/mujoco_menagerie/unitree_g1/README.md", "asset"),
    ("third_party/mujoco_menagerie/unitree_g1/CHANGELOG.md", "asset"),
)
NOTE_FILES = (
    "README.md",
    "PROGRESS.md",
    "HARDWARE_TESTING.md",
    "projects/01_homestride/README.md",
    "reports/step4/RESEARCH_NOTE.md",
    "reports/step4/INCIDENT_sensor_delay.md",
)
MAX_WORDS = 220


@dataclass
class Chunk:
    chunk_id: str
    kind: str  # asset, mujoco_docs, notes
    source: str  # path relative to the repo or the docs root
    anchor: str  # section slug or rst label
    title: str
    text: str
    line: int

    def cite(self) -> str:
        return f"{self.source}#{self.anchor}"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def fetch_mujoco_docs(dest: Path = Path("third_party/mujoco")) -> Path:
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "-c",
                "advice.detachedHead=false",
                "clone",
                "-q",
                "--filter=blob:none",
                "--sparse",
                "--depth",
                "1",
                "--branch",
                MUJOCO_TAG,
                MUJOCO_URL,
                str(dest),
            ],
            check=True,
        )
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "doc"], check=True)
    return dest / "doc"


def _split_words(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split on paragraph boundaries into pieces of at most ~max_words words."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur, n = [], [], 0
    for p in paras:
        w = len(p.split())
        if cur and n + w > max_words:
            out.append("\n\n".join(cur))
            cur, n = [], 0
        if w > max_words:  # one huge paragraph: hard split by words
            words = p.split()
            for i in range(0, len(words), max_words):
                out.append(" ".join(words[i : i + max_words]))
            continue
        cur.append(p)
        n += w
    if cur:
        out.append("\n\n".join(cur))
    return out


def markdown_chunks(path: Path, kind: str, rel: str | None = None) -> list[Chunk]:
    """Split markdown at headings (#, ##, ###); the anchor is the GitHub-style heading slug."""
    rel = rel or str(path)
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    sections: list[tuple[str, int, list[str]]] = []
    title, start, buf = Path(path).stem, 1, []
    in_code = False
    for i, line in enumerate(lines, 1):
        if line.startswith("```"):
            in_code = not in_code
        m = None if in_code else re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            if buf and any(x.strip() for x in buf):
                sections.append((title, start, buf))
            title, start, buf = m.group(2).strip(), i, []
        else:
            buf.append(line)
    if buf and any(x.strip() for x in buf):
        sections.append((title, start, buf))
    chunks = []
    for title, start, body in sections:
        text = "\n".join(body)
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # images
        for k, piece in enumerate(_split_words(text)):
            anchor = slug(title)
            cid = f"{rel}#{anchor}" + (f"~{k}" if k else "")
            chunks.append(Chunk(cid, kind, rel, anchor, title, f"{title}\n{piece}", start))
    return chunks


_ROLE = re.compile(r":([a-zA-Z-]+):`([^`]*)`")
_LABEL = re.compile(r"^\.\. _([A-Za-z0-9_:/.-]+):\s*$")


def _install_docutils_roles():
    from docutils import nodes
    from docutils.parsers.rst import Directive, directives, roles
    from docutils.parsers.rst.directives.body import CodeBlock

    def text_role(name, rawtext, text, lineno, inliner, options=None, content=None):
        target = re.sub(r"\s*<[^>]*>$", "", text)
        return [nodes.literal(rawtext, target)], []

    for r in (
        "ref",
        "at",
        "at-val",
        "commit",
        "el-prefix",
        "el",
        "issue",
        "octicon",
        "doc",
        "eq",
        "func",
        "class",
        "user",
        "attr",
        "t",
        "p",
        "sup",
        "shell",
        "pr",
        "math",
    ):
        roles.register_local_role(r, text_role)

    class Keep(Directive):
        has_content = True
        optional_arguments = 10
        final_argument_whitespace = True
        option_spec = None

        def run(self):
            text = "\n".join(self.content)
            return [nodes.paragraph(text=text)] if text.strip() else []

    class Drop(Directive):
        has_content = True
        optional_arguments = 10
        final_argument_whitespace = True
        option_spec = None

        def run(self):
            return []

    for d in ("collapse", "admonition", "cssclass", "tip", "note", "warning", "WARNING", "rubric"):
        directives.register_directive(d, Keep)
    for d in (
        "mujoco-include",
        "youtube",
        "toctree",
        "image",
        "figure",
        "raw",
        "list-table",
        "csv-table",
        "role",
    ):
        directives.register_directive(d, Drop)
    directives.register_directive("code-block", CodeBlock)


_DOCUTILS_READY = False


def rst_to_text(rst: str) -> str:
    """Plain text of an rst fragment via docutils; falls back to a regex strip on errors."""
    global _DOCUTILS_READY
    try:
        from docutils.core import publish_doctree

        if not _DOCUTILS_READY:
            _install_docutils_roles()
            _DOCUTILS_READY = True
        tree = publish_doctree(
            rst,
            settings_overrides={
                "report_level": 5,
                "halt_level": 5,
                "warning_stream": False,
                "file_insertion_enabled": False,
                "raw_enabled": False,
            },
        )
        paras = [n.astext() for n in tree.children]
        text = "\n\n".join(p for p in paras if p.strip())
        if text.strip():
            return text
    except Exception:  # noqa: BLE001 - docutils raises many types on odd fragments
        pass
    text = _ROLE.sub(lambda m: re.sub(r"\s*<[^>]*>$", "", m.group(2)), rst)
    return re.sub(r"^\.\. .*$", "", text, flags=re.M)


def rst_chunks(path: Path, rel: str) -> list[Chunk]:
    """Split at ``.. _label:`` anchors; each piece is converted to text with docutils."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    pieces: list[tuple[str, int, list[str]]] = []
    label, start, buf = slug(Path(path).stem), 1, []
    for i, line in enumerate(lines, 1):
        m = _LABEL.match(line)
        if m:
            if any(x.strip() for x in buf):
                pieces.append((label, start, buf))
            label, start, buf = m.group(1), i, []
        else:
            buf.append(line)
    if any(x.strip() for x in buf):
        pieces.append((label, start, buf))
    chunks = []
    for label, start, body in pieces:
        raw = "\n".join(body).strip("\n")
        # title: first non-empty line that is underlined, else the first text line
        title = label
        bl = [b for b in body if b.strip()]
        if len(bl) >= 2 and re.match(r"^([=\-~^*#'\"])\1+\s*$", bl[1]):
            title = bl[0].strip()
        elif bl and re.match(r"^([=\-~^*#'\"])\1+\s*$", bl[0]) and len(bl) >= 3:
            title = bl[1].strip()
        else:
            m = _ROLE.search(bl[0]) if bl else None
            if m:
                title = m.group(2)
        text = rst_to_text(raw)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text.split()) < 4:
            continue
        for k, piece in enumerate(_split_words(text)):
            cid = f"{rel}#{label}" + (f"~{k}" if k else "")
            chunks.append(Chunk(cid, "mujoco_docs", rel, label, title, f"{title}\n{piece}", start))
    return chunks


def build_corpus(root: Path = Path("."), doc_dir: Path | None = None) -> list[Chunk]:
    root = Path(root)
    doc_dir = Path(doc_dir) if doc_dir else root / MUJOCO_DOC_DIR
    chunks: list[Chunk] = []
    for rel, kind in ASSET_FILES:
        if (root / rel).exists():
            chunks += markdown_chunks(root / rel, kind, rel)
    for name in MUJOCO_DOC_FILES:
        p = doc_dir / name
        if p.exists():
            chunks += rst_chunks(p, f"mujoco/doc/{name}")
    for rel in NOTE_FILES:
        if (root / rel).exists():
            chunks += markdown_chunks(root / rel, "notes", rel)
    seen = {}
    for c in chunks:  # duplicate headings inside one file: suffix the later ones
        if c.chunk_id in seen:
            seen[c.chunk_id] += 1
            c.chunk_id = f"{c.chunk_id}+{seen[c.chunk_id]}"
        else:
            seen[c.chunk_id] = 0
    return chunks


def save_corpus(chunks: list[Chunk], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c)) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_corpus(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as fh:
        return [Chunk(**json.loads(line)) for line in fh if line.strip()]

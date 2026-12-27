"""Підготовка документів OWASP і поділ на чанки."""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from datetime import date
from urllib.request import urlopen

import config


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.ASCII)
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})", re.ASCII)
SKIP_SECTIONS = {"references", "related articles"}
REQUIRED = ("title", "slug", "url")


def parse_document(text: str) -> tuple[dict, str]:
    """Відокремлює метадані (блок між рядками ---) від тексту Markdown."""
    text = text.lstrip(chr(0xFEFF))      # позначка BOM на початку файлу
    match = re.match(r"\A---\s*\n(.*?)\n---\s*\n", text, re.DOTALL | re.ASCII)
    if not match:
        raise ValueError("на початку файлу немає блоку метаданих між рядками ---")
    meta = {}
    for line in match.group(1).splitlines():
        key, separator, value = line.partition(":")
        if separator:
            meta[key.strip()] = value.strip().strip('"')
    missing = [key for key in REQUIRED if not meta.get(key)]
    if missing:
        raise ValueError(f"у метаданих немає полів: {', '.join(missing)}")
    return meta, text[match.end():]


def clean_heading(title: str) -> str:
    title = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", title, flags=re.ASCII)  # посилання -> текст
    title = re.sub(r"\\(.)", r"\1", title, flags=re.ASCII)   # C\# -> C#
    return title.replace("`", "").replace("**", "").strip()


def slugify(title: str) -> str:
    """Якір розділу, як на сайті cheatsheetseries.owasp.org."""
    value = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    value = re.sub(r"[^\w\s-]", "", value, flags=re.ASCII).strip().lower()
    return re.sub(r"[-\s]+", "-", value, flags=re.ASCII)


def closes(line: str, fence: str) -> bool:
    line = line.strip()
    return line.startswith(fence) and not line.strip(fence[0])


def split_sections(body: str) -> list[dict]:
    """Ділить текст за заголовками H2-H6; рядки з # усередині коду заголовками не є."""
    current = {"path": "Overview", "anchor": "", "skip": False, "lines": []}
    sections, stack, used_anchors, fence = [current], [], set(), None
    for line in body.splitlines():
        marker = FENCE_RE.match(line)
        heading = None if fence or marker else HEADING_RE.match(line)
        if fence:
            if closes(line, fence):
                fence = None
        elif marker:
            fence = marker.group(1)
        if not heading:
            current["lines"].append(line)
            continue
        level, name = len(heading.group(1)), clean_heading(heading.group(2))
        if level == 1:                       # назва документа вже є в метаданих
            continue
        base = slugify(name) or "section"
        anchor, suffix = base, 1
        while anchor in used_anchors:
            anchor = f"{base}_{suffix}"
            suffix += 1
        used_anchors.add(anchor)
        stack = [item for item in stack if item[0] < level] + [(level, name)]
        names = [n for _, n in stack]
        current = {"path": " > ".join(names), "anchor": anchor, "lines": [],
                   "skip": any(n.lower() in SKIP_SECTIONS for n in names)}
        sections.append(current)
    return sections


def split_blocks(text: str) -> list[str]:
    """Абзаци, списки й таблиці розділяє порожній рядок; блок коду лишається цілим."""
    blocks, current, fence = [], [], None

    def flush():
        if current:
            blocks.append("\n".join(current))
            current.clear()

    for line in text.splitlines():
        marker = FENCE_RE.match(line)
        if fence:
            current.append(line)
            if closes(line, fence):
                fence = None
                flush()
        elif marker:
            flush()
            fence = marker.group(1)
            current.append(line)
        elif line.strip():
            current.append(line)
        else:
            flush()
    flush()
    return blocks


def pack(units: list[str], max_len: int, overlap: int, sep: str = "\n\n") -> list[str]:
    """Збирає одиниці у чанки <= max_len; останні одиниці чанка повторюються в наступному."""
    chunks, current = [], []
    size = lambda parts: len(sep.join(parts))
    for unit in units:
        if current and size(current + [unit]) > max_len:
            chunks.append(sep.join(current))
            tail = []
            for previous in reversed(current):
                if size([previous] + tail) > overlap:
                    break
                tail.insert(0, previous)
            current = tail if size(tail + [unit]) <= max_len else []
        current.append(unit)
    if current:
        chunks.append(sep.join(current))
    return chunks


def hard_cut(text: str, max_len: int) -> list[str]:
    pieces = []
    while len(text) > max_len:
        cut = text.rfind(" ", 0, max_len)
        cut = cut if cut > 0 else max_len
        pieces.append(text[:cut])
        text = text[cut:].lstrip()
    return pieces + [text] if text else pieces


def fit(block: str, max_len: int) -> list[str]:
    """Ділить задовгий блок: код за рядками, текст за рядками та реченнями."""
    if len(block) <= max_len:
        return [block]
    lines = block.split("\n")
    marker = FENCE_RE.match(lines[0])
    if marker:                               # кожна частина коду має свої огорожі
        opening, closing = lines[0], marker.group(1)
        room = max_len - len(opening) - len(closing) - 2
        body = lines[1:-1] if closes(lines[-1], closing) else lines[1:]
        units = [piece for line in body for piece in hard_cut(line, room)]
        return [f"{opening}\n{part}\n{closing}" for part in pack(units, room, 0, "\n")]
    if len(lines) > 1:
        return pack([p for line in lines for p in fit(line, max_len)], max_len, 0, "\n")
    sentences = re.split(r"(?<=[.!?])\s+", block, flags=re.ASCII)
    return pack([p for s in sentences for p in hard_cut(s, max_len)], max_len, 0, " ")


def chunk_document(text: str) -> list[dict]:
    meta, body = parse_document(text)
    chunks = []
    for section in split_sections(body):
        content = "\n".join(section["lines"]).strip()
        if not content or section["skip"]:
            continue
        header = f"{meta['title']} | Section: {section['path']}\n"
        limit = config.CHUNK_SIZE - len(header)
        units = [piece for block in split_blocks(content) for piece in fit(block, limit)]
        anchor = section["anchor"]
        for n, part in enumerate(pack(units, limit, config.CHUNK_OVERLAP)):
            chunks.append({
                "id": f"{meta['slug']}:{anchor}:{n}",
                "text": header + part,       # заголовок додає чанку контекст
                "metadata": {
                    "doc": meta["slug"], "title": meta["title"], "section": section["path"],
                    "topic": meta.get("topic", ""), "has_code": "```" in part,
                    "url": meta["url"] + (f"#{anchor}" if anchor else ""),
                },
            })
    return chunks


def load_documents(folder=config.DOCS_DIR) -> list[dict]:
    chunks, slugs = [], set()
    for path in sorted(folder.glob("*.md")):
        try:
            part = chunk_document(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        if not part:
            raise ValueError(f"{path.name}: у документі немає тексту")
        slug = part[0]["metadata"]["doc"]
        if slug in slugs:
            raise ValueError(f"{path.name}: slug '{slug}' уже використано в іншому файлі")
        slugs.add(slug)
        chunks += part
    return chunks


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_chunk_ids(chunks: list[dict]):
    counts = Counter(c["id"] for c in chunks)
    duplicates = [identifier for identifier, count in counts.items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate chunk IDs: {', '.join(duplicates[:5])}. Run python documents.py chunk.")


def create_chunks():
    chunks = load_documents()
    if not chunks:
        raise SystemExit(f"У папці {config.DOCS_DIR} немає файлів .md (спочатку виконайте documents.py prepare)")
    validate_chunk_ids(chunks)
    with open(config.CHUNKS_PATH, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    lengths = [len(c["text"]) for c in chunks]
    print(f"Чанків: {len(chunks)}; довжина min/avg/max: "
          f"{min(lengths)}/{sum(lengths) // len(lengths)}/{max(lengths)}")
    print(f"Унікальних ID: {len(chunks)}/{len(chunks)}")
    for doc, count in sorted(Counter(c["metadata"]["doc"] for c in chunks).items()):
        print(f"  {doc:<28} {count}")
    print(f"Чанків із кодом: {sum(c['metadata']['has_code'] for c in chunks)}")


OWASP_RAW = "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/"
OWASP_GITHUB = "https://github.com/OWASP/CheatSheetSeries/blob/master/cheatsheets/"
OWASP_SITE = "https://cheatsheetseries.owasp.org/cheatsheets/"

DOCS = [
    ("Authentication_Cheat_Sheet", "authentication", "authentication"),
    ("Password_Storage_Cheat_Sheet", "password-storage", "authentication"),
    ("Session_Management_Cheat_Sheet", "session-management", "sessions"),
    ("SQL_Injection_Prevention_Cheat_Sheet", "sql-injection", "injection"),
    ("Cross_Site_Scripting_Prevention_Cheat_Sheet", "xss-prevention", "injection"),
    ("Input_Validation_Cheat_Sheet", "input-validation", "validation"),
    ("Logging_Cheat_Sheet", "logging", "monitoring"),
    ("LLM_Prompt_Injection_Prevention_Cheat_Sheet", "llm-prompt-injection", "ai"),
]

INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)", re.DOTALL)
DEST = r"(?:[^()\n]|\([^()\n]*\))*"
IMAGE = re.compile(r"!\[([^\]]*)\]\(" + DEST + r"\)")
LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(" + DEST + r"\)")
HTML = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s+[^<>]*?)?\s*/?>")


def clean_prose(text, counts):
    protected = []

    def protect(match):
        protected.append(match.group())
        return f"\x00{len(protected) - 1}\x00"

    text = INLINE_CODE.sub(protect, text)

    def image(match):
        alt = match.group(1).strip()
        return f"[Image description: {alt}]" if alt else ""

    text, n = IMAGE.subn(image, text)
    counts["images"] += n
    text, n = LINK.subn(r"\1", text)
    counts["links"] += n
    text, n = HTML.subn("", text)
    counts["html"] += n
    return re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], text)


def prepare(raw, stem, slug, topic):
    lines, prose = [], []
    counts = Counter()
    fence, skip_level, title = None, None, None

    def flush():
        if prose:
            lines.append(clean_prose("\n".join(prose), counts))
            prose.clear()

    for line in raw.lstrip("\ufeff").splitlines():
        marker = FENCE_RE.match(line)
        heading = None if fence or marker else HEADING_RE.match(line)
        if heading:
            level, name = len(heading.group(1)), clean_heading(heading.group(2))
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and name.lower() in SKIP_SECTIONS:
                flush()
                skip_level = level
                counts["sections"] += 1
            if skip_level is None:
                if level == 1:
                    if title is not None:
                        raise ValueError(f"{stem}: multiple H1 headings")
                    title = name
                    counts["h1"] += 1
                elif level == 2:
                    counts["h2"] += 1

        if fence:
            if skip_level is None:
                lines.append(line)
            if closes(line, fence):
                fence = None
        elif marker:
            flush()
            fence = marker.group(1)
            if skip_level is None:
                lines.append(line)
        elif skip_level is None and line.startswith(("    ", "\t")):
            flush()
            lines.append(line)
        elif skip_level is None:
            prose.append(line)

    flush()
    if fence:
        raise ValueError(f"{stem}: unclosed code fence")
    if not title:
        raise ValueError(f"{stem}: no H1 heading")

    metadata = (
        f"---\ntitle: {title}\nslug: {slug}\n"
        f"url: {OWASP_SITE}{stem}.html\n"
        f"source: {OWASP_GITHUB}{stem}.md\n"
        f"topic: {topic}\naccessed: {date.today().isoformat()}\n"
        "license: CC BY-SA 4.0\n---\n\n"
    )
    return metadata + "\n".join(lines).strip() + "\n", counts


def prepare_documents(download: bool = False):
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for stem, slug, topic in DOCS:
        path = config.RAW_DIR / f"{stem}.md"
        if not path.exists():
            if not download:
                raise SystemExit(f"Missing {path.name}. Use --download or download it manually.")
            print(f"Downloading {path.name}...")
            try:
                with urlopen(OWASP_RAW + path.name, timeout=60) as response:
                    raw = response.read()
                raw.decode("utf-8-sig")
            except (OSError, UnicodeError) as exc:
                raise SystemExit(f"Cannot download {path.name}: {exc}. Download it manually into {config.RAW_DIR}.") from exc
            path.write_bytes(raw)

        prepared, counts = prepare(path.read_text(encoding="utf-8-sig"), stem, slug, topic)
        (config.DOCS_DIR / f"{slug}.md").write_text(prepared, encoding="utf-8")
        rows.append({"file": f"{slug}.md", **{k: counts[k] for k in ("h2", "sections", "links", "images", "html")}})
        print(f"{slug:24} H2={counts['h2']:3} removed sections={counts['sections']} "
              f"links={counts['links']} images={counts['images']} HTML={counts['html']}")

    with (config.DATA_DIR / "preparation.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["file", "h2", "sections", "links", "images", "html"])
        writer.writeheader()
        writer.writerows(rows)
    print("Review data/docs against data/raw, especially images, HTML and remaining links.")

def main():
    parser = argparse.ArgumentParser(description="OWASP document preparation and chunking")
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="Prepare Markdown documents")
    preparation.add_argument("--download", action="store_true", help="Download missing originals from GitHub")
    commands.add_parser("chunk", help="Create chunks from the prepared documents")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_documents(args.download)
    else:
        create_chunks()


if __name__ == "__main__":
    main()

"""Загрузка ТЗ (docx / pdf / md / txt) и разбиение на разделы и атомарные требования."""
from __future__ import annotations

import io
import re
from pathlib import Path

from .models import Requirement, Section

HEADING_RE = re.compile(
    r"^\s*(?:(#{1,4})\s+(.+)|(\d+(?:\.\d+){0,3})\.?\s+([А-ЯЁA-ZӘҒҚҢӨҰҮҺІ][^\n]{2,120}))\s*$"
)
REQ_MARKERS = re.compile(
    r"(долж(ен|на|ны|но)|необходимо|требуется|обязан|следует|обеспечива|поддержива|"
    r"реализ|предусмотр|позволя|будет|сделать|shall|must|should|тиіс|қажет)",
    re.I,
)
EXPLICIT_REQ_RE = re.compile(r"^\s*(?:[-*•–]\s*)?(?:[A-Za-zА-Яа-я]{1,12}[-_]\d+(?:\.\d+)*|\d+(?:\.\d+)+)[:.)]?\s+")
BULLET_RE = re.compile(r"^\s*(?:[-*•–]|\d+[.)]|[a-zа-я][.)])\s+")


# ---------- чтение файлов ----------

SUPPORTED = (".pdf", ".docx", ".md", ".markdown", ".txt")
HINTS = {
    ".doc": "старый формат Word: откройте файл в Word и сохраните как DOCX",
    ".rtf": "сохраните документ как DOCX или TXT",
    ".odt": "сохраните документ как DOCX",
    ".pages": "экспортируйте документ в DOCX или PDF",
}


class InputError(ValueError):
    """The input file cannot be checked: unsupported, empty, damaged or not a text document."""


def check_input(path: str | Path) -> None:
    """Validate the input document before any analysis; raises InputError with a clear Russian message."""
    path = Path(path)
    ext = path.suffix.lower()
    if not path.is_file():
        raise InputError(f"Файл не найден: {path}")
    if ext not in SUPPORTED:
        hint = HINTS.get(ext, "сохраните документ как DOCX, PDF (с текстовым слоем), MD или TXT")
        raise InputError(f"Формат «{ext or 'без расширения'}» не поддерживается: {hint}. "
                         "Поддерживаются PDF с текстовым слоем, DOCX, MD и TXT.")
    if path.stat().st_size == 0:
        raise InputError(f"Файл пустой: {path.name}")
    head = path.read_bytes()[:2048]
    if ext == ".pdf" and b"%PDF" not in head[:1024]:
        raise InputError(f"Файл {path.name} повреждён или не является PDF (нет заголовка PDF). "
                         "Откройте его в программе просмотра PDF и сохраните заново.")
    if ext == ".docx" and not head.startswith(b"PK"):
        raise InputError(f"Файл {path.name} повреждён или не является DOCX. "
                         "Если это старый документ Word, откройте его в Word и сохраните как DOCX.")


def _decode_text(data: bytes, filename: str) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):          # «Юникод» из Блокнота (UTF-16)
        return data.decode("utf-16")
    if b"\x00" in data[:8192]:
        raise InputError(f"Файл {filename} не похож на текстовый документ: внутри двоичные данные. "
                         "Сохраните документ как DOCX, PDF, MD или TXT.")
    for enc in ("utf-8-sig", "cp1251"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("utf-8", errors="replace")
    sample = text[:20000]
    bad = sum(1 for ch in sample if (ord(ch) < 32 and ch not in "\n\r\t\f") or ch == "\ufffd")
    letters = sum(ch.isalpha() for ch in sample)
    if sample.strip() and (bad / len(sample) > 0.02 or letters / max(1, len(sample.strip())) < 0.3):
        raise InputError(f"Файл {filename} не похож на текстовый документ (повреждён или это не текст). "
                         "Сохраните документ как DOCX, PDF, MD или TXT.")
    return text


def read_file(path: str | Path) -> str:
    path = Path(path)
    check_input(path)
    text = read_bytes(path.read_bytes(), path.name)
    if not text.strip():
        raise InputError(f"Файл пустой: в {path.name} нет текста." if path.suffix.lower() != ".pdf"
                         else "Нет текстового слоя. Сначала выполните OCR.")
    return text


def read_bytes(data: bytes, filename: str) -> str:
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "docx":
        try:
            return _read_docx(data)
        except InputError:
            raise
        except Exception as e:   # zipfile.BadZipFile, KeyError, lxml errors …
            raise InputError(f"Файл {filename} повреждён или не является DOCX ({type(e).__name__}). "
                             "Откройте его в Word и сохраните заново как DOCX.") from e
    if ext == "pdf":
        try:
            return _read_pdf(data)
        except Exception as e:   # pypdf errors on truncated / damaged files
            raise InputError(f"Файл {filename} повреждён и не читается как PDF ({type(e).__name__}). "
                             "Откройте его в программе просмотра PDF и сохраните заново.") from e
    return _decode_text(data, filename)


def _read_docx(data: bytes) -> str:
    import docx  # python-docx

    d = docx.Document(io.BytesIO(data))
    lines: list[str] = []
    for block in d.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = docx.text.paragraph.Paragraph(block, d)
            t = p.text.strip()
            if not t:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            m = re.search(r"(heading|заголовок)\s*(\d)", style)
            if m:
                lines.append("#" * int(m.group(2)) + " " + t)
            elif "list" in style or "спис" in style:
                lines.append("- " + t)
            else:
                lines.append(t)
        elif tag == "tbl":  # таблицы -> строки "a | b | c"
            t = docx.table.Table(block, d)
            for row in t.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _read_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


# ---------- структура ----------

def split_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    cur_title, cur_level, buf = "Преамбула", 1, []

    def flush():
        body = "\n".join(buf).strip()
        if body or cur_title != "Преамбула":
            sections.append(Section(id=f"S{len(sections) + 1}", title=cur_title.strip(),
                                    text=body, level=cur_level))

    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if m and len(line.strip()) < 130 and not line.strip().endswith((";", ",")) and (m.group(1) or not REQ_MARKERS.search(line)):
            flush()
            buf = []
            if m.group(1):
                cur_level, cur_title = len(m.group(1)), m.group(2)
            else:
                cur_level, cur_title = m.group(3).count(".") + 1, f"{m.group(3)} {m.group(4)}"
        else:
            buf.append(line)
    flush()
    return [s for s in sections if s.title or s.text]


def extract_requirements(sections: list[Section]) -> list[Requirement]:
    reqs: list[Requirement] = []
    for s in sections:
        for chunk in _chunks(s.text):
            if len(chunk) < 12:
                continue
            if BULLET_RE.match(chunk) or REQ_MARKERS.search(chunk) or chunk.startswith("|") or EXPLICIT_REQ_RE.match(chunk) or re.search(r"интеграц|срок|этап|бюджет", s.title, re.I):
                clean = BULLET_RE.sub("", chunk).strip()
                reqs.append(Requirement(id=f"REQ-{len(reqs) + 1:03d}", section_id=s.id, text=clean))
    return reqs


def _chunks(text: str) -> list[str]:
    """Пункты списков — отдельные требования; абзацы делим на предложения."""
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("|"):
            if not re.fullmatch(r"[|:\-\s]+", line):
                out.append(line)
            continue
        if BULLET_RE.match(line) or EXPLICIT_REQ_RE.match(line):
            out.append(line)
        else:
            out.extend(x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])", line) if x.strip())
    return out


def guess_title(text: str) -> str:
    for line in text.splitlines():
        t = line.strip("# ").strip()
        if 5 < len(t) < 150:
            return t
    return "Техническое задание"

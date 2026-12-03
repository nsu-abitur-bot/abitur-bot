"""Description evidence for comparisons of named programs."""

import re
from dataclasses import dataclass

from lightrag import LightRAG

from db.postgres.services.admission_score import program_acronyms
from rag.crag import CragChunk, detect_level
from rag.program_exams import ProgramCard, program_name_key, read_program_card
from rag.trace import LightragTrace, RetrievalResult

_CODE = re.compile(r"\b\d{2}\.\d{2}\.\d{2}\b")
_DIRECT = re.compile(r"\bчем\s+(.+?)\s+(?:отличается|различается)\s+от\s+(.+)", re.I)
_PAIR = re.compile(
    r"\b(?:сравни\w*|в\s+ч[её]м\s+(?:разница|различие|отличие)\s+между|"
    r"чем\s+(?:отличаются|различаются))\s+(.+)",
    re.I,
)
_FOLLOWUP = re.compile(
    r"^(?:(?:ну|а|и|теперь|на основе этого)\s+)*"
    r"(?:чем\s+(?:они\s+)?(?:отличаются|различаются)|"
    r"(?:скажи\s+)?в\s+ч[её]м\s+(?:разница|отличие))[,.!?\s]*$",
    re.I,
)
_JOIN = re.compile(r"\s+(?:и|с|или)\s+", re.I)
_SCORE_TAIL = re.compile(
    r"(?:[,;?]\s*|\s+)(?:(?:и|а)(?:\s+также)?\s+)?"
    r"(?=(?:(?:какие|каковы|какой|каков)\s+)?"
    r"(?:у\s+них\s+)?(?:проходн\w*|средн\w*)\s+балл)",
    re.I,
)
_SCORE_SCOPE = re.compile(r"\bпо\s+(?:проходн\w*|средн\w*)\s+балл", re.I)
_SUBJECT_END = re.compile(r"[,;?!]|\s+по\s+(?:содержанию|обучению|программе)\b", re.I)
_SPECIALTY_TOKEN = re.compile(r"[А-ЯЁ]{2,8}")
_DESCRIPTION_END = re.compile(
    r"возможности для поступления|экзамены для поступающих|единый государственный "
    r"экзамен|вступительные испытания|условия поступления|что нужно знать|"
    r"подать заявление|стоимость обучения|бюджетные места|проходные баллы|"
    r"форма обучения|учебный план|контакты|как поступить|\bЕГЭ\b",
    re.I,
)


@dataclass(frozen=True)
class ProgramComparison:
    question: str
    pairs: tuple[tuple[str, str], ...]
    score_question: str | None = None


@dataclass(frozen=True)
class ComparisonEvidence:
    codes: tuple[str, ...]
    descriptions: tuple[tuple[str, str], ...]
    missing: tuple[str, ...]


def _subject(text: str) -> str:
    return _SUBJECT_END.split(text, maxsplit=1)[0].strip(' .«»"')


def _pairs(question: str) -> tuple[tuple[str, str], ...]:
    if match := _DIRECT.search(question):
        left, right = map(_subject, match.groups())
        return ((left, right),) if left and right else ()
    if match := _PAIR.search(question):
        text = _subject(match[1])
        return tuple(
            (text[: join.start()].strip(' «»"'), text[join.end() :].strip(' «»"'))
            for join in _JOIN.finditer(text)
            if text.count("(", 0, join.start()) == text.count(")", 0, join.start())
        )
    return ()


def parse_program_comparison(
    question: str, previous_question: str = ""
) -> ProgramComparison | None:
    """Find an explicit comparison or a continuation of the last comparison."""
    if _SCORE_SCOPE.search(question):
        return None
    parts = _SCORE_TAIL.split(question, maxsplit=1)
    description_question = parts[0].rstrip(" ,;")
    pairs = _pairs(description_question)
    if not pairs and _FOLLOWUP.fullmatch(description_question):
        previous_description = _SCORE_TAIL.split(previous_question, maxsplit=1)[0]
        pairs = _pairs(previous_description)
        if pairs:
            description_question = previous_description
    if not pairs:
        return None
    return ProgramComparison(
        description_question, pairs, parts[1] if len(parts) > 1 else None
    )


def _find_card(
    subject: str, cards: list[ProgramCard], level: str | None
) -> ProgramCard | None:
    key = program_name_key(subject)
    tokens = set(key.split())
    explicit_code = _CODE.search(subject)
    candidates = []
    for card in cards:
        if explicit_code and card.code != explicit_code[0]:
            continue
        if level and card.level and level != card.level and not explicit_code:
            continue
        profile = program_name_key(card.profile)
        name = program_name_key(card.name)
        if profile and f" {profile} " in f" {key} ":
            rank = 3
        elif explicit_code or (name and f" {name} " in f" {key} "):
            rank = 2
        elif tokens & (program_acronyms(card.name) | program_acronyms(card.profile)):
            rank = 1
        else:
            continue
        candidates.append((rank, card))
    if not candidates:
        return None
    best = max(rank for rank, _ in candidates)
    matches = [card for rank, card in candidates if rank == best]
    return matches[0] if len(matches) == 1 else None


def _description(text: str, card: ProgramCard) -> str:
    lines = text.splitlines()
    # Old imports may include navigation before the heading.
    for i, line in enumerate(lines):
        if card.code in line and program_name_key(card.name) in program_name_key(line):
            lines = lines[i + 1 :]
            break
    before_admissions = _DESCRIPTION_END.split("\n".join(lines), maxsplit=1)[0]
    paragraphs = [
        line
        for raw in before_admissions.splitlines()
        if len(line := raw.strip(" #*\t")) >= 30 and not _CODE.search(line)
    ]
    return "\n".join(paragraphs)[:2200].strip()


def _kept_description(card: ProgramCard, kept: list[CragChunk]) -> str:
    for chunk in kept:
        if not card.url or chunk.source_url != card.url:
            continue
        header = read_program_card(card.doc_id, card.url, "", chunk.content)
        if header and header.code == card.code:
            if description := _description(chunk.content, card):
                return description
    return ""


async def retrieve_program_comparison(
    rag: LightRAG,
    comparison: ProgramComparison,
    cards: list[ProgramCard],
    kept: list[CragChunk],
    trace: LightragTrace,
) -> RetrievalResult | None:
    """Preserve descriptions found by CRAG and read the missing indexed cards."""
    level = detect_level(comparison.question)
    options = [
        (pair, [_find_card(side, cards, level) for side in pair])
        for pair in comparison.pairs
    ]
    sides, selected = max(
        options, key=lambda option: sum(c is not None for c in option[1])
    )
    if not any(selected) and not any(
        _CODE.search(side) or _SPECIALTY_TOKEN.fullmatch(side.partition("(")[0].strip())
        for side in sides
    ):
        return None
    if selected[0] is not None and selected[0] == selected[1]:
        return None

    descriptions = []
    missing = []
    codes = []
    sources = []
    for subject, card in zip(sides, selected, strict=True):
        label = card.label if card else subject
        code = (
            card.code if card else (match[0] if (match := _CODE.search(subject)) else "")
        )
        codes.append(code)
        description = _kept_description(card, kept) if card else ""
        if card and not description:
            document = await rag.full_docs.get_by_id(card.doc_id)
            description = _description(str((document or {}).get("content") or ""), card)
            trace.note(
                f"program_comparison lookup code={code} doc_id={card.doc_id} "
                f"url={card.url} found={bool(description)}"
            )
        if description:
            descriptions.append((label, description))
            if card and card.url and all(s["url"] != card.url for s in sources):
                sources.append({"url": card.url, "title": card.title})
        else:
            missing.append(label)
    context = "\n\n".join(
        f"{label}\n{description}" for label, description in descriptions
    )
    trace.note(
        f"program_comparison evidence={[s['url'] for s in sources]} missing={missing}"
    )
    return RetrievalResult(
        context=context,
        sources=sources,
        trace=trace.get_lines(),
        comparison=ComparisonEvidence(tuple(codes), tuple(descriptions), tuple(missing)),
    )

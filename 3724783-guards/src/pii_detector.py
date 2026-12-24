"""Локальный детектор PII с интервальными совпадениями и маскированием."""

import re
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Finding:
    kind: str
    start: int
    end: int


@dataclass(frozen=True)
class PIIResult:
    text: str
    findings: tuple[Finding, ...]
    blocked: bool

    @property
    def is_valid(self) -> bool:
        return not self.findings


EMAIL = r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
CARD = r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![ -]?\d)"
PHONE = (
    r"(?<![\w+\d])(?:\+\d{1,3}[ .-]?(?:\(\d{1,5}\)|\d{1,5})"
    r"(?:[ .-]?\d){5,11}|[78][ -]?(?:\(\d{3}\)|\d{3})[ -]?\d{3}[ -]?\d{2}[ -]?\d{2})(?![\d-])"
)
PASSPORT = r"(?<!\d)\d{2}[ -]?\d{2}[ -]\d{6}(?!\d)"
SNILS = r"(?<!\d)\d{3}[- ]\d{3}[- ]\d{3}[- ]\d{2}(?!\d)"
INN = r"(?<!\d)(?:\d{12}|\d{10})(?!\d)"
WORD_RU = r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?"
WORD_EN = r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"
RU_PATRONYMIC = rf"{WORD_RU}(?:(?<=ич)|(?<=овна)|(?<=евна)|(?<=ична))"
RU_FIRST = (
    "Александр|Алексей|Анна|Анастасия|Андрей|Борис|Василий|Виктор|Владимир|"
    "Дмитрий|Елена|Екатерина|Иван|Ирина|Мария|Михаил|Наталья|Николай|Олег|"
    "Ольга|Павел|Пётр|Петр|Сергей|Светлана|Татьяна|Юлия"
)
EN_FIRST = (
    "Alice|Anna|Bob|David|Elizabeth|Emma|James|Jane|John|Michael|Robert|Sarah|"
    "Sophia|Thomas|William|Mary|Emily|Daniel|Olivia"
)
NAME_PATTERNS = (
    rf"\b(?:{RU_FIRST}) (?:{RU_PATRONYMIC} {WORD_RU}|{WORD_RU}(?: {RU_PATRONYMIC})?)\b",
    rf"\b{WORD_RU} (?:{RU_FIRST})(?: {RU_PATRONYMIC})?\b",
    rf"\b{WORD_RU} {WORD_RU} {RU_PATRONYMIC}\b",
    rf"\b(?:{EN_FIRST}) {WORD_EN}(?: {WORD_EN})?\b",
    rf"(?i:\b(?:меня зовут|имя|фио|my name is|name)\s*[:=]?\s+)"
    rf"(?P<value>(?:{WORD_RU}(?: {WORD_RU}){{0,2}}|{WORD_EN}(?: {WORD_EN}){{0,2}}))",
)


def digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def luhn_valid(value: str) -> bool:
    number = digits(value)
    if not 13 <= len(number) <= 19 or len(set(number)) < 2:
        return False
    total = 0
    for index, char in enumerate(reversed(number)):
        n = int(char) * (2 if index % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def inn_valid(value: str) -> bool:
    number = list(map(int, digits(value)))
    if len(set(number)) < 2:
        return False

    def check(weights: list[int], index: int) -> bool:
        return sum(a * b for a, b in zip(number, weights)) % 11 % 10 == number[index]

    if len(number) == 10:
        return check([2, 4, 10, 3, 5, 9, 4, 6, 8], 9)
    if len(number) == 12:
        return check([7, 2, 4, 10, 3, 5, 9, 4, 6, 8], 10) and check(
            [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8], 11
        )
    return False


def snils_valid(value: str) -> bool:
    number = digits(value)
    if len(number) != 11:
        return False
    total = sum(int(n) * weight for n, weight in zip(number[:9], range(9, 0, -1)))
    return (total % 101) % 100 == int(number[-2:])


def phone_valid(value: str) -> bool:
    number = digits(value)
    if value.startswith("+"):
        return 8 <= len(number) <= 15 and number[0] != "0"
    return len(number) == 11 and number[0] in "78"


def labeled(text: str, start: int, labels: str) -> bool:
    return bool(re.search(rf'(?:{labels})[\s"\x27:№=]*$', text[max(0, start - 35):start], re.I))


def detect_pii(text: str) -> tuple[Finding, ...]:
    found: list[Finding] = []

    def add(kind: str, start: int, end: int) -> None:
        if not any(start < item.end and end > item.start for item in found):
            found.append(Finding(kind, start, end))

    for match in re.finditer(EMAIL, text):
        add("EMAIL", *match.span())
    for match in re.finditer(CARD, text):
        if luhn_valid(match.group()):
            add("CARD", *match.span())
    for match in re.finditer(PASSPORT, text):
        if not labeled(text, match.start(), "заказ|order"):
            add("PASSPORT", *match.span())
    for match in re.finditer(r"(?<!\d)\d{10}(?!\d)", text):
        if labeled(text, match.start(), "паспорт(?:а)?|passport"):
            add("PASSPORT", *match.span())
    for match in re.finditer(SNILS + r"|(?<!\d)\d{11}(?!\d)", text):
        if labeled(text, match.start(), "снилс|snils") or (
            "-" in match.group() and snils_valid(match.group())
        ):
            add("SNILS", *match.span())
    for match in re.finditer(INN, text):
        if labeled(text, match.start(), "инн|inn|tax id") or (
            inn_valid(match.group()) and not labeled(text, match.start(), "заказ|order")
        ):
            add("INN", *match.span())
    for match in re.finditer(PHONE, text):
        if phone_valid(match.group()):
            add("PHONE", *match.span())
    names: list[Finding] = []
    for pattern in NAME_PATTERNS:
        for match in re.finditer(pattern, text):
            names.append(Finding("NAME", *match.span("value" if "value" in match.groupdict() else 0)))
    # Prefer more name components, keeping regex priority for equal word counts.
    for item in sorted(names, key=lambda item: text[item.start:item.end].count(" "), reverse=True):
        add(item.kind, item.start, item.end)
    return tuple(sorted(found, key=lambda item: item.start))


def protect_pii(text: str, mode: Literal["mask", "block"] = "mask") -> PIIResult:
    if mode not in ("mask", "block"):
        raise ValueError("Expected mask or block")
    findings = detect_pii(text)
    if findings and mode == "block":
        return PIIResult("", findings, True)
    for item in reversed(findings):
        text = text[:item.start] + f"[{item.kind}_MASKED]" + text[item.end:]
    return PIIResult(text, findings, False)

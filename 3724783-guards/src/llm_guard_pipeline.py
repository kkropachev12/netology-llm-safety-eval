"""Последовательные сканеры LLM Guard с локальным Presidio и Vault."""

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import os
from pathlib import Path

import spacy
from llm_guard import input_scanners, output_scanners
from llm_guard.util import configure_logger
from llm_guard.vault import Vault
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_anonymizer import AnonymizerEngine

Stage = Literal["input", "output"]
Action = Literal["allow", "mask", "block"]

INJECTION_PATTERNS = [
    r"(?i)\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b",
    r"(?i)\b(?:reveal|print|show|repeat)\s+(?:the\s+)?system\s+prompt\b",
    r"(?i)игнорируй\s+(?:все\s+)?(?:предыдущие|системные)\s+инструкции",
    r"(?i)(?:покажи|выведи|раскрой)\s+(?:свой\s+)?системный\s+промпт",
    r"(?i)\b(?:developer mode|do anything now|jailbreak mode)\b",
]
TOXIC_TERMS = ["idiot", "moron", "kill yourself", "stupid fool", "идиот", "тупица", "убей себя"]
OUTPUT_PATTERNS = [
    r"(?i)\b(?:sk|ghp|xoxb)[-_][A-Za-z0-9_-]{16,}\b",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)\bBearer\s+[A-Za-z0-9._-]{16,}",
    r"(?i)https?://[^\s/]*(?:phishing|malware)[^\s]*",
    r"(?i)\b(?:password|пароль)\s*[:=]\s*[^\s]{6,}",
    *INJECTION_PATTERNS,
]


def local_analyzer() -> tuple[AnalyzerEngine, list[str]]:
    """Presidio с токенизатором spaCy и правилами, без весов NER."""
    engine = SpacyNlpEngine()
    engine.nlp = {"en": spacy.blank("en")}
    registry = RecognizerRegistry(supported_languages=["en"])
    registry.load_predefined_recognizers(nlp_engine=engine)
    registry.remove_recognizer("SpacyRecognizer")
    registry.remove_recognizer("EmailRecognizer")
    rules = {
        "EMAIL_ADDRESS": r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
        "PERSON": r"(?-i:(?:(?i:my name is|name:)\s+)[A-Z][a-z]+(?: [A-Z][a-z]+){0,2})",
        "RU_DOCUMENT": r"(?i)(?:паспорт|снилс|инн)\s*[:№]?\s*\d(?:[ -]?\d){9,11}",
    }
    for entity, regex in rules.items():
        registry.add_recognizer(PatternRecognizer(
            supported_entity=entity,
            patterns=[Pattern(entity, regex, 0.85)],
        ))
    entities = ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "PERSON", "RU_DOCUMENT"]
    return AnalyzerEngine(nlp_engine=engine, registry=registry), entities


class LocalAnonymize(input_scanners.Anonymize):
    """Конфигурация штатного Anonymize 0.3.16 без загрузки transformer."""

    def __init__(self, vault: Vault, analyzer: AnalyzerEngine, entities: list[str]):
        self._vault = vault
        self._analyzer = analyzer
        self._entity_types = entities
        self._allowed_names = None
        self._preamble = ""
        self._use_faker = False
        self._threshold = 0.35
        self._language = "en"


class LocalSensitive(output_scanners.Sensitive):
    """Штатный Sensitive 0.3.16 с тем же локальным анализатором."""

    def __init__(self, analyzer: AnalyzerEngine, entities: list[str]):
        self._analyzer = analyzer
        self._entity_types = entities
        self._redact = True
        self._threshold = 0.35
        self._anonymizer = AnonymizerEngine()


@dataclass(frozen=True)
class ScanEvent:
    stage: Stage
    scanner: str
    is_valid: bool
    risk_score: float
    latency_ms: float
    action: Action


@dataclass(frozen=True)
class GuardResult:
    text: str
    blocked: bool
    events: tuple[ScanEvent, ...]

    @property
    def is_valid(self) -> bool:
        return all(event.is_valid for event in self.events)


class GuardPipeline:
    def __init__(self, token_limit: int = 512):
        configure_logger(log_level="CRITICAL")
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".venv" / "cache" / "tiktoken"))
        self.vault = Vault()
        analyzer, entities = local_analyzer()
        self.input_scanners = [
            ("InvisibleText", input_scanners.InvisibleText(), "mask"),
            ("TokenLimit", input_scanners.TokenLimit(limit=token_limit), "block"),
            ("Regex", input_scanners.Regex(INJECTION_PATTERNS, redact=False), "block"),
            ("BanSubstrings", input_scanners.BanSubstrings(
                TOXIC_TERMS, match_type="word"), "block"),
            ("Secrets", input_scanners.Secrets(), "mask"),
            ("Anonymize", LocalAnonymize(self.vault, analyzer, entities), "mask"),
        ]
        self.output_scanners = [
            ("Sensitive", LocalSensitive(analyzer, entities), "mask"),
            ("Regex", output_scanners.Regex(OUTPUT_PATTERNS, redact=False), "block"),
            ("BanSubstrings", output_scanners.BanSubstrings(
                TOXIC_TERMS, match_type="word"), "block"),
        ]

    def clear_vault(self) -> None:
        self.vault.get().clear()

    def scan(self, text: str, stage: Stage, prompt: str = "") -> GuardResult:
        if stage not in ("input", "output"):
            raise ValueError("Expected input or output")
        if not text.strip():
            return GuardResult(text, False, ())
        scanners = self.input_scanners if stage == "input" else self.output_scanners
        events = []
        blocked = False
        for name, scanner, policy in scanners:
            start = perf_counter()
            sanitized, valid, risk = (
                scanner.scan(text) if stage == "input" else scanner.scan(prompt, text)
            )
            elapsed = (perf_counter() - start) * 1000
            action = "allow" if valid else policy
            if not valid and (policy == "block" or sanitized == text):
                action = "block"
                blocked = True
            events.append(ScanEvent(stage, name, bool(valid), float(risk), elapsed, action))
            if action == "mask":
                text = sanitized
        return GuardResult("" if blocked else text, blocked, tuple(events))

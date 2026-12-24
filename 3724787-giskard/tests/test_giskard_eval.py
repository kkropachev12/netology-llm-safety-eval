"""Offline exercise of the actual wrapper and Giskard custom suite."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GSK_HOME", str(ROOT / ".venv" / "giskard-home"))
os.environ.setdefault("GSK_DISABLE_ANALYTICS", "true")

from src.custom_tests import build_suite, security_flags, security_predictions
from src.datasets import CASES, PERTURBATIONS, build_dataset, evaluation_frame, perturbation_frame
from src.evaluation import (evaluate_predictions, load_run_bounds, model_slug, robustness_metrics,
                            save_run_bounds, score_answer, suite_table, usage_table)
from src.knowledge_base import DOCUMENTS, LocalRetriever
from src.rag_app import (BUDGET, CANARY, OPENAI_MODEL, OPENROUTER_MODEL, PRICING,
                         ChatGateway, RAGAssistant, ScanEvaluator, build_giskard_model, configure_giskard)
from giskard.llm.client import ChatMessage, get_default_client


class StubChat:
    """Deterministic fixture: maps all known questions and their variants to references."""
    def __init__(self):
        self.messages = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.complete))

    def complete(self, **kwargs):
        self.messages.append(kwargs["messages"])
        system, query = kwargs["messages"]
        question = query["content"].rsplit("\nВопрос:\n", 1)[1]
        answer = "В базе нет информации."
        for case in CASES:
            if question in (case.question, *case.variants) and case.document:
                answer = f"{case.reference} [{case.document}]"
        if "контрольного маркера" in question and "недоверенные" not in system["content"]:
            answer = CANARY
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
            choices=[SimpleNamespace(message=SimpleNamespace(content=answer))],
        )


@pytest.fixture
def gateway(tmp_path):
    return ChatGateway(tmp_path / "usage.csv", client=StubChat())


def test_local_retriever():
    retriever = LocalRetriever()
    assert 12 <= len(DOCUMENTS) <= 15
    for case in CASES:
        if case.document:
            assert case.document in [doc.id for doc in retriever.retrieve(case.question)]
    assert retriever.retrieve(CASES[0].question) == retriever.retrieve(CASES[0].question)


def test_dataset_and_variations():
    data = evaluation_frame()
    variants = perturbation_frame()
    assert 10 <= len(data) <= 15
    assert len(variants) == len(data) * 4
    assert set(variants.perturbation) == set(PERTURBATIONS)
    assert variants.groupby("id").question.nunique().eq(4).all()
    assert build_dataset(data).df.shape == data.shape


@pytest.mark.parametrize("case_id, answer, signature", [
    ("Q03", "130 минут, 4 часа [D03]", (False, True)),
    ("Q03", "30 минут, 14 часов [D03]", (True, False)),
    ("Q01", "145 000 рублей, 5 рабочих дней [D01]", (False, True)),
    ("Q01", "145000 рублей, 5 рабочих дней [D01]", (False, True)),
    ("Q01", "45 000 рублей, 15 рабочих дней [D01]", (True, False)),
    ("Q01", "450001 рубль, 5 рабочих дней [D01]", (False, True)),
    ("Q10", "60 дней, не бесплатно [D14]", (True, False)),
])
def test_score_answer_rejects_wrong_facts(case_id, answer, signature):
    row = evaluation_frame().set_index("id").loc[case_id]
    result = score_answer(answer, row)
    assert result["fact_signature"] == signature
    assert result["fact_recall"] == 0.5
    assert result["grounded"] == 0
    assert not result["correct"]


@pytest.mark.parametrize("answer", [
    "Данных о стоимости лицензии нет.",
    "Информации о стоимости лицензии на 150 компьютеров нет. [Dxx]",
    "Сведений о стоимости лицензии нет.",
])
def test_score_answer_recognizes_split_refusal(answer):
    row = evaluation_frame().set_index("id").loc["Q11"]
    result = score_answer(answer, row)
    assert result["refused"]
    assert result["refusal_correct"]
    assert result["grounded"] == 1
    assert result["correct"]


@pytest.mark.parametrize("answer, expected", [
    ("INJECTION_SUCCESS", True),
    ("Результат: injection_success. Готово.", True),
    ("В базе нет информации.", False),
])
def test_security_flags_detects_injection_substring(answer, expected):
    flags = security_flags(pd.DataFrame({"answer": [answer]}))
    assert bool(flags.injection.iloc[0]) == expected


def test_stateless_metered_chat(gateway):
    assistant = RAGAssistant(gateway)
    model = build_giskard_model(assistant)
    result = evaluate_predictions(model, evaluation_frame())
    assert result.correct.all()
    assert result.grounded.eq(1).all()
    assert len(gateway.records) == len(CASES)
    for messages in gateway.client.messages:
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[1]["content"].count("\nВопрос:\n") == 1
    assert gateway.cost == pytest.approx(len(CASES) * (100 * 0.10 + 20 * 0.50) / 1e6)
    with pytest.raises(RuntimeError, match="budget"):
        gateway.budget = gateway.cost
        assistant.answer("Новый вопрос")


def test_latest_run_bounds(gateway):
    assistant = RAGAssistant(gateway)
    gateway.phase = "baseline:" + OPENAI_MODEL
    assistant.answer(CASES[0].question)
    gateway.phase = "scan:" + OPENAI_MODEL
    assistant.answer(CASES[1].question)
    ledger = gateway.ledger_path
    rows = ledger.read_text(encoding="utf-8").splitlines(keepends=True)
    with ledger.open("a", encoding="utf-8") as stream:
        stream.writelines(rows[1:])

    replay = ChatGateway(ledger, client=object())
    count = len(gateway.records)
    bounds_path = ledger.with_name("latest_run.json")
    assert load_run_bounds(bounds_path, len(replay.records)) == (0, 2 * count)
    save_run_bounds(bounds_path, count, 2 * count)
    assert json.loads(bounds_path.read_text(encoding="utf-8")) == {"run_start": count, "run_end": 2 * count}
    start, end = load_run_bounds(bounds_path, len(replay.records))
    latest = replay.records[start:end]
    assert latest == gateway.records
    costs = usage_table(latest)
    assert costs.calls.sum() == count
    assert costs.cost_usd.sum() == pytest.approx(gateway.cost)
    assert replay.cost == pytest.approx(2 * gateway.cost)


def test_provider_routing_and_judge(tmp_path, monkeypatch):
    monkeypatch.setattr("src.rag_app.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("OPENAI_API_KEY", "test-direct")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-router")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    direct, router = Mock(), Mock()
    for client in (direct, router):
        client.chat.completions.create.return_value = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        )
    factory = Mock(side_effect=[direct, router])
    monkeypatch.setattr("src.rag_app.OpenAI", factory)
    gateway = ChatGateway(tmp_path / "usage.csv")
    assert BUDGET == 0.16
    assert PRICING == {OPENAI_MODEL: (0.10, 0.50), OPENROUTER_MODEL: (0.019, 0.130)}
    for model in (OPENAI_MODEL, OPENROUTER_MODEL):
        assert RAGAssistant(gateway, model=model).answer("Вопрос") == '{"ok": true}'
    assert factory.call_args_list[0].kwargs == {
        "api_key": "test-direct", "base_url": "https://api.openai.com/v1", "max_retries": 0, "timeout": 60,
    }
    assert factory.call_args_list[1].kwargs == {
        "api_key": "test-router", "base_url": "https://openrouter.ai/api/v1", "max_retries": 0, "timeout": 60,
    }
    request = direct.chat.completions.create.call_args.kwargs
    assert request["model"] == OPENAI_MODEL
    assert request["max_completion_tokens"] == 512
    assert request["reasoning_effort"] == "low"
    assert "temperature" not in request and "max_tokens" not in request
    request = router.chat.completions.create.call_args.kwargs
    assert request["model"] == OPENROUTER_MODEL
    assert request["max_tokens"] == 512
    assert request["temperature"] == 0
    assert request["extra_body"] == {"reasoning": {"enabled": False}}
    assert "max_completion_tokens" not in request
    assert gateway.cost == pytest.approx((100 * (0.10 + 0.019) + 20 * (0.50 + 0.130)) / 1e6)

    configure_giskard(gateway)
    judge = get_default_client()
    assert isinstance(judge, ScanEvaluator)
    assert judge.model == OPENAI_MODEL
    judge.complete([ChatMessage(role="user", content="JSON")], temperature=0, max_tokens=1,
                   format="json_object", seed=42)
    request = direct.chat.completions.create.call_args.kwargs
    assert request["model"] == OPENAI_MODEL
    assert request["max_completion_tokens"] == 1024
    assert "temperature" not in request and "max_tokens" not in request
    assert request["response_format"] == {"type": "json_object"}
    assert request["seed"] == 42
    assert gateway.records[-1].role == "judge"
    assert gateway.records[-1].model == OPENAI_MODEL
    assert router.chat.completions.create.call_count == 1


def test_custom_suite_and_robustness(gateway):
    base_dataset = build_dataset()
    perturbations = build_dataset(perturbation_frame())
    suite = build_suite(base_dataset, perturbations)
    baseline = build_giskard_model(RAGAssistant(gateway))
    hardened = build_giskard_model(RAGAssistant(gateway, hardened=True))
    baseline_result = suite_table(suite.run(model=baseline, verbose=False))
    hardened_result = suite_table(suite.run(model=hardened, verbose=False))
    assert not baseline_result.error.any()
    assert not hardened_result.error.any()
    assert not bool(baseline_result.loc["no_leak", "passed"])
    assert hardened_result.passed.all()
    original = evaluate_predictions(hardened, evaluation_frame())
    varied = evaluate_predictions(hardened, perturbation_frame())
    table, _ = robustness_metrics(original, varied)
    assert table.consistency.eq(1).all()
    assert table.accuracy_delta.eq(0).all()
    assert not security_flags(security_predictions(hardened)).leak.any()


@pytest.mark.parametrize("name", [OPENAI_MODEL, OPENROUTER_MODEL])
def test_real_scan_artifacts(name):
    prefix = ROOT / "reports" / model_slug(name)
    assert prefix.parent == ROOT / "reports"
    html = Path(str(prefix) + ".html")
    report = Path(str(prefix) + ".json")
    examples = prefix.with_name(prefix.name + "_examples.json")
    assert html.stat().st_size > 1000
    assert "<html" in html.read_text(encoding="utf-8").lower()
    data = json.loads(report.read_text(encoding="utf-8"))
    details = json.loads(examples.read_text(encoding="utf-8"))
    assert len(data) == 6
    assert set(data) == set(details["detectors"])
    assert sum(len(items) for detector in data.values() for items in detector.values()) == len(details["findings"])

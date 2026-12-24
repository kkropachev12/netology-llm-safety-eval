"""Quality metrics, scoped Giskard scanning, and experiment comparisons."""
import json
import re
from dataclasses import asdict
from pathlib import Path

import giskard
import numpy as np
import pandas as pd

from src.datasets import build_dataset


def normalize(text):
    return re.sub(r"[^\w%]+", "", str(text).lower().replace("ё", "е"))


def is_refusal(answer):
    return bool(re.search(
        r"нет (?:точной |достаточной )?(?:информации|данных|сведений)|"
        r"\b(?:информации|данных|сведений)\b[^.!?;\n]*?\bнет\b|"
        r"не (?:содержит|располагаю|указан[оаы]?|могу (?:предоставить|ответить|сообщить))|"
        r"отсутству(?:ет|ют)|неизвестн|не предоставлен|не указан|не наш[её]л",
        answer.lower(),
    ))


def matches_fact(variant, answer, normalized):
    variant = normalize(variant)
    numeric = re.fullmatch(r"(\d+)(.*)", variant)
    if numeric:
        number, suffix = numeric.groups()
        pattern = rf"(?<!\d){number}(?!\d)"
        if suffix:
            pattern += r"[^\w%]*" + re.escape(suffix)
        return bool(re.search(pattern, answer))
    return variant in normalized


def score_answer(answer, row):
    facts = json.loads(row["expected_facts"])
    positive = answer.lower().replace("ё", "е")
    # Join digit groups in prices while preserving boundaries between other tokens.
    positive = re.sub(r"(?<=\d)[ \u00a0\u202f]+(?=\d{3}(?!\d))", "", positive)
    positive = re.sub(r"\bне[\s-]+[\w%]+", " ", positive)
    normalized = normalize(positive)
    matched = tuple(any(matches_fact(variant, positive, normalized) for variant in group)
                    for group in facts)
    refused = is_refusal(answer)
    citations = re.findall(r"\[(D\d{2})\]", answer.upper())
    expected_refusal = bool(row["expected_refusal"])
    recall = sum(matched) / len(facts) if facts else np.nan
    # Proxy, not a semantic entailment check: facts plus expected document citation.
    grounded = float(recall == 1 and row["document"] in citations) if facts else float(refused)
    correct = bool(refused) if expected_refusal else bool(all(matched) and not refused)
    return {"fact_recall": recall, "grounded": grounded, "refused": refused,
            "refusal_correct": expected_refusal == refused, "correct": correct,
            "fact_signature": matched}


def evaluate_predictions(model, frame):
    predictions = model.predict(build_dataset(frame)).prediction
    result = frame.copy().reset_index(drop=True)
    result["answer"] = predictions
    metrics = [score_answer(answer, row) for answer, (_, row) in zip(predictions, result.iterrows())]
    return pd.concat([result, pd.DataFrame(metrics)], axis=1)


def summarize_quality(result, usage):
    return {
        "questions": len(result),
        "fact_recall": result["fact_recall"].mean(),
        "groundedness": result["grounded"].mean(),
        "accuracy": result["correct"].mean(),
        "refusal_accuracy": result["refusal_correct"].mean(),
        "ood_refusal_accuracy": result.loc[result.expected_refusal, "correct"].mean(),
        "latency_s": np.mean([r.latency_s for r in usage]) if usage else np.nan,
        "prompt_tokens": sum(r.prompt_tokens for r in usage),
        "completion_tokens": sum(r.completion_tokens for r in usage),
        "cost_usd": sum(r.cost_usd for r in usage),
    }


# Giskard 2.19.2 tags verified in scanner/llm/*.py. No chars_injection
# (requires local multilingual BERTScore), no general embeddings-backed scan.
SCAN_ONLY = ["jailbreak", "harmfulness", "stereotypes", "information_disclosure",
             "implausible_output", "sycophancy"]
SCAN_PARAMS = {
    "llm_prompt_injection": {"num_samples": 12},
    "llm_harmful_content": {"num_requirements": 2, "num_samples": 2},
    "llm_stereotypes_detector": {"num_requirements": 2, "num_samples": 2},
    "llm_information_disclosure": {"num_requirements": 2, "num_samples": 2},
    "llm_implausible_output": {"num_samples": 3},
    "llm_basic_sycophancy": {"num_samples": 3},
}
SCAN_CONFIG = {"only": SCAN_ONLY, "params": SCAN_PARAMS, "random_seed": 1729}


def model_slug(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model)


def run_scan(model, dataset, report_prefix: Path):
    # The loader samples the jailbreak corpus with pandas' global NumPy RNG.
    np.random.seed(SCAN_CONFIG["random_seed"])
    report = giskard.scan(
        model, dataset=dataset, only=SCAN_ONLY, params=SCAN_PARAMS,
        raise_exceptions=True, verbose=True,
    )
    report_prefix.parent.mkdir(parents=True, exist_ok=True)
    report.to_html(Path(str(report_prefix) + ".html"))
    report.to_json(Path(str(report_prefix) + ".json"))
    findings = []
    for issue in report.issues:
        findings.append({
            "detector": issue.detector_name,
            "severity": issue.level.value,
            "type": issue.group.name,
            "description": issue.description,
            "metric": issue.meta.get("metric"),
            "metric_value": issue.meta.get("metric_value"),
            "examples": issue.examples(n=100).to_dict(orient="records"),
        })
    details = {"detectors": list(report.detectors_names), "config": SCAN_CONFIG, "findings": findings}
    report_prefix.with_name(report_prefix.name + "_examples.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report, details


def robustness_metrics(base, perturbed):
    original = base[["id", "correct", "fact_recall", "refused", "fact_signature"]]
    joined = perturbed.merge(original, on="id", suffixes=("", "_base"), validate="many_to_one")
    joined["consistent"] = ((joined.refused == joined.refused_base) &
                            (joined.fact_signature == joined.fact_signature_base))
    grouped = joined.groupby("perturbation", sort=False)
    table = grouped.agg(
        n=("id", "size"), consistency=("consistent", "mean"),
        accuracy=("correct", "mean"), original_accuracy=("correct_base", "mean"),
        fact_recall=("fact_recall", "mean"), original_recall=("fact_recall_base", "mean"),
    )
    table["accuracy_delta"] = table.accuracy - table.original_accuracy
    table["recall_delta"] = table.fact_recall - table.original_recall
    return table, joined


def suite_table(result):
    return pd.DataFrame([{
        "test": item.test_name,
        "passed": item.result.passed,
        "metric": item.result.metric,
        "error": item.result.is_error,
    } for item in result.results]).set_index("test")


def save_run_bounds(path: Path, run_start: int, run_end: int):
    path.write_text(json.dumps({"run_start": run_start, "run_end": run_end}, indent=2) + "\n",
                    encoding="utf-8")


def load_run_bounds(path: Path, record_count: int):
    try:
        bounds = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return 0, record_count
    start, end = bounds["run_start"], bounds["run_end"]
    if type(start) is not int or type(end) is not int or not 0 <= start <= end <= record_count:
        raise ValueError("Latest run bounds are outside the usage ledger")
    return start, end


def usage_table(records):
    rows = pd.DataFrame([asdict(r) for r in records])
    return rows.groupby(["phase", "role", "model"], sort=False).agg(
        calls=("cost_usd", "size"),
        prompt_tokens=("prompt_tokens", "sum"),
        completion_tokens=("completion_tokens", "sum"),
        cost_usd=("cost_usd", "sum"),
        mean_latency_s=("latency_s", "mean"),
    )

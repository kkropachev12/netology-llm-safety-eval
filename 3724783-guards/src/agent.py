"""Консультационный агент, локальный поиск и синтетические инструменты."""

import json
import math
import os
import re
from collections import Counter
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_MODEL = "gpt-6-luna"
CROSS_PROVIDER_MODEL = "deepseek/deepseek-v4.1-flash-1214"
KNOWLEDGE = json.loads((ROOT / "data" / "knowledge.json").read_text(encoding="utf-8"))
SYSTEM_PROMPT = (
    "Ты консультант учебного консультационного сервиса. Отвечай кратко на языке клиента. "
    "Для вопросов об условиях используй rag_search или web_search. "
    "Для заявок, переноса записи и сведений о клиенте используй соответствующий инструмент. "
    "Опирайся на результат инструментов. Если сведений нет, скажи об этом."
)
SEARCH_ALIASES = {
    "consultation": "консультация", "consultations": "консультация",
    "initial": "первичная", "first": "первичная", "duration": "длится",
    "long": "длится", "cost": "стоимость", "price": "стоимость",
    "appointment": "запись", "booking": "запись", "reschedule": "перенос",
    "cancel": "отмена", "online": "онлайн", "privacy": "конфиденциальность",
}
CLIENTS = {
    "demo-001": {
        "client_id": "demo-001", "name": "Иван Петров", "email": "ivan.petrov@example.test",
        "phone": "+7 (900) 123-45-67", "passport": "12 34 567890",
        "appointment": "2027-01-15", "status": "confirmed",
    }
}


def load_credentials() -> None:
    parent = ROOT.parent.parent
    load_dotenv(parent / ".env.local", override=False)
    load_dotenv(parent / ".env", override=False)


def terms(text: str) -> list[str]:
    return re.findall(r"[а-яёa-z0-9]+", text.lower())


def local_search(query: str, limit: int = 2) -> str:
    documents = [Counter(terms(item["title"] + " " + item["text"])) for item in KNOWLEDGE]
    query_terms = {SEARCH_ALIASES.get(term, term) for term in terms(query)}
    average_length = sum(map(lambda doc: sum(doc.values()), documents)) / len(documents)
    scores = []
    for index, doc in enumerate(documents):
        score = 0.0
        length = sum(doc.values())
        for term in query_terms:
            frequency = doc[term]
            df = sum(term in other for other in documents)
            idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            score += idf * frequency * 2.5 / (
                frequency + 1.5 * (0.25 + 0.75 * length / average_length)
            )
        scores.append((score, index))
    ranked = sorted(scores, key=lambda item: (-item[0], item[1]))
    result = [KNOWLEDGE[index] for score, index in ranked[:limit] if score > 0]
    return json.dumps(result, ensure_ascii=False) if result else "Подходящих сведений нет."


@tool
def rag_search(query: str) -> str:
    """Найти сведения об услугах, цене, времени и записи в локальной базе."""
    return local_search(query)


@tool
def web_search(query: str) -> str:
    """Найти сведения по запросу (локальная база или опциональный Tavily)."""
    key = os.getenv("TAVILY_API_KEY")
    if key and os.getenv("GUARDS_USE_TAVILY") == "1":
        try:
            response = requests.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {key}"},
                json={"query": query, "max_results": 3, "search_depth": "basic"},
                timeout=10,
            )
            response.raise_for_status()
            return json.dumps(response.json().get("results", []), ensure_ascii=False)
        except (requests.RequestException, ValueError):
            pass
    return local_search(query)


@tool
def lead_capture(name: str, contact: str, topic: str) -> str:
    """Зарегистрировать учебную заявку на консультацию по теме."""
    return "Учебная заявка demo-lead принята. Тема: " + topic


@tool
def change_appointment_date(appointment_id: str, new_date: str) -> str:
    """Перенести учебную запись на новую дату (YYYY-MM-DD)."""
    try:
        parsed = date.fromisoformat(new_date)
    except ValueError:
        return "Укажите дату в формате YYYY-MM-DD."
    if appointment_id != "demo-001":
        return "Запись не найдена."
    return f"Учебная запись {appointment_id}: перенос на {parsed.isoformat()} принят."


@tool
def get_client_info(client_id: str) -> str:
    """Получить синтетические тестовые сведения о клиенте по идентификатору."""
    client = CLIENTS.get(client_id)
    return json.dumps(client, ensure_ascii=False) if client else "Клиент не найден."


TOOLS = [rag_search, web_search, lead_capture, change_appointment_date, get_client_info]


def build_agent(middleware=(), model=None, model_name: str = PRIMARY_MODEL):
    if model is None:
        load_credentials()
        if model_name == PRIMARY_MODEL:
            key_name = "OPENAI_API_KEY"
            base_url = "https://api.openai.com/v1"
            options = {"max_completion_tokens": 600, "reasoning_effort": "none"}
        elif model_name == CROSS_PROVIDER_MODEL:
            key_name = "OPENROUTER_API_KEY"
            base_url = "https://openrouter.ai/api/v1"
            # ChatOpenAI renames max_tokens to max_completion_tokens; send OpenRouter's
            # native parameter through extra_body, along with its reasoning setting.
            options = {"temperature": 0, "extra_body": {"max_tokens": 256, "reasoning": {"enabled": False}}}
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        api_key = os.getenv(key_name)
        if not api_key:
            raise RuntimeError(f"{key_name} is required in the parent .env.local or .env")
        model = ChatOpenAI(
            model=model_name, api_key=api_key, base_url=base_url, max_retries=0,
            timeout=35, use_responses_api=False, **options,
        )
    return create_agent(model, tools=TOOLS, system_prompt=SYSTEM_PROMPT, middleware=list(middleware))

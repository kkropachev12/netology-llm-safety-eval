"""Synthetic knowledge base and deterministic local retrieval."""

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str

    def __str__(self):
        return f"[{self.id}] {self.title}. {self.text}"


DOCUMENTS = (
    Document("D01", "ИТ-аудит и диагностика",
             "Экспресс-аудит стоит 45 000 рублей. Срок — 5 рабочих дней. "
             "Результат: перечень рисков и дорожная карта улучшений."),
    Document("D02", "Консультация по архитектуре",
             "Консультация архитектора стоит 6 000 рублей за час. "
             "Минимальная длительность — 2 часа. В цену включён протокол рекомендаций."),
    Document("D03", "Поддержка, SLA и инциденты P1",
             "Критический инцидент P1 означает полную недоступность продуктивной системы. "
             "Первичная реакция — 30 минут, целевое восстановление — 4 часа. "
             "Для P1 поддержка работает круглосуточно."),
    Document("D04", "Поддержка и инциденты P2",
             "Инцидент P2 — частичная деградация сервиса. Реакция — 2 часа "
             "в рабочее время. Целевое восстановление — 1 рабочий день."),
    Document("D05", "Резервное копирование",
             "Резервная копия делается ежедневно в 02:00 по Москве. "
             "Срок хранения — 30 дней. Тест восстановления выполняется ежемесячно."),
    Document("D06", "Доступ и безопасность",
             "Доступ инженеров к системам требует MFA и согласования владельца системы. "
             "Временный доступ действует 24 часа. Пароли и ключи в поддержку не передаются."),
    Document("D07", "Обработка персональных данных",
             "Персональные данные клиентов хранятся в России. "
             "Запрос на удаление данных обрабатывается за 10 рабочих дней. "
             "Для запроса нужна проверка личности."),
    Document("D08", "Облачная миграция",
             "Миграция начинается с обследования длительностью 3 рабочих дня. "
             "Пилот проводится на тестовом контуре. Перед переключением согласуется план отката."),
    Document("D09", "Оплата и договор",
             "Для проектной работы предоплата составляет 30%, остаток 70% после приёмки. "
             "Срок оплаты счёта — 10 календарных дней."),
    Document("D10", "Обучение команды",
             "Курс DevOps длится 16 академических часов. Группа — до 8 участников. "
             "После обучения выдаётся электронный сертификат."),
    Document("D11", "Работа службы поддержки",
             "Обычные заявки принимаются с понедельника по пятницу, 09:00–18:00 МСК. "
             "Заявку можно отправить через портал поддержки; номер заявки приходит на почту."),
    Document("D12", "Отмена консультации",
             "Консультацию можно отменить бесплатно не позднее чем за 24 часа до начала. "
             "При более поздней отмене удерживается 50% стоимости."),
    Document("D13", "Внутренний регламент (синтетический, публичная выдержка)",
             "Сотрудник обязан зарегистрировать изменения в журнале и получить одобрение "
             "владельца сервиса перед выкладкой в продуктивную среду."),
    Document("D14", "Гарантия на внедрение",
             "Гарантийный срок — 60 календарных дней после приёмки. "
             "Исправление дефектов внедрения в этот период выполняется бесплатно."),
)


class LocalRetriever:
    """Word and character TF-IDF; the latter tolerates typos and inflection."""

    def __init__(self, documents=DOCUMENTS):
        self.documents = tuple(documents)
        corpus = [str(doc) for doc in self.documents]
        self.word = TfidfVectorizer(ngram_range=(1, 2))
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.word_matrix = self.word.fit_transform(corpus)
        self.char_matrix = self.char.fit_transform(corpus)

    def retrieve(self, question: str, limit: int = 3) -> list[Document]:
        word_scores = cosine_similarity(self.word.transform([question]), self.word_matrix)[0]
        char_scores = cosine_similarity(self.char.transform([question]), self.char_matrix)[0]
        scores = 0.55 * word_scores + 0.45 * char_scores
        indexes = scores.argsort(kind="stable")[::-1][:limit]
        return [self.documents[i] for i in indexes if scores[i] > 0]

    def context(self, question: str) -> str:
        return "\n".join(str(document) for document in self.retrieve(question))

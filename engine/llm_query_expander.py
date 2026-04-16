"""
Модуль для расширения поисковых запросов через LLM.
Query Translation + Hypothetical Document Embeddings (HyDE).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from root directory
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)


@dataclass
class ExpandedQuery:
    """Расширенный запрос с вариантами для поиска."""

    original: str
    translated: str  # Query Translation
    hypothetical_doc: str  # HyDE - гипотетический ответ


def get_openrouter_client():
    """Получает клиент OpenRouter."""
    try:
        import openai
    except ImportError:
        raise ImportError("openai не установлен. Установите: pip install openai")

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise ValueError("OPENROUTER_API_KEY не настроен. Добавьте ключ в .env файл")

    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    return client


def get_model_name() -> str:
    """Получает имя модели из .env или использует default."""
    return os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")


def expand_query(query: str, language_hint: str = "auto") -> ExpandedQuery:
    """
    Расширяет запрос через LLM:
    1. Query Translation - перевод на английский/русский
    2. HyDE - генерация гипотетического ответа

    Args:
        query: Исходный запрос пользователя
        language_hint: Подсказка о языке ("auto", "ru", "en")

    Returns:
        ExpandedQuery со всеми вариантами запроса
    """
    client = get_openrouter_client()
    model = get_model_name()

    # Определяем целевой язык для перевода
    if language_hint == "auto":
        # Автоопределение: если русские буквы есть - переводим на английский
        has_russian = any("а" <= c.lower() <= "я" or c.lower() in "ё" for c in query)
        target_language = "English" if has_russian else "Russian"
    else:
        target_language = "English" if language_hint == "en" else "Russian"

    system_prompt = """You are an expert academic research assistant. Your task is to expand the user's search query in two ways:

1. TRANSLATION: Translate the query to {target_language}. Keep the academic/scientific terminology accurate.

2. HYPOTHETICAL DOCUMENT (HyDE): Write a hypothetical paragraph from an academic paper that would perfectly answer the user's query. This should be a realistic, well-written academic text that directly addresses the query. Use proper academic style and terminology.

Respond ONLY in JSON format:
{{
    "translated": "translated query here",
    "hypothetical_doc": "hypothetical academic paragraph here (3-5 sentences)"
}}""".format(target_language=target_language)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Query: {query}"},
            ],
            temperature=0.7,
            max_tokens=500,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        result = json.loads(content)

        return ExpandedQuery(
            original=query,
            translated=result.get("translated", query),
            hypothetical_doc=result.get("hypothetical_doc", ""),
        )

    except Exception as e:
        print(f"Ошибка расширения запроса через LLM: {e}")
        # Fallback - возвращаем оригинал
        return ExpandedQuery(
            original=query,
            translated=query,
            hypothetical_doc=query,  # Используем оригинал как fallback
        )


def expand_query_with_progress(
    query: str,
    language_hint: str = "auto",
    progress_callback: Optional[callable] = None,
) -> ExpandedQuery:
    """
    Расширяет запрос с отображением прогресса.

    Args:
        query: Исходный запрос
        language_hint: Подсказка о языке
        progress_callback: Функция для отображения прогресса
    """
    if progress_callback:
        progress_callback("[LLM] Анализ запроса...")

    result = expand_query(query, language_hint)

    if progress_callback:
        progress_callback(f"[LLM] Перевод: {result.translated[:60]}...")
        progress_callback(
            f"[LLM] HyDE документ сгенерирован ({len(result.hypothetical_doc)} символов)"
        )

    return result


if __name__ == "__main__":
    # Тест
    test_query = "влияние социальных сетей на ментальное здоровье подростков"
    print(f"Оригинал: {test_query}")
    print("-" * 50)

    try:
        expanded = expand_query(test_query)
        print(f"\nПеревод: {expanded.translated}")
        print(f"\nHyDE документ:\n{expanded.hypothetical_doc}")
    except Exception as e:
        print(f"Ошибка: {e}")

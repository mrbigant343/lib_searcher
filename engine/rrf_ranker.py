"""
Модуль для Reciprocal Rank Fusion (RRF).
Объединение результатов из нескольких списков ранжирования.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


DEFAULT_RRF_K = 60  # Константа сглаживания по умолчанию


@dataclass
class RRFDocument:
    """Документ с RRF-рейтингом."""

    doc_id: str  # Уникальный ID документа
    source_id: int
    chunk_index: int
    text: str
    page_number: int
    scores: dict[str, float] = field(
        default_factory=dict
    )  # Сырые скоры по каждому запросу
    rrf_score: float = 0.0


def reciprocal_rank_fusion(
    results_lists: list[list[dict[str, Any]]],
    query_names: list[str],
    k: int = DEFAULT_RRF_K,
) -> list[RRFDocument]:
    """
    Объединяет несколько списков результатов с помощью RRF.

    Формула: RRF(d) = Σ(1 / (k + rank_q(d)))
    где k - константа сглаживания, rank_q(d) - позиция документа d в списке q

    Args:
        results_lists: Список списков результатов от разных запросов
        query_names: Имена запросов (для логирования)
        k: Константа сглаживания (обычно 60)

    Returns:
        Список RRFDocument, отсортированный по RRF-рейтингу
    """
    # Собираем все документы и их позиции из всех списков
    doc_map: dict[str, RRFDocument] = {}

    for query_idx, (results, query_name) in enumerate(zip(results_lists, query_names)):
        for rank, result in enumerate(results, start=1):  # rank начинается с 1
            # Создаем уникальный ID документа
            doc_id = f"{result['source_id']}_{result['chunk_index']}"

            if doc_id not in doc_map:
                doc_map[doc_id] = RRFDocument(
                    doc_id=doc_id,
                    source_id=result["source_id"],
                    chunk_index=result["chunk_index"],
                    text=result["text"],
                    page_number=result["page_number"],
                    scores={},
                    rrf_score=0.0,
                )

            # Добавляем RRF-вклад: 1 / (k + rank)
            rrf_contribution = 1.0 / (k + rank)
            doc_map[doc_id].rrf_score += rrf_contribution

            # Сохраняем сырой скор для информации
            doc_map[doc_id].scores[query_name] = result.get("score", 0.0)

    # Сортируем по RRF-рейтингу (убывание)
    ranked_docs = sorted(doc_map.values(), key=lambda d: d.rrf_score, reverse=True)

    return ranked_docs


def fuse_results(
    original_results: list[dict[str, Any]],
    translated_results: list[dict[str, Any]],
    hyde_results: list[dict[str, Any]],
    top_k: int = 5,
    k_constant: int = DEFAULT_RRF_K,
) -> list[RRFDocument]:
    """
    Упрощенная функция для объединения результатов 3 запросов.

    Args:
        original_results: Результаты по оригинальному запросу
        translated_results: Результаты по переведенному запросу
        hyde_results: Результаты по гипотетическому документу
        top_k: Сколько результатов вернуть
        k_constant: Константа сглаживания RRF

    Returns:
        Топ-K документов по RRF-рейтингу
    """
    all_results = [original_results, translated_results, hyde_results]
    query_names = ["original", "translated", "hyde"]

    fused = reciprocal_rank_fusion(all_results, query_names, k=k_constant)

    return fused[:top_k]


def format_rrf_result(doc: RRFDocument, index: int = 0) -> str:
    """Форматирует RRF-результат для вывода."""
    prefix = f"{index}. " if index > 0 else ""
    lines = [
        f"{prefix}[RRF Score: {doc.rrf_score:.4f}]",
        f"   Source ID: {doc.source_id}, Chunk: {doc.chunk_index}",
        f"   Page: {doc.page_number}",
        f"   Original scores: {', '.join(f'{k}={v:.3f}' for k, v in doc.scores.items())}",
        f"   Text: {doc.text[:200]}...",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    # Тест RRF
    print("Тест Reciprocal Rank Fusion")
    print("=" * 50)

    # Симулируем результаты от 3 запросов
    original = [
        {
            "source_id": 1,
            "chunk_index": 0,
            "text": "Doc A",
            "page_number": 1,
            "score": 0.9,
        },
        {
            "source_id": 2,
            "chunk_index": 1,
            "text": "Doc B",
            "page_number": 2,
            "score": 0.8,
        },
        {
            "source_id": 3,
            "chunk_index": 0,
            "text": "Doc C",
            "page_number": 1,
            "score": 0.7,
        },
    ]

    translated = [
        {
            "source_id": 2,
            "chunk_index": 1,
            "text": "Doc B",
            "page_number": 2,
            "score": 0.95,
        },
        {
            "source_id": 1,
            "chunk_index": 0,
            "text": "Doc A",
            "page_number": 1,
            "score": 0.85,
        },
        {
            "source_id": 4,
            "chunk_index": 2,
            "text": "Doc D",
            "page_number": 3,
            "score": 0.75,
        },
    ]

    hyde = [
        {
            "source_id": 1,
            "chunk_index": 0,
            "text": "Doc A",
            "page_number": 1,
            "score": 0.92,
        },
        {
            "source_id": 3,
            "chunk_index": 0,
            "text": "Doc C",
            "page_number": 1,
            "score": 0.88,
        },
        {
            "source_id": 2,
            "chunk_index": 1,
            "text": "Doc B",
            "page_number": 2,
            "score": 0.82,
        },
    ]

    fused = fuse_results(original, translated, hyde, top_k=5)

    print(f"\nРезультаты после RRF:")
    for i, doc in enumerate(fused, 1):
        print(f"\n{format_rrf_result(doc, i)}")
        print("-" * 40)

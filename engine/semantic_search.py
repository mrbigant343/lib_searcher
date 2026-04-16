"""
Модуль для семантического поиска по векторной базе данных.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

from engine.vector_store import (
    DocumentVectorizer,
    VectorEmbedder,
    VectorStore,
    init_vector_store,
)
from engine.llm_query_expander import expand_query_with_progress, ExpandedQuery
from engine.rrf_ranker import fuse_results, RRFDocument, format_rrf_result

if TYPE_CHECKING:
    from engine.create_bd import LiteratureDB


@dataclass
class SearchResult:
    """Результат семантического поиска."""

    chunk_text: str
    page_number: int
    score: float
    source_id: int
    chunk_index: int

    # Метаданные из SQL БД
    title: str = ""
    authors: str = ""
    year: int = 0
    source: str = ""
    doi: str = ""

    def format_citation(self) -> str:
        """Форматирует цитирование для результата."""
        citation = f"{self.authors} ({self.year}) {self.title}"
        if self.source:
            citation += f" // {self.source}"
        if self.doi:
            citation += f" [DOI: {self.doi}]"
        return citation

    def format_output(self, index: int = 0, show_rrf: bool = False) -> str:
        """Форматирует вывод результата."""
        prefix = f"{index}. " if index > 0 else ""
        if show_rrf:
            score_label = "RRF Score"
        else:
            score_label = "Релевантность"
        lines = [
            f"{prefix}[{score_label}: {self.score:.4f}]",
            f"   Цитата: {self.format_citation()}",
            f"   Страница: {self.page_number}",
            f"   Текст: {self.chunk_text[:300]}...",
        ]
        return "\n".join(lines)


class SemanticSearchEngine:
    """Движок семантического поиска."""

    def __init__(self):
        self.vectorizer: Optional[DocumentVectorizer] = None
        self.store: Optional[VectorStore] = None
        self.embedder: Optional[VectorEmbedder] = None
        self._initialized = False

    def initialize(self, clear: bool = False) -> None:
        """Инициализирует движок поиска."""
        if clear:
            self.vectorizer = init_vector_store(clear=True)
        else:
            self.vectorizer = DocumentVectorizer()
            self.vectorizer.store.connect()
            # Проверяем существование коллекции
            collections = self.vectorizer.store.client.get_collections()
            collection_names = [c.name for c in collections.collections]
            if self.vectorizer.store.collection_name not in collection_names:
                # Создаем коллекцию если её нет
                self.vectorizer.embedder = VectorEmbedder()
                vector_size = (
                    self.vectorizer.embedder.model.get_sentence_embedding_dimension()
                )
                self.vectorizer.store.create_collection(vector_size=vector_size)

        self.store = self.vectorizer.store
        if not self.vectorizer.embedder:
            self.vectorizer.embedder = VectorEmbedder()
        self.embedder = self.vectorizer.embedder
        self._initialized = True
        print("Движок семантического поиска инициализирован")

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_id: Optional[int] = None,
        get_metadata: bool = True,
        use_advanced: bool = True,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> list[SearchResult]:
        """
        Выполняет семантический поиск.

        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            source_id: Фильтр по ID источника
            get_metadata: Получать метаданные из SQL
            use_advanced: Использовать LLM+RRF (Query Translation + HyDE + RRF)
            progress_callback: Функция для отображения прогресса
        """
        if not self._initialized:
            raise RuntimeError("Движок не инициализирован. Вызовите initialize()")

        if use_advanced:
            return self._advanced_search(
                query, top_k, source_id, get_metadata, progress_callback
            )
        else:
            return self._simple_search(query, top_k, source_id, get_metadata)

    def _simple_search(
        self,
        query: str,
        top_k: int,
        source_id: Optional[int],
        get_metadata: bool,
    ) -> list[SearchResult]:
        """Простой поиск по одному запросу."""
        print(f"Векторизация запроса: '{query[:50]}...'")
        query_vector = self.embedder.embed([query])[0]

        results = self.store.search(
            query_vector=query_vector,
            top_k=top_k,
            source_id=source_id,
        )

        return self._results_to_search_results(results, get_metadata)

    def _advanced_search(
        self,
        query: str,
        top_k: int,
        source_id: Optional[int],
        get_metadata: bool,
        progress_callback: Optional[callable],
    ) -> list[SearchResult]:
        """
        Расширенный поиск с Query Translation + HyDE + RRF.
        """

        def _progress(msg: str):
            if progress_callback:
                progress_callback(msg)
            print(msg)

        # Шаг 1: Расширяем запрос через LLM
        _progress("\n[1/5] Расширение запроса через LLM...")
        try:
            expanded = expand_query_with_progress(query, progress_callback=_progress)
            _progress(f"   Перевод: {expanded.translated[:60]}...")
            _progress(f"   HyDE: {expanded.hypothetical_doc[:60]}...")
        except Exception as e:
            _progress(f"   Ошибка LLM: {e}. Используем обычный поиск.")
            return self._simple_search(query, top_k, source_id, get_metadata)

        # Шаг 2: Векторизуем все 3 запроса
        _progress("\n[2/5] Векторизация запросов...")
        queries = [expanded.original, expanded.translated, expanded.hypothetical_doc]
        query_names = ["оригинал", "перевод", "HyDE"]

        all_vectors = []
        for i, (q, name) in enumerate(zip(queries, query_names)):
            _progress(f"   [{i + 1}/3] {name}...")
            vectors = self.embedder.embed([q])
            all_vectors.append(vectors[0])

        # Шаг 3: Поиск по каждому вектору
        _progress("\n[3/5] Поиск по каждому запросу...")
        all_results = []
        for i, (vector, name) in enumerate(zip(all_vectors, query_names)):
            _progress(f"   [{i + 1}/3] Поиск по '{name}'...")
            results = self.store.search(
                query_vector=vector,
                top_k=top_k * 2,  # Берем больше для RRF
                source_id=source_id,
            )
            _progress(f"      Найдено: {len(results)} результатов")
            all_results.append(results)

        # Шаг 4: RRF - объединение результатов
        _progress("\n[4/5] Объединение результатов (RRF)...")
        fused_docs = fuse_results(
            all_results[0],  # original
            all_results[1],  # translated
            all_results[2],  # hyde
            top_k=top_k,
        )
        _progress(f"   Топ-{len(fused_docs)} после RRF")

        # Шаг 5: Конвертация в SearchResult с метаданными
        _progress("\n[5/5] Получение метаданных...")
        search_results = []
        for doc in fused_docs:
            result = SearchResult(
                chunk_text=doc.text,
                page_number=doc.page_number,
                score=doc.rrf_score,  # Используем RRF score
                source_id=doc.source_id,
                chunk_index=doc.chunk_index,
            )

            if get_metadata:
                self._enrich_with_metadata(result)

            search_results.append(result)

        return search_results

    def _results_to_search_results(
        self,
        results: list[dict],
        get_metadata: bool,
    ) -> list[SearchResult]:
        """Конвертирует сырые результаты в SearchResult."""
        search_results = []
        for r in results:
            result = SearchResult(
                chunk_text=r["text"],
                page_number=r["page_number"],
                score=r["score"],
                source_id=r["source_id"],
                chunk_index=r["chunk_index"],
            )
            if get_metadata:
                self._enrich_with_metadata(result)
            search_results.append(result)
        return search_results

    def _enrich_with_metadata(self, result: SearchResult) -> None:
        """Обогащает результат метаданными из SQL БД."""
        try:
            from engine.create_bd import Session, LiteratureDB

            with Session() as session:
                db_entry = (
                    session.query(LiteratureDB).filter_by(id=result.source_id).first()
                )
                if db_entry:
                    result.title = db_entry.title
                    result.year = db_entry.year
                    result.source = db_entry.source
                    result.doi = db_entry.doi or ""

                    # Форматируем авторов
                    try:
                        authors_data = json.loads(db_entry.authors)
                        authors_list = []
                        for a in authors_data:
                            name = f"{a.get('last_name', '')} {a.get('first_name', '')[0]}."
                            authors_list.append(name)
                        result.authors = ", ".join(authors_list)
                    except:
                        result.authors = "(неизвестно)"
        except Exception as e:
            print(f"Ошибка получения метаданных: {e}")
            result.authors = "(неизвестно)"

    def add_document(self, md_path: Any, source_id: int) -> int:
        """Добавляет документ в векторное хранилище."""
        if not self._initialized:
            raise RuntimeError("Движок не инициализирован. Вызовите initialize()")

        from pathlib import Path

        return self.vectorizer.process_document(Path(md_path), source_id)

    def get_stats(self) -> dict[str, Any]:
        """Возвращает статистику хранилища."""
        if not self._initialized:
            return {"status": "not_initialized"}

        return {
            "status": "initialized",
            "total_chunks": self.store.count_points(),
            "device": self.embedder.device if self.embedder else "unknown",
        }


# Глобальный экземпляр для использования в приложении
_search_engine: Optional[SemanticSearchEngine] = None


def get_search_engine() -> SemanticSearchEngine:
    """Возвращает инициализированный движок поиска."""
    global _search_engine
    if _search_engine is None:
        _search_engine = SemanticSearchEngine()
        _search_engine.initialize()
    return _search_engine


def perform_search(
    query: str,
    top_k: int = 5,
    source_id: Optional[int] = None,
) -> list[SearchResult]:
    """Упрощенная функция для семантического поиска."""
    engine = get_search_engine()
    return engine.search(query, top_k=top_k, source_id=source_id)


def interactive_search() -> None:
    """Интерактивный режим семантического поиска."""
    print("\n" + "=" * 50)
    print("СЕМАНТИЧЕСКИЙ ПОИСК (LLM + RRF)")
    print("=" * 50)

    engine = get_search_engine()
    stats = engine.get_stats()
    print(f"\nСтатистика хранилища:")
    print(f"  Всего чанков: {stats.get('total_chunks', 0)}")
    print(f"  Устройство: {stats.get('device', 'unknown')}")
    print("\nРежимы поиска:")
    print("  1. Обычный (быстрый)")
    print("  2. Расширенный (LLM + RRF - медленнее, но качественнее)")

    while True:
        print("\n" + "-" * 40)
        query = input("\nВведите поисковый запрос (или 'q' для выхода): ").strip()

        if query.lower() in ("q", "quit", "exit", "0"):
            break

        if not query:
            continue

        mode = input("Режим (1/2) [2]: ").strip() or "2"
        use_advanced = mode == "2"

        try:
            if use_advanced:
                print("\n[Расширенный поиск с LLM + RRF...]")
            results = engine.search(query, top_k=5, use_advanced=use_advanced)

            if not results:
                print("\nРезультаты не найдены")
                continue

            print(f"\nНайдено результатов: {len(results)}")
            print("=" * 50)

            for i, result in enumerate(results, 1):
                print(result.format_output(i, show_rrf=use_advanced))
                print("-" * 40)

        except Exception as e:
            print(f"\nОшибка поиска: {e}")
            import traceback

            traceback.print_exc()

    print("\nВыход из семантического поиска")


if __name__ == "__main__":
    interactive_search()

"""
Модуль для векторного хранилища.
Семантическое разбиение, векторизация и хранение в Qdrant.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

# Force CUDA if available
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from chonkie import SemanticChunker
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer

if TYPE_CHECKING:
    from engine.create_bd import LiteratureDB

BASE_DIR = Path(__file__).parent.parent  # Go up from engine/ to root
QDRANT_PATH = BASE_DIR / "qdrant_data"
COLLECTION_NAME = "literature_chunks"

DEFAULT_CHUNKER_CONFIG = {
    "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2",
    "threshold": 0.75,
    "chunk_size": 512,
    "similarity_window": 3,
    "skip_window": 1,
}

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"


def get_cuda_device() -> str:
    """Проверяет доступность CUDA и возвращает устройство."""
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    else:
        print(
            "ВНИМАНИЕ: CUDA недоступна, используется CPU. "
            "Для решения проблем с CUDA установите соответствующую версию PyTorch."
        )
        return "cpu"


@dataclass
class TextChunk:
    """Чанк текста с метаданными."""

    text: str
    page_number: int
    chunk_index: int


@dataclass
class VectorChunk:
    """Чанк с вектором для хранения в Qdrant."""

    id: str
    text: str
    vector: list[float]
    page_number: int
    source_id: int
    chunk_index: int


class DocumentChunker:
    """Семантическое разбиение документа на чанки."""

    def __init__(self, config: Optional[dict[str, Any]] = None):
        config = config or DEFAULT_CHUNKER_CONFIG
        self.chunker = SemanticChunker(**config)

    def chunk_text(self, text: str, source_id: int) -> list[TextChunk]:
        """Разбивает текст на семантические чанки с сохранением номера страницы."""
        # Сначала разбиваем на страницы
        pages = text.split("\n\n--- Page Break ---\n\n")

        all_chunks = []
        chunk_index = 0

        for page_num, page_text in enumerate(pages, 1):
            if not page_text.strip():
                continue

            # Разбиваем страницу на чанки
            chunks = self.chunker.chunk(page_text)

            for chunk in chunks:
                all_chunks.append(
                    TextChunk(
                        text=chunk.text,
                        page_number=page_num,
                        chunk_index=chunk_index,
                    )
                )
                chunk_index += 1

        return all_chunks


class VectorEmbedder:
    """Векторизация текста с использованием BAAI/bge-m3."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.device = get_cuda_device()
        print(f"Загрузка модели эмбеддингов {model_name} на {self.device}...")
        self.model = SentenceTransformer(model_name, device=self.device)
        print(
            f"Модель загружена. Размерность: {self.model.get_sentence_embedding_dimension()}"
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Векторизует список текстов."""
        embeddings = self.model.encode(
            texts,
            convert_to_tensor=False,
            show_progress_bar=len(texts) > 10,
        )
        return (
            embeddings.tolist() if hasattr(embeddings, "tolist") else list(embeddings)
        )


class VectorStore:
    """Векторное хранилище на основе Qdrant."""

    def __init__(self, storage_path: Path = QDRANT_PATH):
        self.storage_path = Path(storage_path)
        self.client: Optional[QdrantClient] = None
        self.collection_name = COLLECTION_NAME
        self._initialized = False

    def connect(self) -> None:
        """Подключается к Qdrant (локальное хранилище)."""
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.storage_path))
        self._initialized = True
        print(f"Подключено к Qdrant: {self.storage_path}")

    def create_collection(self, vector_size: int = 1024) -> None:
        """Создает коллекцию для хранения векторов."""
        if not self.client:
            raise RuntimeError("Сначала подключитесь к Qdrant")

        # Проверяем существование коллекции
        collections = self.client.get_collections()
        collection_names = [c.name for c in collections.collections]

        if self.collection_name in collection_names:
            print(f"Коллекция '{self.collection_name}' существует, удаляем...")
            self.client.delete_collection(self.collection_name)

        # Создаем новую коллекцию
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
        print(
            f"Создана коллекция '{self.collection_name}' с размерностью {vector_size}"
        )

    def add_chunks(self, chunks: list[VectorChunk]) -> None:
        """Добавляет векторные чанки в хранилище."""
        import uuid

        if not self.client:
            raise RuntimeError("Сначала подключитесь к Qdrant")

        points = []
        for chunk in chunks:
            # Генерируем UUID из строки ID
            point_id = uuid.uuid5(uuid.NAMESPACE_DNS, chunk.id)
            points.append(
                models.PointStruct(
                    id=str(point_id),
                    vector=chunk.vector,
                    payload={
                        "text": chunk.text,
                        "page_number": chunk.page_number,
                        "source_id": chunk.source_id,
                        "chunk_index": chunk.chunk_index,
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        source_id: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Поиск по вектору с опциональной фильтрацией по source_id."""
        if not self.client:
            raise RuntimeError("Сначала подключитесь к Qdrant")

        filter_query = None
        if source_id is not None:
            filter_query = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_id",
                        match=models.MatchValue(value=source_id),
                    )
                ]
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            query_filter=filter_query,
            with_payload=True,
        )

        return [
            {
                "id": r.id,
                "score": r.score,
                "text": r.payload.get("text", ""),
                "page_number": r.payload.get("page_number", 0),
                "source_id": r.payload.get("source_id", 0),
                "chunk_index": r.payload.get("chunk_index", 0),
            }
            for r in results.points
        ]

    def delete_by_source_id(self, source_id: int) -> None:
        """Удаляет все чанки для данного source_id."""
        if not self.client:
            raise RuntimeError("Сначала подключитесь к Qdrant")

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchValue(value=source_id),
                        )
                    ]
                )
            ),
        )

    def count_points(self) -> int:
        """Возвращает количество точек в коллекции."""
        if not self.client:
            return 0
        result = self.client.count(collection_name=self.collection_name)
        return result.count

    def clear_all(self) -> None:
        """Очищает всю коллекцию."""
        if not self.client:
            return

        collections = self.client.get_collections()
        collection_names = [c.name for c in collections.collections]

        if self.collection_name in collection_names:
            self.client.delete_collection(self.collection_name)
            print(f"Коллекция '{self.collection_name}' удалена")


class DocumentVectorizer:
    """Основной класс для векторизации документов."""

    def __init__(self):
        self.chunker = DocumentChunker()
        self.embedder = VectorEmbedder()
        self.store = VectorStore()

    def initialize(self) -> None:
        """Инициализирует компоненты."""
        self.store.connect()
        # Получаем размерность модели и создаем коллекцию
        vector_size = self.embedder.model.get_sentence_embedding_dimension()
        self.store.create_collection(vector_size=vector_size)

    def process_document(self, md_path: Path, source_id: int) -> int:
        """Обрабатывает документ: чанки → векторы → хранилище."""
        if not md_path.exists():
            raise FileNotFoundError(f"Файл не найден: {md_path}")

        print(f"\nОбработка документа: {md_path.name}")
        text = md_path.read_text(encoding="utf-8")

        # Шаг 1: Семантическое разбиение
        print(f"Разбиение на чанки...")
        text_chunks = self.chunker.chunk_text(text, source_id)
        print(f"Создано {len(text_chunks)} чанков")

        if not text_chunks:
            print("Нет чанков для векторизации")
            return 0

        # Шаг 2: Векторизация
        print(f"Векторизация на {self.embedder.device}...")
        texts = [chunk.text for chunk in text_chunks]
        vectors = self.embedder.embed(texts)

        # Шаг 3: Создание векторных чанков
        vector_chunks = []
        for i, (chunk, vector) in enumerate(zip(text_chunks, vectors)):
            vector_chunks.append(
                VectorChunk(
                    id=f"{source_id}_{chunk.chunk_index}",
                    text=chunk.text,
                    vector=vector,
                    page_number=chunk.page_number,
                    source_id=source_id,
                    chunk_index=chunk.chunk_index,
                )
            )

        # Шаг 4: Сохранение в Qdrant
        print(f"Сохранение в Qdrant...")
        self.store.add_chunks(vector_chunks)

        print(f"✓ Документ обработан: {len(vector_chunks)} чанков сохранено")
        return len(vector_chunks)

    def process_document_by_db_entry(self, db_entry: "LiteratureDB") -> int:
        """Обрабатывает документ по записи из БД."""
        if not db_entry.text_content:
            print(f"Нет текстового содержимого для записи {db_entry.id}")
            return 0

        md_path = Path(db_entry.text_content)
        return self.process_document(md_path, db_entry.id)


def init_vector_store(clear: bool = True) -> DocumentVectorizer:
    """Инициализирует векторное хранилище."""
    vectorizer = DocumentVectorizer()

    if clear:
        vectorizer.store.connect()
        vectorizer.store.clear_all()

    vectorizer.initialize()
    return vectorizer


if __name__ == "__main__":
    # Тест инициализации
    print("Инициализация векторного хранилища...")
    vectorizer = init_vector_store(clear=True)
    print(f"Векторное хранилище готово")
    print(f"Количество точек: {vectorizer.store.count_points()}")

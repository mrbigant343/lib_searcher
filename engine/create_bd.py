"""
Модуль для добавления литературы в базу данных.
Поддерживает:
- Поиск по DOI через habanero (CrossRef)
- Ручной ввод данных
- Валидацию через Pydantic
- Генерацию ссылок в форматах APA и ГОСТ
- Архитектуру с поддержкой future Streamlit UI
- Подготовку для PDF-to-text обработки
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    Enum as SQLEnum,
    or_,
)
from sqlalchemy.orm import declarative_base, sessionmaker

# Для возможности работы с habanero (CrossRef API)
try:
    from habanero import Crossref
except ImportError:
    Crossref = None

# Базовая директория проекта
BASE_DIR = Path(__file__).parent.parent  # Go up from engine/ to root
LIBRARY_DIR = BASE_DIR / "library"
PDF_DIR = LIBRARY_DIR / "pdf"
MD_DIR = LIBRARY_DIR / "md"
DATABASE_PATH = BASE_DIR / "literature.db"

# Ensure directories exist
PDF_DIR.mkdir(parents=True, exist_ok=True)
MD_DIR.mkdir(parents=True, exist_ok=True)

# SQLAlchemy setup
Base = declarative_base()
engine = create_engine(f"sqlite:///{DATABASE_PATH}", echo=False)
Session = sessionmaker(bind=engine)


class DocumentType(str, Enum):
    """Типы документов."""

    ARTICLE = "article"
    BOOK = "book"
    BOOK_CHAPTER = "book_chapter"
    PREPRINT = "preprint"
    CONFERENCE = "conference"
    THESIS = "thesis"
    REPORT = "report"
    OTHER = "other"


class Author(BaseModel):
    """Модель автора."""

    first_name: str = Field(..., min_length=1, description="Имя автора")
    last_name: str = Field(..., min_length=1, description="Фамилия автора")
    middle_name: Optional[str] = Field(None, description="Отчество (опционально)")

    def __str__(self) -> str:
        if self.middle_name:
            return f"{self.last_name} {self.first_name[0]}.{self.middle_name[0]}."
        return f"{self.last_name} {self.first_name[0]}."

    def full_name(self) -> str:
        """Полное имя автора."""
        parts = [self.last_name, self.first_name]
        if self.middle_name:
            parts.append(self.middle_name)
        return " ".join(parts)

    @classmethod
    def from_string(cls, author_str: str) -> "Author":
        """Парсит строку автора в формате 'Фамилия Имя [Отчество]'."""
        parts = author_str.strip().split()
        if len(parts) < 2:
            raise ValueError("Автор должен содержать как минимум фамилию и имя")
        return cls(
            last_name=parts[0],
            first_name=parts[1],
            middle_name=parts[2] if len(parts) > 2 else None,
        )


class LiteratureEntry(BaseModel):
    """Pydantic модель для валидации записи о литературе."""

    authors: list[Author] = Field(..., min_length=1, description="Список авторов")
    title: str = Field(..., min_length=1, description="Название статьи/главы")
    source: str = Field(..., min_length=1, description="Название журнала/сборника")
    year: int = Field(..., ge=1800, le=2100, description="Год публикации")
    volume: Optional[str] = Field(None, description="Том")
    issue: Optional[str] = Field(None, description="Номер выпуска")
    pages: Optional[str] = Field(None, description="Страницы (например, 45-67)")
    publisher: Optional[str] = Field(None, description="Издательство")
    doi: Optional[str] = Field(None, description="DOI")
    document_type: DocumentType = Field(default=DocumentType.ARTICLE)
    pdf_path: Path = Field(..., description="Путь к PDF файлу")
    # Для будущей обработки PDF-to-text
    text_extracted: bool = Field(default=False, description="Извлечен ли текст из PDF")
    text_content: Optional[str] = Field(None, description="Содержимое текста")

    @field_validator("pdf_path")
    @classmethod
    def validate_pdf_path(cls, v: Path) -> Path:
        """Проверяет что файл существует и имеет расширение .pdf."""
        v = Path(v)
        if not v.suffix.lower() == ".pdf":
            raise ValueError("Файл должен иметь расширение .pdf")
        # Проверяем существование относительно library или как абсолютный путь
        if not v.is_absolute():
            full_path = LIBRARY_DIR / v.name
        else:
            full_path = v
        if not full_path.exists():
            raise ValueError(f"PDF файл не найден: {full_path}")
        return full_path

    @field_validator("doi")
    @classmethod
    def validate_doi(cls, v: Optional[str]) -> Optional[str]:
        """Валидирует и нормализует формат DOI."""
        if v is None:
            return v
        # Убираем возможный префикс https://doi.org/
        v = v.strip()
        if v.startswith("https://doi.org/"):
            v = v[16:]
        elif v.startswith("http://doi.org/"):
            v = v[15:]
        elif v.startswith("doi.org/"):
            v = v[8:]

        # Базовая валидация DOI: 10.xxxx/...
        doi_pattern = r"^10\.\d{4,}\/.*$"
        if not re.match(doi_pattern, v):
            raise ValueError("Неверный формат DOI. Ожидается формат: 10.xxxx/xxxxx")
        return v

    @field_validator("pages")
    @classmethod
    def validate_pages(cls, v: Optional[str]) -> Optional[str]:
        """Валидирует формат страниц."""
        if v is None:
            return v
        # Допускаем форматы: 45, 45-67, 45--67
        pages_pattern = r"^\d+(--?\d+)?$"
        if not re.match(pages_pattern, v.replace(" ", "")):
            raise ValueError("Неверный формат страниц. Ожидается: 45 или 45-67")
        return v.replace("--", "-").replace(" ", "")

    def format_apa(self) -> str:
        """Форматирует ссылку в стиле APA 7."""
        # Авторы
        if len(self.authors) == 1:
            authors_str = self.authors[0].last_name
        elif len(self.authors) == 2:
            authors_str = f"{self.authors[0].last_name} & {self.authors[1].last_name}"
        else:
            authors_str = f"{self.authors[0].last_name} et al."

        # Год
        year_str = f"({self.year})"

        # Название
        title_str = self.title

        # Источник с томом, номером, страницами
        source_parts = [self.source]

        # Том и номер
        volume_issue = ""
        if self.volume:
            volume_issue = f"{self.volume}"
            if self.issue:
                volume_issue += f"({self.issue})"
        if volume_issue:
            source_parts.append(volume_issue)

        # Страницы
        if self.pages:
            source_parts.append(self.pages)

        # DOI
        if self.doi:
            source_parts.append(f"https://doi.org/{self.doi}")

        return f"{authors_str} {year_str}. {title_str}. {', '.join(source_parts)}."

    def format_gost(self) -> str:
        """Форматирует ссылку в стиле ГОСТ Р 7.0.5-2008."""
        # Авторы
        if len(self.authors) == 1:
            authors_str = str(self.authors[0])
        elif len(self.authors) <= 3:
            authors_str = ", ".join(str(a) for a in self.authors)
        else:
            authors_str = f"{str(self.authors[0])} [и др.]"

        # Название
        title_str = self.title

        # Источник с томом, номером, страницами
        source_parts = [f"// {self.source}"]

        # Год
        source_parts.append(str(self.year))

        # Том
        if self.volume:
            source_parts.append(f"Т. {self.volume}")

        # Номер
        if self.issue:
            source_parts.append(f"№ {self.issue}")

        # Страницы
        if self.pages:
            source_parts.append(f"С. {self.pages}")

        # DOI
        if self.doi:
            source_parts.append(f"DOI: {self.doi}")

        return f"{authors_str}. {title_str}. {' ; '.join(source_parts)}."

    class Config:
        """Pydantic config."""

        arbitrary_types_allowed = True


class LiteratureDB(Base):
    """SQLAlchemy модель для хранения литературы в БД."""

    __tablename__ = "literature"

    id = Column(Integer, primary_key=True, autoincrement=True)
    authors = Column(Text, nullable=False)  # JSON список авторов
    title = Column(String(500), nullable=False)
    source = Column(String(300), nullable=False)
    year = Column(Integer, nullable=False)
    volume = Column(String(20), nullable=True)
    issue = Column(String(20), nullable=True)
    pages = Column(String(30), nullable=True)
    publisher = Column(String(200), nullable=True)
    doi = Column(String(100), nullable=True, unique=True)
    document_type = Column(SQLEnum(DocumentType), default=DocumentType.ARTICLE)
    pdf_path = Column(String(500), nullable=False)
    text_extracted = Column(Integer, default=0)  # 0/1 для SQLite
    text_content = Column(Text, nullable=True)


def init_database():
    """Инициализирует базу данных."""
    Base.metadata.create_all(engine)


class LiteratureRepository:
    """Репозиторий для работы с литературой в БД."""

    def __init__(self, session: Optional[Any] = None):
        self.session = session or Session()

    def add_entry(self, entry: LiteratureEntry) -> int:
        """Добавляет запись в БД. Возвращает ID."""
        db_entry = LiteratureDB(
            authors=json.dumps([a.model_dump() for a in entry.authors]),
            title=entry.title,
            source=entry.source,
            year=entry.year,
            volume=entry.volume,
            issue=entry.issue,
            pages=entry.pages,
            publisher=entry.publisher,
            doi=entry.doi,
            document_type=entry.document_type,
            pdf_path=str(entry.pdf_path),
            text_extracted=1 if entry.text_extracted else 0,
            text_content=entry.text_content,
        )
        self.session.add(db_entry)
        self.session.commit()
        return db_entry.id

    def get_by_doi(self, doi: str) -> Optional[LiteratureDB]:
        """Ищет запись по DOI."""
        return self.session.query(LiteratureDB).filter_by(doi=doi).first()

    def get_by_id(self, entry_id: int) -> Optional[LiteratureDB]:
        """Ищет запись по ID."""
        return self.session.query(LiteratureDB).filter_by(id=entry_id).first()

    def search_by_title(self, query: str) -> list[LiteratureDB]:
        """Ищет записи по названию (частичное совпадение)."""
        return (
            self.session.query(LiteratureDB)
            .filter(LiteratureDB.title.ilike(f"%{query}%"))
            .all()
        )

    def search_by_year(self, year: int) -> list[LiteratureDB]:
        """Ищет записи по году."""
        return self.session.query(LiteratureDB).filter_by(year=year).all()

    def search_by_author(self, author_name: str) -> list[LiteratureDB]:
        """Ищет записи по автору (поиск в JSON поле authors)."""
        return (
            self.session.query(LiteratureDB)
            .filter(LiteratureDB.authors.ilike(f"%{author_name}%"))
            .all()
        )

    def search_by_source(self, source: str) -> list[LiteratureDB]:
        """Ищет записи по названию источника."""
        return (
            self.session.query(LiteratureDB)
            .filter(LiteratureDB.source.ilike(f"%{source}%"))
            .all()
        )

    def get_all(self, limit: int = 100) -> list[LiteratureDB]:
        """Возвращает все записи."""
        return self.session.query(LiteratureDB).limit(limit).all()

    def exists(self, doi: str) -> bool:
        """Проверяет существование записи с данным DOI."""
        return self.get_by_doi(doi) is not None

    def update_entry(self, entry_id: int, **kwargs) -> bool:
        """Обновляет запись по ID."""
        entry = self.get_by_id(entry_id)
        if entry:
            for key, value in kwargs.items():
                if hasattr(entry, key):
                    setattr(entry, key, value)
            self.session.commit()
            return True
        return False

    def delete_by_id_with_vector(self, entry_id: int, vector_store=None) -> bool:
        """Удаляет запись из SQL и векторной БД одновременно."""
        # Delete from vector store first
        if vector_store is not None:
            try:
                vector_store.delete_by_source_id(entry_id)
            except Exception as e:
                print(f"Warning: Could not delete from vector store: {e}")

        # Delete from SQL database
        entry = self.get_by_id(entry_id)
        if entry:
            self.session.delete(entry)
            self.session.commit()
            return True
        return False

    def delete_by_id(self, entry_id: int) -> bool:
        """Удаляет запись по ID."""
        entry = self.get_by_id(entry_id)
        if entry:
            self.session.delete(entry)
            self.session.commit()
            return True
        return False


def db_entry_to_model(db_entry: LiteratureDB) -> LiteratureEntry:
    """Конвертирует DB запись в Pydantic модель."""
    authors_data = json.loads(db_entry.authors)
    authors = [Author(**a) for a in authors_data]

    return LiteratureEntry(
        authors=authors,
        title=db_entry.title,
        source=db_entry.source,
        year=db_entry.year,
        volume=db_entry.volume,
        issue=db_entry.issue,
        pages=db_entry.pages,
        publisher=db_entry.publisher,
        doi=db_entry.doi,
        document_type=db_entry.document_type,
        pdf_path=Path(db_entry.pdf_path),
        text_extracted=bool(db_entry.text_extracted),
        text_content=db_entry.text_content,
    )


class CrossRefClient:
    """Клиент для работы с CrossRef API через habanero."""

    def __init__(self):
        if Crossref is None:
            raise ImportError(
                "habanero не установлен. Установите: pip install habanero"
            )
        self.client = Crossref()

    def fetch_by_doi(self, doi: str) -> Optional[dict[str, Any]]:
        """Получает метаданные по DOI."""
        try:
            result = self.client.works(ids=[doi])
            if result and "message" in result:
                return result["message"]
        except Exception as e:
            print(f"Ошибка при получении данных по DOI: {e}")
        return None

    @staticmethod
    def parse_authors(work_data: dict) -> list[Author]:
        """Парсит авторов из ответа CrossRef."""
        authors = []
        author_list = work_data.get("author", [])

        for author in author_list:
            given = author.get("given", "").strip()
            family = author.get("family", "").strip()

            # Разделяем given name на имя и отчество
            given_parts = given.split()
            first_name = given_parts[0] if given_parts else ""
            middle_name = " ".join(given_parts[1:]) if len(given_parts) > 1 else None

            if family and first_name:
                authors.append(
                    Author(
                        first_name=first_name, last_name=family, middle_name=middle_name
                    )
                )

        return authors

    @staticmethod
    def parse_volume_issue_pages(
        work_data: dict,
    ) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """Парсит том, номер и страницы из ответа CrossRef."""
        volume = work_data.get("volume")
        issue = work_data.get("issue")

        # Страницы
        pages = None
        page = work_data.get("page")
        if page:
            pages = page
        else:
            # Иногда страницы в article-number
            article_number = work_data.get("article-number")
            if article_number:
                pages = article_number

        return volume, issue, pages

    @staticmethod
    def parse_year(work_data: dict) -> Optional[int]:
        """Парсит год публикации."""
        # Сначала пытаемся получить из published-print
        date_parts = work_data.get("published-print", {}).get("date-parts", [])
        if not date_parts:
            # Затем из published-online
            date_parts = work_data.get("published-online", {}).get("date-parts", [])
        if not date_parts:
            # Наконец из created
            date_parts = work_data.get("created", {}).get("date-parts", [])

        if date_parts and len(date_parts[0]) >= 1:
            return date_parts[0][0]

        return None


class UserInterface(ABC):
    """Абстрактный базовый класс для UI."""

    @abstractmethod
    def get_input(self, prompt: str, default: Optional[str] = None) -> str:
        """Получает ввод от пользователя."""
        pass

    @abstractmethod
    def display_message(self, message: str) -> None:
        """Отображает сообщение."""
        pass

    @abstractmethod
    def display_error(self, error: str) -> None:
        """Отображает ошибку."""
        pass

    @abstractmethod
    def confirm(self, message: str) -> bool:
        """Запрашивает подтверждение."""
        pass


class ConsoleInterface(UserInterface):
    """Консольный интерфейс."""

    def get_input(self, prompt: str, default: Optional[str] = None) -> str:
        if default:
            prompt = f"{prompt} [{default}]: "
        else:
            prompt = f"{prompt}: "
        result = input(prompt).strip()
        return result if result else (default or "")

    def display_message(self, message: str) -> None:
        print(message)

    def display_error(self, error: str) -> None:
        print(f"ОШИБКА: {error}")

    def confirm(self, message: str) -> bool:
        response = input(f"{message} (y/n): ").strip().lower()
        return response in ("y", "yes", "д", "да")


class LiteratureInputHandler:
    """Обработчик ввода данных о литературе."""

    def __init__(self, ui: UserInterface, repository: LiteratureRepository):
        self.ui = ui
        self.repository = repository
        self.crossref = None
        try:
            self.crossref = CrossRefClient()
        except ImportError:
            self.ui.display_message(
                "Предупреждение: habanero не установлен, поиск по DOI недоступен"
            )

    def add_document(self) -> Optional[int]:
        """Основной метод добавления документа."""
        self.ui.display_message("\n=== Добавление нового документа ===")

        # Запрашиваем DOI
        doi = self.ui.get_input(
            "Введите DOI (или оставьте пустым для ручного ввода)"
        ).strip()

        entry_data: Optional[dict[str, Any]] = {}

        if doi:
            # Пытаемся получить данные по DOI
            entry_data = self._fetch_from_doi(doi)

        if not entry_data:
            # Ручной ввод
            entry_data = self._manual_input()
            if doi:
                # Нормализуем DOI перед сохранением
                try:
                    # Валидатор нормализует DOI
                    temp_entry = {
                        "authors": [Author(first_name="A", last_name="B")],
                        "title": "T",
                        "source": "S",
                        "year": 2024,
                        "pdf_path": LIBRARY_DIR / "dummy.pdf",
                        "doi": doi,
                    }
                    validated = LiteratureEntry(**temp_entry)
                    entry_data["doi"] = validated.doi
                except Exception:
                    entry_data["doi"] = (
                        doi  # Если валидация не прошла, сохраняем как есть
                    )

        # Запрашиваем PDF файл
        pdf_path = self._request_pdf_path()
        entry_data["pdf_path"] = pdf_path

        # Создаем и валидируем запись
        try:
            entry = LiteratureEntry(**entry_data)
        except Exception as e:
            self.ui.display_error(f"Ошибка валидации данных: {e}")
            return None

        # Показываем предпросмотр
        self._show_preview(entry)

        if not self.ui.confirm("Сохранить запись?"):
            self.ui.display_message("Запись отменена.")
            return None

        # Сохраняем в БД
        try:
            entry_id = self.repository.add_entry(entry)
            self.ui.display_message(f"Запись сохранена с ID: {entry_id}")
            return entry_id
        except Exception as e:
            self.ui.display_error(f"Ошибка при сохранении: {e}")
            return None

    def _fetch_from_doi(self, doi: str) -> Optional[dict[str, Any]]:
        """Получает данные по DOI."""
        if self.crossref is None:
            return None

        self.ui.display_message(f"Поиск информации по DOI: {doi}...")
        work_data = self.crossref.fetch_by_doi(doi)

        if not work_data:
            self.ui.display_message("Информация по DOI не найдена.")
            return None

        # Парсим авторов
        authors = CrossRefClient.parse_authors(work_data)

        # Парсим год, том, номер, страницы
        year = CrossRefClient.parse_year(work_data)
        volume, issue, pages = CrossRefClient.parse_volume_issue_pages(work_data)

        # Получаем тип документа
        doc_type = self._map_crossref_type(work_data.get("type", "journal-article"))

        entry_data: dict[str, Any] = {
            "authors": authors,
            "title": work_data.get("title", [""])[0] if work_data.get("title") else "",
            "source": work_data.get("container-title", [""])[0]
            if work_data.get("container-title")
            else "",
            "year": year,
            "volume": volume,
            "issue": issue,
            "pages": pages,
            "publisher": work_data.get("publisher"),
            "doi": doi,
            "document_type": doc_type,
        }

        self.ui.display_message("\nНайдена информация:")
        self._show_data_summary(entry_data)

        if self.ui.confirm("Использовать эти данные?"):
            return entry_data
        return None

    def _manual_input(self) -> dict[str, Any]:
        """Ручной ввод данных."""
        self.ui.display_message("\n--- Ручной ввод данных ---")

        # Авторы
        authors = self._input_authors()

        # Название
        title = self.ui.get_input("Название статьи/главы")

        # Источник
        source = self.ui.get_input("Название журнала/сборника")

        # Год
        year = int(self.ui.get_input("Год публикации"))

        # Том, номер, страницы
        volume = self.ui.get_input("Том (опционально)") or None
        issue = self.ui.get_input("Номер выпуска (опционально)") or None
        pages = self.ui.get_input("Страницы, например 45-67 (опционально)") or None

        # Издательство
        publisher = self.ui.get_input("Издательство (опционально)") or None

        # Тип документа
        self.ui.display_message("\nТип документа:")
        for i, dt in enumerate(DocumentType, 1):
            self.ui.display_message(f"  {i}. {dt.value}")
        type_choice = self.ui.get_input("Выберите тип (1-7)", "1")
        doc_types = list(DocumentType)
        try:
            document_type = doc_types[int(type_choice) - 1]
        except (ValueError, IndexError):
            document_type = DocumentType.ARTICLE

        return {
            "authors": authors,
            "title": title,
            "source": source,
            "year": year,
            "volume": volume,
            "issue": issue,
            "pages": pages,
            "publisher": publisher or None,
            "document_type": document_type,
        }

    def _input_authors(self) -> list[Author]:
        """Ввод списка авторов."""
        authors = []
        self.ui.display_message("\nВведите авторов (минимум 1):")
        self.ui.display_message("Формат: Фамилия Имя [Отчество]")

        while True:
            author_str = self.ui.get_input(f"Автор {len(authors) + 1}")
            if not author_str:
                if authors:
                    break
                self.ui.display_error("Требуется минимум 1 автор")
                continue

            try:
                author = Author.from_string(author_str)
                authors.append(author)
            except ValueError as e:
                self.ui.display_error(str(e))
                continue

            if not self.ui.confirm("Добавить еще автора?"):
                break

        return authors

    def _request_pdf_path(self) -> Path:
        """Запрашивает путь к PDF файлу."""
        self.ui.display_message(f"\nPDF файлы в папке library:")

        # Показываем список PDF файлов
        pdf_files = list(LIBRARY_DIR.glob("*.pdf"))
        if pdf_files:
            for i, pdf in enumerate(pdf_files, 1):
                self.ui.display_message(f"  {i}. {pdf.name}")
        else:
            self.ui.display_message("  (PDF файлы не найдены)")

        filename = self.ui.get_input("\nВведите имя PDF файла из папки library")
        return LIBRARY_DIR / filename

    def _map_crossref_type(self, crossref_type: str) -> DocumentType:
        """Маппинг типов CrossRef на наши типы."""
        mapping = {
            "journal-article": DocumentType.ARTICLE,
            "book-chapter": DocumentType.BOOK_CHAPTER,
            "posted-content": DocumentType.PREPRINT,
            "proceedings-article": DocumentType.CONFERENCE,
            "dissertation": DocumentType.THESIS,
            "report": DocumentType.REPORT,
        }
        return mapping.get(crossref_type, DocumentType.ARTICLE)

    def _show_data_summary(self, data: dict[str, Any]) -> None:
        """Показывает краткую сводку данных."""
        authors = data.get("authors", [])
        if authors:
            authors_str = ", ".join(a.full_name() for a in authors)
        else:
            authors_str = "(не указаны)"

        self.ui.display_message(f"  Авторы: {authors_str}")
        self.ui.display_message(f"  Название: {data.get('title', '(не указано)')}")
        self.ui.display_message(f"  Источник: {data.get('source', '(не указан)')}")
        self.ui.display_message(f"  Год: {data.get('year', '(не указан)')}")

        if data.get("volume"):
            self.ui.display_message(f"  Том: {data['volume']}")
        if data.get("issue"):
            self.ui.display_message(f"  Номер: {data['issue']}")
        if data.get("pages"):
            self.ui.display_message(f"  Страницы: {data['pages']}")

    def _show_preview(self, entry: LiteratureEntry) -> None:
        """Показывает полный предпросмотр записи."""
        self.ui.display_message("\n=== Предпросмотр записи ===")

        authors_str = ", ".join(a.full_name() for a in entry.authors)
        self.ui.display_message(f"Авторы: {authors_str}")
        self.ui.display_message(f"Название: {entry.title}")
        self.ui.display_message(f"Источник: {entry.source}")
        self.ui.display_message(f"Год: {entry.year}")

        if entry.volume:
            self.ui.display_message(f"Том: {entry.volume}")
        if entry.issue:
            self.ui.display_message(f"Номер: {entry.issue}")
        if entry.pages:
            self.ui.display_message(f"Страницы: {entry.pages}")

        if entry.publisher:
            self.ui.display_message(f"Издательство: {entry.publisher}")
        if entry.doi:
            self.ui.display_message(f"DOI: {entry.doi}")

        self.ui.display_message(f"Тип: {entry.document_type.value}")
        self.ui.display_message(f"PDF: {entry.pdf_path}")

        self.ui.display_message("\n--- Форматированные ссылки ---")
        self.ui.display_message("APA:")
        self.ui.display_message(f"  {entry.format_apa()}")
        self.ui.display_message("\nГОСТ:")
        self.ui.display_message(f"  {entry.format_gost()}")


class LiteratureSearchHandler:
    """Обработчик поиска по базе данных."""

    def __init__(self, ui: UserInterface, repository: LiteratureRepository):
        self.ui = ui
        self.repository = repository

    def search_menu(self) -> None:
        """Меню поиска."""
        while True:
            self.ui.display_message("\n=== Поиск по базе данных ===")
            self.ui.display_message("1. Показать все записи")
            self.ui.display_message("2. Поиск по названию")
            self.ui.display_message("3. Поиск по году")
            self.ui.display_message("4. Поиск по автору")
            self.ui.display_message("5. Поиск по источнику (журналу)")
            self.ui.display_message("6. Поиск по DOI")
            self.ui.display_message("0. Вернуться в главное меню")

            choice = self.ui.get_input("Выберите действие")

            if choice == "1":
                self._show_all()
            elif choice == "2":
                self._search_by_title()
            elif choice == "3":
                self._search_by_year()
            elif choice == "4":
                self._search_by_author()
            elif choice == "5":
                self._search_by_source()
            elif choice == "6":
                self._search_by_doi()
            elif choice == "0":
                break
            else:
                self.ui.display_error("Неверный выбор")

    def _show_entry(self, db_entry: LiteratureDB, index: int = 0) -> None:
        """Отображает одну запись."""
        prefix = f"{index}. " if index > 0 else ""
        self.ui.display_message(f"\n{prefix}ID: {db_entry.id}")

        # Парсим авторов
        try:
            authors_data = json.loads(db_entry.authors)
            authors_str = ", ".join(
                f"{a.get('last_name', '')} {a.get('first_name', '')[0]}."
                for a in authors_data
            )
        except:
            authors_str = "(ошибка парсинга авторов)"

        self.ui.display_message(f"   Авторы: {authors_str}")
        self.ui.display_message(f"   Название: {db_entry.title}")
        self.ui.display_message(f"   Источник: {db_entry.source}")
        self.ui.display_message(f"   Год: {db_entry.year}")

        if db_entry.volume:
            self.ui.display_message(f"   Том: {db_entry.volume}")
        if db_entry.issue:
            self.ui.display_message(f"   Номер: {db_entry.issue}")
        if db_entry.pages:
            self.ui.display_message(f"   Страницы: {db_entry.pages}")
        if db_entry.doi:
            self.ui.display_message(f"   DOI: {db_entry.doi}")

        # Показываем ссылки
        try:
            entry = db_entry_to_model(db_entry)
            self.ui.display_message(f"   APA: {entry.format_apa()}")
        except Exception:
            pass

    def _show_all(self) -> None:
        """Показывает все записи."""
        entries = self.repository.get_all(limit=100)
        if not entries:
            self.ui.display_message("База данных пуста")
            return

        self.ui.display_message(f"\nНайдено записей: {len(entries)}")
        for i, entry in enumerate(entries, 1):
            self._show_entry(entry, i)

    def _search_by_title(self) -> None:
        """Поиск по названию."""
        query = self.ui.get_input("Введите часть названия статьи")
        if not query:
            return

        entries = self.repository.search_by_title(query)
        self._show_search_results(entries, f"по названию '{query}'")

    def _search_by_year(self) -> None:
        """Поиск по году."""
        year_str = self.ui.get_input("Введите год")
        try:
            year = int(year_str)
        except ValueError:
            self.ui.display_error("Неверный год")
            return

        entries = self.repository.search_by_year(year)
        self._show_search_results(entries, f"за {year} год")

    def _search_by_author(self) -> None:
        """Поиск по автору."""
        author = self.ui.get_input("Введите фамилию автора")
        if not author:
            return

        entries = self.repository.search_by_author(author)
        self._show_search_results(entries, f"по автору '{author}'")

    def _search_by_source(self) -> None:
        """Поиск по источнику."""
        source = self.ui.get_input("Введите название журнала/сборника")
        if not source:
            return

        entries = self.repository.search_by_source(source)
        self._show_search_results(entries, f"по источнику '{source}'")

    def _search_by_doi(self) -> None:
        """Поиск по DOI."""
        doi = self.ui.get_input("Введите DOI")
        if not doi:
            return

        entry = self.repository.get_by_doi(doi)
        if entry:
            self._show_entry(entry)
        else:
            self.ui.display_message("Запись не найдена")

    def _show_search_results(
        self, entries: list[LiteratureDB], description: str
    ) -> None:
        """Показывает результаты поиска."""
        if not entries:
            self.ui.display_message("Записи не найдены")
            return

        self.ui.display_message(f"\nНайдено записей {description}: {len(entries)}")
        for i, entry in enumerate(entries, 1):
            self._show_entry(entry, i)


# Placeholder для future Streamlit UI
class StreamlitInterface(UserInterface):
    """
    Интерфейс для Streamlit (заглушка для будущей реализации).

    Для использования:
    1. Создать файл app.py
    2. Импортировать StreamlitInterface
    3. Реализовать методы с использованием st.text_input, st.button и т.д.
    """

    def get_input(self, prompt: str, default: Optional[str] = None) -> str:
        raise NotImplementedError("Streamlit UI будет реализован отдельно")

    def display_message(self, message: str) -> None:
        raise NotImplementedError("Streamlit UI будет реализован отдельно")

    def display_error(self, error: str) -> None:
        raise NotImplementedError("Streamlit UI будет реализован отдельно")

    def confirm(self, message: str) -> bool:
        raise NotImplementedError("Streamlit UI будет реализован отдельно")


# Placeholder для future PDF-to-text обработки
class PDFProcessor:
    """
    Обработчик PDF для извлечения текста (заглушка для будущей реализации).

    Будет использовать библиотеки:
    - PyPDF2 или pdfplumber для извлечения текста
    - pdf2image + pytesseract для OCR (если PDF скан)
    """

    def __init__(self):
        self.enabled = False  # Пока не реализовано

    def extract_text(self, pdf_path: Path) -> Optional[str]:
        """Извлекает текст из PDF (заглушка)."""
        # TODO: Реализовать в будущем
        return None

    def process_entry(self, entry_id: int, repository: LiteratureRepository) -> bool:
        """Обрабатывает PDF для существующей записи (заглушка)."""
        # TODO: Реализовать в будущем
        return False


def main():
    """Главная функция."""
    # Инициализация
    init_database()

    # Создаем компоненты
    ui = ConsoleInterface()
    repository = LiteratureRepository()
    input_handler = LiteratureInputHandler(ui, repository)
    search_handler = LiteratureSearchHandler(ui, repository)

    ui.display_message("=" * 50)
    ui.display_message("Система управления литературой")
    ui.display_message("=" * 50)

    while True:
        ui.display_message("\n=== Главное меню ===")
        ui.display_message("1. Добавить документ")
        ui.display_message("2. Поиск по базе данных")
        ui.display_message("0. Выход")

        choice = ui.get_input("Выберите действие")

        if choice == "1":
            input_handler.add_document()
        elif choice == "2":
            search_handler.search_menu()
        elif choice == "0":
            break
        else:
            ui.display_error("Неверный выбор")

    ui.display_message("\nЗавершение работы.")


if __name__ == "__main__":
    main()

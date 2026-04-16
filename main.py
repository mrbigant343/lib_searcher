"""
Streamlit интерфейс для системы управления литературой.
Запуск: streamlit run main.py

⚠️ ВАЖНО: Запускайте через run.bat (Windows) или run.sh (Linux/Mac)
чтобы использовать правильное виртуальное окружение .lib_searcher_env
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# Page config
st.set_page_config(
    page_title="Система управления литературой",
    page_icon="📚",
    layout="wide",
)

# Check if running from correct environment
venv_path = Path(__file__).parent / ".lib_searcher_env"
if not venv_path.exists():
    st.warning("⚠️ Виртуальное окружение .lib_searcher_env не найдено!")
    st.info("Рекомендуется запускать через run.bat или run.sh")

# Check if imports are available
try:
    # Import from engine
    sys.path.insert(0, str(Path(__file__).parent))

    from engine.create_bd import (
        BASE_DIR,
        LIBRARY_DIR,
        PDF_DIR,
        MD_DIR,
        DocumentType,
        Author,
        LiteratureEntry,
        init_database,
        LiteratureRepository,
        CrossRefClient,
        db_entry_to_model,
    )
except ImportError as e:
    st.error(f"❌ Ошибка импорта: {e}")
    st.error("Возможно, вы запустили Streamlit не из виртуального окружения.")
    st.info("""
    **Как запустить:**
    
    1. **Windows:** Дважды кликните на `run.bat`
    2. **Linux/Mac:** Выполните `./run.sh`
    3. **Или вручную:**
       ```
       .lib_searcher_env\\Scripts\\activate  # Windows
       # или
       source .lib_searcher_env/bin/activate  # Linux/Mac
       
       streamlit run main.py
       ```
    """)
    st.stop()

from engine.create_bd import (
    BASE_DIR,
    LIBRARY_DIR,
    PDF_DIR,
    MD_DIR,
    DocumentType,
    Author,
    LiteratureEntry,
    init_database,
    LiteratureRepository,
    CrossRefClient,
    db_entry_to_model,
)

# Initialize database
init_database()

# Initialize repository
repository = LiteratureRepository()


@st.cache_resource
def get_vectorizer():
    """Initialize vectorizer for semantic search (cached to prevent re-initialization)."""
    try:
        from engine.vector_store import DocumentVectorizer

        vectorizer = DocumentVectorizer()
        vectorizer.initialize()
        return vectorizer
    except Exception as e:
        st.error(f"Векторное хранилище недоступно: {e}")
        return None


def init_vectorizer():
    """Get cached vectorizer."""
    return get_vectorizer()


def sidebar():
    """Sidebar navigation."""
    with st.sidebar:
        st.title("📚 Навигация")
        page = st.radio(
            "Выберите раздел:",
            [
                "Главная",
                "Добавить статью (PDF)",
                "Добавить книгу",
                "Поиск по метаданным",
                "Семантический поиск",
                "Все записи",
            ],
        )
        st.divider()
        st.caption("Система управления литературой")
    return page


def home_page():
    """Home page with stats."""
    st.title("📚 Система управления литературой")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Всего записей",
            value=len(repository.get_all(limit=10000)),
        )

    with col2:
        try:
            vectorizer = init_vectorizer()
            if vectorizer:
                chunks = vectorizer.store.count_points()
                st.metric(label="Векторных чанков", value=chunks)
            else:
                st.metric(label="Векторных чанков", value="N/A")
        except:
            st.metric(label="Векторных чанков", value="N/A")

    with col3:
        pdf_files = list(PDF_DIR.glob("*.pdf"))
        st.metric(label="PDF файлов", value=len(pdf_files))

    st.divider()
    st.subheader("Быстрые действия")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("➕ Добавить статью", use_container_width=True):
            st.session_state.page = "add_article"
            st.rerun()
    with col2:
        if st.button("🔍 Семантический поиск", use_container_width=True):
            st.session_state.page = "semantic_search"
            st.rerun()


def add_article_page():
    """Add article with PDF."""
    st.title("➕ Добавить статью (PDF)")

    # PDF file selection
    pdf_files = list(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        st.warning("PDF файлы не найдены в папке library/pdf/")
        return

    pdf_names = [f.name for f in pdf_files]
    selected_pdf = st.selectbox("Выберите PDF файл:", pdf_names)
    pdf_path = PDF_DIR / selected_pdf

    # PDF conversion
    with st.expander("⚙️ Настройки конвертации PDF"):
        col1, col2 = st.columns(2)
        with col1:
            header_crop_mm = st.slider("Отступ сверху (мм)", 0, 50, 25)
            header_crop = header_crop_mm * 2.834  # Convert mm to pt
        with col2:
            footer_crop_mm = st.slider("Отступ снизу (мм)", 0, 50, 25)
            footer_crop = footer_crop_mm * 2.834  # Convert mm to pt

        min_font_size = st.slider("Минимальный размер шрифта (pt)", 5, 15, 8)

        page_range_str = st.text_input(
            "Диапазон страниц (опционально)",
            placeholder="Например: 1-10, 15, 20-25",
            help="Оставьте пустым для обработки всех страниц",
        )

    # DOI input
    doi = st.text_input(
        "DOI (опционально)",
        placeholder="10.1234/example",
        help="Если указан, данные будут автоматически загружены из CrossRef",
    )

    # DOI search button
    doi_data = None
    if doi and st.button("🔍 Поиск по DOI"):
        with st.spinner("Поиск в CrossRef..."):
            try:
                from engine.create_bd import CrossRefClient

                crossref = CrossRefClient()
                work_data = crossref.fetch_by_doi(doi)

                if work_data:
                    st.success("Данные найдены!")
                    doi_data = work_data

                    # Show preview
                    authors = crossref.parse_authors(work_data)
                    year = crossref.parse_year(work_data)
                    volume, issue, pages = crossref.parse_volume_issue_pages(work_data)

                    st.info(f"""
                    **Найдено:**
                    - Авторы: {", ".join(str(a) for a in authors)}
                    - Название: {work_data.get("title", [""])[0]}
                    - Журнал: {work_data.get("container-title", [""])[0]}
                    - Год: {year}
                    """)
                else:
                    st.warning("Данные по DOI не найдены")
            except Exception as e:
                st.error(f"Ошибка поиска DOI: {e}")

    # Entry data form
    st.subheader("Данные публикации")

    # Initialize session state for form values
    if "article_title" not in st.session_state:
        st.session_state.article_title = ""
    if "article_source" not in st.session_state:
        st.session_state.article_source = ""
    if "article_year" not in st.session_state:
        st.session_state.article_year = 2024
    if "article_volume" not in st.session_state:
        st.session_state.article_volume = ""
    if "article_issue" not in st.session_state:
        st.session_state.article_issue = ""
    if "article_pages" not in st.session_state:
        st.session_state.article_pages = ""
    if "article_authors" not in st.session_state:
        st.session_state.article_authors = ""

    # Pre-fill from DOI if available
    if doi_data:
        from engine.create_bd import CrossRefClient

        crossref = CrossRefClient()
        authors = crossref.parse_authors(doi_data)
        default_authors = "\n".join(
            f"{a.last_name} {a.first_name}"
            + (f" {a.middle_name}" if a.middle_name else "")
            for a in authors
        )
        st.session_state.article_authors = default_authors
        st.session_state.article_title = doi_data.get("title", [""])[0]
        st.session_state.article_source = doi_data.get("container-title", [""])[0]
        st.session_state.article_year = crossref.parse_year(doi_data)
        (
            st.session_state.article_volume,
            st.session_state.article_issue,
            st.session_state.article_pages,
        ) = crossref.parse_volume_issue_pages(doi_data)

    with st.form("article_form"):
        col1, col2 = st.columns(2)

        with col1:
            authors_str = st.text_area(
                "Авторы (один на строку)",
                value=st.session_state.article_authors,
                placeholder="Фамилия Имя Отчество\nИванов Иван Иванович",
                help="Формат: Фамилия Имя [Отчество]",
            )
            title = st.text_input(
                "Название статьи*",
                value=st.session_state.article_title,
                placeholder="Название",
                key="article_title_input",
            )
            source = st.text_input(
                "Журнал*",
                value=st.session_state.article_source,
                placeholder="Название журнала",
                key="article_source_input",
            )

        with col2:
            year = st.number_input(
                "Год*",
                min_value=1900,
                max_value=2100,
                value=st.session_state.article_year,
            )
            volume = st.text_input(
                "Том", value=st.session_state.article_volume, placeholder="Опционально"
            )
            issue = st.text_input(
                "Номер", value=st.session_state.article_issue, placeholder="Опционально"
            )
            pages = st.text_input(
                "Страницы",
                value=st.session_state.article_pages,
                placeholder="Например: 45-67",
            )

        doc_type = st.selectbox(
            "Тип документа:",
            options=list(DocumentType),
            format_func=lambda x: {
                DocumentType.ARTICLE: "Статья",
                DocumentType.BOOK: "Книга",
                DocumentType.BOOK_CHAPTER: "Глава книги",
                DocumentType.PREPRINT: "Препринт",
                DocumentType.CONFERENCE: "Конференция",
                DocumentType.THESIS: "Диссертация",
                DocumentType.REPORT: "Отчет",
                DocumentType.OTHER: "Другое",
            }.get(x, x.value),
        )

        submitted = st.form_submit_button("💾 Сохранить", use_container_width=True)

        if submitted:
            # Strip whitespace from inputs
            title = title.strip() if title else ""
            source = source.strip() if source else ""

            if not title or not source:
                st.error("Название и журнал обязательны!")
                st.write(f"Отладка: title='{title}', source='{source}'")
                return

            # Parse authors
            authors = []
            for line in authors_str.strip().split("\n"):
                if line.strip():
                    try:
                        authors.append(Author.from_string(line.strip()))
                    except ValueError as e:
                        st.error(f"Ошибка в авторе '{line}': {e}")
                        return

            if not authors:
                st.error("Укажите хотя бы одного автора!")
                return

            # Convert PDF
            md_path = None
            try:
                from engine.pdf_converter import PDFConverter, PageRange

                with st.spinner("Конвертация PDF..."):
                    converter = PDFConverter(
                        header_crop=header_crop,
                        footer_crop=footer_crop,
                        min_font_size=min_font_size,
                    )
                    page_range = PageRange(page_range_str) if page_range_str else None
                    md_path = converter.convert(
                        pdf_path=pdf_path,
                        page_range=page_range,
                        output_path=MD_DIR / (pdf_path.stem + ".md"),
                    )
                st.success(f"PDF сконвертирован: {md_path.name}")
            except Exception as e:
                st.error(f"Ошибка конвертации: {e}")

            # Create entry
            entry_data = {
                "authors": authors,
                "title": title,
                "source": source,
                "year": year,
                "volume": volume or None,
                "issue": issue or None,
                "pages": pages or None,
                "doi": doi or None,
                "document_type": doc_type,
                "pdf_path": str(pdf_path),
                "text_content": str(md_path) if md_path else None,
                "text_extracted": md_path is not None,
            }

            try:
                entry = LiteratureEntry(**entry_data)
                entry_id = repository.add_entry(entry)
                st.success(f"✅ Запись сохранена с ID: {entry_id}")

                # Vectorize
                if md_path:
                    with st.spinner("Векторизация документа..."):
                        vectorizer = init_vectorizer()
                        if vectorizer:
                            try:
                                num_chunks = vectorizer.process_document(
                                    md_path, entry_id
                                )
                                st.success(f"✅ Векторизовано {num_chunks} чанков")
                            except Exception as e:
                                st.error(f"Ошибка векторизации: {e}")

            except Exception as e:
                st.error(f"Ошибка сохранения: {e}")


def add_book_page():
    """Add book page."""
    st.title("📖 Добавить книгу")

    # PDF file selection (outside form to avoid rerender issues)
    pdf_files = list(PDF_DIR.glob("*.pdf"))
    pdf_path = None
    md_path = None
    header_crop = 25 * 2.834  # default
    footer_crop = 25 * 2.834  # default
    min_font_size = 8  # default
    page_range_str = ""  # default

    if not pdf_files:
        st.warning("PDF файлы не найдены в папке library/pdf/")
    else:
        pdf_names = [f.name for f in pdf_files]
        selected_pdf = st.selectbox(
            "Выберите PDF файл (опционально):", ["Нет"] + pdf_names
        )
        if selected_pdf != "Нет":
            pdf_path = PDF_DIR / selected_pdf

            # PDF conversion settings (same as article page)
            with st.expander("⚙️ Настройки конвертации PDF", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    header_crop_mm = st.slider(
                        "Отступ сверху (мм)", 0, 50, 25, key="book_header"
                    )
                    header_crop = header_crop_mm * 2.834
                with col2:
                    footer_crop_mm = st.slider(
                        "Отступ снизу (мм)", 0, 50, 25, key="book_footer"
                    )
                    footer_crop = footer_crop_mm * 2.834

                min_font_size = st.slider(
                    "Минимальный размер шрифта (pt)", 5, 15, 8, key="book_font"
                )

                page_range_str = st.text_input(
                    "Диапазон страниц (опционально)",
                    placeholder="Например: 1-10, 15, 20-25",
                    help="Оставьте пустым для обработки всех страниц",
                    key="book_pages",
                )

    with st.form("book_form"):
        st.subheader("Данные книги")

        col1, col2 = st.columns(2)

        with col1:
            authors_str = st.text_area(
                "Авторы (один на строку)*",
                placeholder="Фамилия Имя\nИванов Иван",
                help="Формат: Фамилия Имя [Отчество]",
            )
            title = st.text_input("Название книги*", placeholder="Название")
            publisher = st.text_input("Издательство*", placeholder="Издательство")

        with col2:
            year = st.number_input(
                "Год издания*", min_value=1900, max_value=2100, value=2024
            )
            city = st.text_input("Город", placeholder="Москва")
            pages = st.text_input("Количество страниц", placeholder="Опционально")
            isbn = st.text_input("ISBN", placeholder="Опционально")

        doi = st.text_input("DOI", placeholder="Опционально")

        submitted = st.form_submit_button(
            "💾 Сохранить книгу", use_container_width=True
        )

        if submitted:
            # Parse authors
            authors = []
            for line in authors_str.strip().split("\n"):
                if line.strip():
                    try:
                        authors.append(Author.from_string(line.strip()))
                    except ValueError as e:
                        st.error(f"Ошибка в авторе '{line}': {e}")
                        return

            if not authors:
                st.error("Укажите хотя бы одного автора!")
                return

            if not title or not publisher:
                st.error("Название и издательство обязательны!")
                return

            # Convert PDF if provided
            md_path = None
            if pdf_path:
                try:
                    from engine.pdf_converter import PDFConverter, PageRange

                    with st.spinner("Конвертация PDF..."):
                        converter = PDFConverter(
                            header_crop=header_crop,
                            footer_crop=footer_crop,
                            min_font_size=min_font_size,
                        )
                        page_range = (
                            PageRange(page_range_str) if page_range_str else None
                        )
                        md_path = converter.convert(
                            pdf_path=pdf_path,
                            page_range=page_range,
                            output_path=MD_DIR / (pdf_path.stem + ".md"),
                        )
                    st.success(f"PDF сконвертирован: {md_path.name}")
                except Exception as e:
                    st.error(f"Ошибка конвертации: {e}")

            # Create entry
            entry_data = {
                "authors": authors,
                "title": title,
                "source": publisher,
                "year": year,
                "publisher": publisher,
                "city": city or None,
                "pages": pages or None,
                "isbn": isbn or None,
                "doi": doi or None,
                "document_type": DocumentType.BOOK,
                "pdf_path": str(pdf_path) if pdf_path else None,
                "text_content": str(md_path) if md_path else None,
                "text_extracted": md_path is not None,
            }

            try:
                entry = LiteratureEntry(**entry_data)
                entry_id = repository.add_entry(entry)
                st.success(f"✅ Книга сохранена с ID: {entry_id}")

                # Vectorize
                if md_path:
                    with st.spinner("Векторизация документа..."):
                        vectorizer = init_vectorizer()
                        if vectorizer:
                            try:
                                num_chunks = vectorizer.process_document(
                                    md_path, entry_id
                                )
                                st.success(f"✅ Векторизовано {num_chunks} чанков")
                            except Exception as e:
                                st.error(f"Ошибка векторизации: {e}")

            except Exception as e:
                st.error(f"Ошибка сохранения: {e}")


def search_metadata_page():
    """Search by metadata page."""
    st.title("🔍 Поиск по метаданным")

    search_type = st.selectbox(
        "Тип поиска:",
        ["По названию", "По автору", "По году", "По источнику", "По DOI", "Все записи"],
    )

    query = None
    if search_type == "По названию":
        query = st.text_input("Часть названия:")
    elif search_type == "По автору":
        query = st.text_input("Фамилия автора:")
    elif search_type == "По году":
        query = st.number_input("Год:", min_value=1900, max_value=2100, value=2024)
    elif search_type == "По источнику":
        query = st.text_input("Название журнала/издательства:")
    elif search_type == "По DOI":
        query = st.text_input("DOI:")

    if st.button("🔍 Искать", use_container_width=True) or search_type == "Все записи":
        with st.spinner("Поиск..."):
            if search_type == "По названию":
                results = repository.search_by_title(query) if query else []
            elif search_type == "По автору":
                results = repository.search_by_author(query) if query else []
            elif search_type == "По году":
                results = repository.search_by_year(int(query)) if query else []
            elif search_type == "По источнику":
                results = repository.search_by_source(query) if query else []
            elif search_type == "По DOI":
                result = repository.get_by_doi(query) if query else None
                results = [result] if result else []
            else:  # Все записи
                results = repository.get_all(limit=1000)

        if not results:
            st.info("Записи не найдены")
            return

        st.success(f"Найдено: {len(results)} записей")

        for entry in results:
            with st.expander(
                f"{entry.title[:80]}..." if len(entry.title) > 80 else entry.title
            ):
                display_entry(entry, show_delete=True)


def display_entry(entry, show_delete=False):
    """Display single entry."""
    try:
        authors_data = json.loads(entry.authors)
        authors_str = ", ".join(
            f"{a.get('last_name', '')} {a.get('first_name', '')[0]}."
            for a in authors_data
        )
    except:
        authors_str = "(ошибка парсинга)"

    col1, col2 = st.columns(2)

    with col1:
        st.write(f"**Авторы:** {authors_str}")
        st.write(f"**Название:** {entry.title}")
        st.write(f"**Источник:** {entry.source}")
        st.write(f"**Год:** {entry.year}")

    with col2:
        if entry.volume:
            st.write(f"**Том:** {entry.volume}")
        if entry.issue:
            st.write(f"**Номер:** {entry.issue}")
        if entry.pages:
            st.write(f"**Страницы:** {entry.pages}")
        if entry.doi:
            st.write(f"**DOI:** {entry.doi}")
        st.write(f"**Тип:** {entry.document_type}")

    # Citations
    try:
        model_entry = db_entry_to_model(entry)
        st.divider()
        st.write("**APA:**")
        st.code(model_entry.format_apa(), language=None)
        st.write("**ГОСТ:**")
        st.code(model_entry.format_gost(), language=None)
    except Exception:
        pass

    if entry.text_content:
        st.divider()
        st.write(f"**Текст:** {entry.text_content}")

    # Add/Update PDF section
    st.divider()
    with st.expander("📎 Добавить/Обновить PDF"):
        add_pdf_to_entry(entry)

    # Delete button
    if show_delete:
        st.divider()
        # Use a unique key for each entry's delete section
        delete_section_key = f"delete_section_{entry.id}"

        if delete_section_key not in st.session_state:
            st.session_state[delete_section_key] = False

        if not st.session_state[delete_section_key]:
            if st.button(
                "🗑️ Удалить", key=f"delete_{entry.id}", use_container_width=True
            ):
                st.session_state[delete_section_key] = True
                st.rerun()
        else:
            # Show confirmation dialog
            st.warning(f"Удалить запись '{entry.title[:50]}...'?")
            col1, col2 = st.columns(2)
            with col1:
                if st.button(
                    "✅ Да, удалить",
                    key=f"confirm_{entry.id}",
                    use_container_width=True,
                ):
                    with st.spinner("Удаление..."):
                        try:
                            # Delete from vector store first
                            try:
                                from engine.vector_store import VectorStore

                                store = VectorStore()
                                store.connect()
                                store.delete_by_source_id(entry.id)
                                st.success("Векторные данные удалены")
                            except Exception as ve:
                                st.warning(f"Векторы: {ve}")

                            # Delete from SQL
                            if repository.delete_by_id(entry.id):
                                st.success("Запись удалена из БД!")
                                st.session_state[delete_section_key] = False
                                st.rerun()
                            else:
                                st.error("Не удалось удалить из БД")
                        except Exception as e:
                            st.error(f"Ошибка: {e}")
            with col2:
                if st.button(
                    "❌ Отмена", key=f"cancel_{entry.id}", use_container_width=True
                ):
                    st.session_state[delete_section_key] = False
                    st.rerun()


def add_pdf_to_entry(entry):
    """Add or update PDF for existing entry."""
    import os

    # Initialize session state for PDF processing
    process_key = f"process_pdf_{entry.id}"
    if process_key not in st.session_state:
        st.session_state[process_key] = False

    # Check if entry already has PDF
    has_existing_pdf = entry.pdf_path and os.path.exists(entry.pdf_path)

    if has_existing_pdf:
        st.info(f"Текущий PDF: {entry.pdf_path}")
        if st.checkbox("Заменить существующий PDF", key=f"replace_pdf_{entry.id}"):
            has_existing_pdf = False

    if not has_existing_pdf:
        # File uploader
        uploaded_file = st.file_uploader(
            "Загрузите PDF файл",
            type=["pdf"],
            key=f"pdf_uploader_{entry.id}",
        )

        if uploaded_file is not None:
            # PDF conversion settings
            with st.expander("⚙️ Настройки конвертации PDF", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    header_crop_mm = st.slider(
                        "Отступ сверху (мм)", 0, 50, 25, key=f"pdf_header_{entry.id}"
                    )
                    header_crop = header_crop_mm * 2.834  # Convert mm to pt
                with col2:
                    footer_crop_mm = st.slider(
                        "Отступ снизу (мм)", 0, 50, 25, key=f"pdf_footer_{entry.id}"
                    )
                    footer_crop = footer_crop_mm * 2.834  # Convert mm to pt

                min_font_size = st.slider(
                    "Минимальный размер шрифта (pt)",
                    5,
                    15,
                    8,
                    key=f"pdf_font_{entry.id}",
                )

                page_range_str = st.text_input(
                    "Диапазон страниц (опционально)",
                    placeholder="Например: 1-10, 15, 20-25",
                    help="Оставьте пустым для обработки всех страниц",
                    key=f"pdf_pages_{entry.id}",
                )

            if st.button("🚀 Начать обработку", key=f"btn_process_pdf_{entry.id}"):
                st.session_state[process_key] = True
                st.rerun()

            # Execute processing if triggered
            if st.session_state[process_key]:
                with st.spinner("Обработка PDF..."):
                    # Save uploaded file
                    pdf_filename = f"{entry.id}_{uploaded_file.name}"
                    pdf_path = PDF_DIR / pdf_filename

                    try:
                        # Step 1: Delete old vectors if they exist
                        if entry.text_extracted:
                            try:
                                from engine.vector_store import VectorStore

                                store = VectorStore()
                                store.connect()
                                store.delete_by_source_id(entry.id)
                                st.info("Старые векторные данные удалены")
                            except Exception as ve:
                                st.warning(f"Не удалось удалить старые векторы: {ve}")

                        # Step 2: Delete old PDF and MD files if they exist
                        if entry.pdf_path and os.path.exists(entry.pdf_path):
                            try:
                                os.remove(entry.pdf_path)
                                st.info(f"Старый PDF удален: {entry.pdf_path}")
                            except Exception as fe:
                                st.warning(f"Не удалось удалить старый PDF: {fe}")

                        if entry.text_content and os.path.exists(entry.text_content):
                            try:
                                os.remove(entry.text_content)
                                st.info(f"Старый MD удален: {entry.text_content}")
                            except Exception as fe:
                                st.warning(f"Не удалось удалить старый MD: {fe}")

                        # Step 3: Save new PDF
                        with open(pdf_path, "wb") as f:
                            f.write(uploaded_file.getvalue())
                        st.success(f"Новый PDF сохранен: {pdf_path.name}")

                        # Step 4: Convert PDF to Markdown
                        from engine.pdf_converter import PDFConverter, PageRange

                        with st.spinner("Конвертация PDF в Markdown..."):
                            converter = PDFConverter(
                                header_crop=header_crop,
                                footer_crop=footer_crop,
                                min_font_size=min_font_size,
                            )
                            page_range = (
                                PageRange(page_range_str) if page_range_str else None
                            )
                            md_path = converter.convert(
                                pdf_path=pdf_path,
                                page_range=page_range,
                                output_path=MD_DIR / (pdf_path.stem + ".md"),
                            )
                        st.success(f"PDF сконвертирован: {md_path.name}")

                        # Step 5: Update database
                        entry_data = {
                            "pdf_path": str(pdf_path),
                            "text_content": str(md_path),
                            "text_extracted": True,
                        }

                        if repository.update_entry(entry.id, **entry_data):
                            st.success("База данных обновлена!")

                            # Step 6: Vectorize new content
                            with st.spinner("Векторизация документа..."):
                                vectorizer = init_vectorizer()
                                if vectorizer:
                                    try:
                                        num_chunks = vectorizer.process_document(
                                            md_path, entry.id
                                        )
                                        st.success(
                                            f"✅ Векторизовано {num_chunks} чанков"
                                        )
                                    except Exception as e:
                                        st.error(f"Ошибка векторизации: {e}")
                        else:
                            st.error("Не удалось обновить запись в базе данных")

                        # Reset session state
                        st.session_state[process_key] = False
                        st.success("✅ Обработка завершена! Обновите страницу.")

                    except Exception as e:
                        st.error(f"Ошибка обработки PDF: {e}")
                        import traceback

                        st.error(traceback.format_exc())
                        st.session_state[process_key] = False


def semantic_search_page():
    """Semantic search page."""
    st.title("🧠 Семантический поиск")

    # Check if semantic search is available
    try:
        from engine.semantic_search import SemanticSearchEngine

        semantic_available = True
    except ImportError as e:
        semantic_available = False
        st.error(f"Модуль семантического поиска недоступен: {e}")
        st.info(
            "Установите зависимости: pip install chonkie qdrant-client sentence-transformers"
        )
        return

    # Initialize engine
    if "search_engine" not in st.session_state:
        with st.spinner("Инициализация поискового движка..."):
            try:
                engine = SemanticSearchEngine()
                vectorizer = init_vectorizer()
                if vectorizer:
                    engine.vectorizer = vectorizer
                    engine.store = vectorizer.store
                    engine.embedder = vectorizer.embedder
                    engine._initialized = True
                else:
                    engine.initialize()
                st.session_state.search_engine = engine
            except Exception as e:
                st.error(f"Ошибка инициализации: {e}")
                return

    engine = st.session_state.search_engine

    # Show stats
    stats = engine.get_stats()
    st.info(
        f"Векторных чанков: {stats.get('total_chunks', 0)} | Устройство: {stats.get('device', 'N/A')}"
    )

    # Search form
    query = st.text_area(
        "Поисковый запрос:",
        placeholder="Опишите что вы ищете...",
        help="Например: 'влияние социальных сетей на ментальное здоровье подростков'",
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        use_advanced = st.toggle(
            "LLM + RRF",
            value=True,
            help="Использовать Query Translation + HyDE + RRF (медленнее, но качественнее)",
        )
    with col2:
        top_k = st.slider("Количество результатов:", 1, 10, 5)

    if st.button("🔍 Искать", use_container_width=True) and query:
        progress_container = st.empty()

        def progress_callback(msg):
            progress_container.info(msg)

        with st.spinner("Поиск..."):
            try:
                results = engine.search(
                    query=query,
                    top_k=top_k,
                    use_advanced=use_advanced,
                    progress_callback=progress_callback,
                )

                if not results:
                    st.warning("Результаты не найдены")
                    return

                progress_container.empty()
                st.success(f"Найдено: {len(results)} результатов")

                for i, result in enumerate(results, 1):
                    citation = result.format_citation()
                    with st.expander(f"{i}. {citation[:100]}..."):
                        st.write(f"**Цитата:** {citation}")
                        st.write(f"**Релевантность:** {result.score:.4f}")
                        st.write(f"**Страница:** {result.page_number}")
                        st.write(f"**Текст:**")
                        st.write(
                            result.chunk_text[:500] + "..."
                            if len(result.chunk_text) > 500
                            else result.chunk_text
                        )

            except Exception as e:
                st.error(f"Ошибка поиска: {e}")
                import traceback

                st.code(traceback.format_exc())


def all_entries_page():
    """Show all entries page."""
    st.title("📋 Все записи")

    entries = repository.get_all(limit=1000)

    if not entries:
        st.info("База данных пуста")
        return

    st.write(f"Всего записей: {len(entries)}")

    # Filter by type
    doc_types = list(set(e.document_type for e in entries))
    selected_type = st.multiselect(
        "Фильтр по типу:",
        options=doc_types,
        default=doc_types,
    )

    filtered = [e for e in entries if e.document_type in selected_type]

    for entry in filtered:
        with st.expander(
            f"[{entry.document_type.upper()}] {entry.title[:60]}..."
            if len(entry.title) > 60
            else f"[{entry.document_type.upper()}] {entry.title}"
        ):
            # Show citation first
            try:
                model_entry = db_entry_to_model(entry)
                st.write(f"**APA:** {model_entry.format_apa()}")
            except Exception:
                pass
            display_entry(entry, show_delete=True)


def main():
    """Main Streamlit app."""
    page = sidebar()

    if page == "Главная":
        home_page()
    elif page == "Добавить статью (PDF)":
        add_article_page()
    elif page == "Добавить книгу":
        add_book_page()
    elif page == "Поиск по метаданным":
        search_metadata_page()
    elif page == "Семантический поиск":
        semantic_search_page()
    elif page == "Все записи":
        all_entries_page()


if __name__ == "__main__":
    main()

"""
Модуль для конвертации PDF в Markdown с использованием pymupdf4llm.
Включает алгоритм очистки от колонтитулов, сносок и разрывов строк.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

try:
    import fitz  # PyMuPDF
    import pymupdf4llm

    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

BASE_DIR = Path(__file__).parent.parent  # Go up from engine/ to root
LIBRARY_DIR = BASE_DIR / "library"

DEFAULT_HEADER_CROP = 70  # Увеличили для лучшей обрезки верхних колонтитулов
DEFAULT_FOOTER_CROP = 70  # Увеличили для лучшей обрезки нижних колонтитулов
DEFAULT_MIN_FONT_SIZE = 8.0  # Увеличили порог для сносок


class PageRange:
    """Класс для работы с диапазонами страниц."""

    def __init__(self, range_str: str):
        self.pages: set[int] = set()
        self._parse(range_str)

    def _parse(self, range_str: str) -> None:
        if not range_str or range_str.strip() == "":
            return

        parts = range_str.split(",")
        for part in parts:
            part = part.strip()
            if "-" in part:
                start, end = part.split("-", 1)
                start = int(start.strip())
                end = int(end.strip())
                self.pages.update(range(start, end + 1))
            else:
                self.pages.add(int(part.strip()))

    def __contains__(self, page_num: int) -> bool:
        if not self.pages:
            return True
        return page_num in self.pages

    def is_empty(self) -> bool:
        return len(self.pages) == 0

    def get_pymupdf_pages(self) -> Optional[list[int]]:
        if not self.pages:
            return None
        return [p - 1 for p in sorted(self.pages)]

    def __str__(self) -> str:
        if not self.pages:
            return "all"

        sorted_pages = sorted(self.pages)
        ranges: list[str] = []
        start = sorted_pages[0]
        end = sorted_pages[0]

        for page in sorted_pages[1:]:
            if page == end + 1:
                end = page
            else:
                if start == end:
                    ranges.append(str(start))
                else:
                    ranges.append(f"{start}-{end}")
                start = end = page

        if start == end:
            ranges.append(str(start))
        else:
            ranges.append(f"{start}-{end}")

        return ", ".join(ranges)


class PDFConverter:
    """Конвертер PDF в Markdown с очисткой."""

    def __init__(
        self,
        header_crop: float = DEFAULT_HEADER_CROP,
        footer_crop: float = DEFAULT_FOOTER_CROP,
        min_font_size: float = DEFAULT_MIN_FONT_SIZE,
    ):
        if not PYMUPDF_AVAILABLE:
            raise ImportError(
                "pymupdf4llm не установлен. Установите: pip install pymupdf4llm"
            )
        self.header_crop = header_crop
        self.footer_crop = footer_crop
        self.min_font_size = min_font_size

    def convert(
        self,
        pdf_path: Path,
        page_range: Optional[PageRange] = None,
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Конвертирует PDF в Markdown с фильтрацией колонтитулов и сносок.
        Использует пост-обработку markdown вместо предварительной очистки PDF.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF файл не найден: {pdf_path}")

        if output_path is None:
            output_path = pdf_path.with_suffix(".md")
        output_path = Path(output_path)

        # Конвертируем страницы по одной для лучшего контроля
        pages = page_range.get_pymupdf_pages() if page_range else None

        doc = fitz.open(str(pdf_path))
        all_pages_text = []

        for page_num in range(len(doc)):
            if pages is not None and page_num not in pages:
                continue

            # Получаем markdown для одной страницы
            try:
                page_md = pymupdf4llm.to_markdown(
                    str(pdf_path),
                    pages=[page_num],
                    show_progress=False,
                )
            except Exception:
                continue

            # Анализируем страницу для фильтрации
            page = doc[page_num]
            filtered_md = self._filter_page_content(page, page_md)

            if filtered_md.strip():
                all_pages_text.append(filtered_md)

        doc.close()

        # Объединяем все страницы
        full_text = "\n\n".join(all_pages_text)

        # Сшиваем разорванные строки
        full_text = self._join_broken_lines(full_text)

        # Удаляем переносы слов с дефисом
        full_text = full_text.replace("- ", "")

        # Удаляем мягкие переносы
        full_text = self._remove_soft_hyphens(full_text)

        # Финальная очистка
        full_text = self._final_cleanup(full_text)

        output_path.write_text(full_text, encoding="utf-8")

        return output_path

    def _filter_page_content(self, page: fitz.Page, markdown_text: str) -> str:
        """Фильтрует контент страницы на основе позиций и размеров шрифта."""
        page_height = page.rect.height
        page_width = page.rect.width

        # Получаем словари с информацией о тексте
        text_dict = page.get_text("dict")

        # Зоны для обрезки
        header_zone = self.header_crop
        footer_zone = page_height - self.footer_crop

        # Сначала определяем основной размер шрифта на странице
        all_font_sizes = []
        for block in text_dict.get("blocks", []):
            if "lines" not in block:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    all_font_sizes.append(span["size"])

        if all_font_sizes:
            all_font_sizes.sort()
            main_font_size = all_font_sizes[len(all_font_sizes) // 2]  # Медиана
            min_acceptable_font = max(self.min_font_size, main_font_size * 0.75)
        else:
            main_font_size = 11
            min_acceptable_font = self.min_font_size

        # Собираем текст с информацией о позиции и размере
        text_blocks = []
        for block in text_dict.get("blocks", []):
            if "lines" not in block:
                continue

            block_y0 = block["bbox"][1]
            block_y1 = block["bbox"][3]
            block_x0 = block["bbox"][0]

            # Пропускаем колонтитулы по позиции (строгая проверка)
            if block_y1 < header_zone or block_y0 > footer_zone:
                continue

            # Проверяем размер шрифта в блоке
            block_font_sizes = []
            for line in block["lines"]:
                for span in line["spans"]:
                    block_font_sizes.append(span["size"])

            if block_font_sizes:
                avg_font_size = sum(block_font_sizes) / len(block_font_sizes)
                max_font_size = max(block_font_sizes)

                # Пропускаем если средний ИЛИ максимальный размер слишком мал
                if (
                    avg_font_size < min_acceptable_font
                    and max_font_size < min_acceptable_font
                ):
                    continue

                # Дополнительная проверка: если блок очень маленький и внизу - скорее всего сноска
                if (
                    block_y0 > footer_zone - 30
                    and avg_font_size < main_font_size * 0.85
                ):
                    continue

            # Извлекаем текст блока
            block_text = ""
            for line in block["lines"]:
                for span in line["spans"]:
                    block_text += span["text"]
                block_text += " "

            block_text = block_text.strip()

            # Фильтруем по содержимому (эвристики)
            if self._is_likely_footer_or_header(block_text):
                continue

            if block_text:
                text_blocks.append(
                    {
                        "text": block_text,
                        "y": block_y0,
                        "font_size": avg_font_size if block_font_sizes else 11,
                    }
                )

        # Восстанавливаем порядок блоков по вертикали
        text_blocks.sort(key=lambda x: x["y"])

        # Формируем текст
        lines = [b["text"] for b in text_blocks]
        return "\n".join(lines)

    def _is_likely_footer_or_header(self, text: str) -> bool:
        """Эвристики для определения колонтитулов по тексту."""
        text = text.strip()

        # Пустой текст
        if not text:
            return True

        # Только цифры (номер страницы)
        if re.match(r"^\d+$", text):
            return True

        # Номер страницы + текст (колонтитул)
        if re.match(r"^\d+\s+[А-ЯA-Z]", text) and len(text) < 150:
            return True

        # DOI
        if text.startswith("DOI:") and len(text) < 60:
            return True

        # Email
        if "@" in text and len(text) < 150:
            return True

        # Короткий текст с названием журнала и номерами
        if len(text) < 100 and any(
            kw in text.lower() for kw in ["journal", "журнал", "vol.", "том", "№"]
        ):
            return True

        # Типичные паттерны колонтитулов: Автор • Название...
        if re.match(r"^\d*\s*[А-Я][а-я]+\s*[•·]\s*[\"«]", text):
            return True

        # Сноски (начинаются с цифры или символа сноски)
        if re.match(r"^[\d\*†‡§¶]\s", text) and len(text) < 300:
            return True

        # Короткая строка с копирайтом
        if "©" in text and len(text) < 100:
            return True

        return False

    def _join_broken_lines(self, text: str) -> str:
        """Сшивает строки, разорванные переносом страницы."""
        lines = text.split("\n")
        result = []
        current_paragraph = ""

        # Символы мягкого переноса
        soft_hyphens = [
            "\u00ad",
            "\u2010",
            "\u2011",
        ]  # мягкий перенос, дефис, неразрывный дефис

        for line in lines:
            line = line.strip()

            if not line:
                if current_paragraph:
                    result.append(current_paragraph)
                    current_paragraph = ""
                continue

            # Заголовки markdown сохраняем отдельно
            if line.startswith("#"):
                if current_paragraph:
                    result.append(current_paragraph)
                    current_paragraph = ""
                result.append(line)
                continue

            # Обрабатываем переносы
            if current_paragraph:
                # Проверяем мягкий перенос в конце предыдущей строки
                has_soft_hyphen = any(
                    current_paragraph.endswith(h) for h in soft_hyphens
                )

                if has_soft_hyphen:
                    # Убираем мягкий перенос и склеиваем
                    for h in soft_hyphens:
                        if current_paragraph.endswith(h):
                            current_paragraph = current_paragraph[:-1]
                            break
                    current_paragraph += line
                elif current_paragraph.endswith("-"):
                    # Обычный дефис в конце
                    current_paragraph = current_paragraph[:-1] + line
                elif line[0].islower() and not current_paragraph[-1] in ".!?;:":
                    # Строка начинается со строчной = продолжение предложения
                    current_paragraph += " " + line
                elif (
                    not current_paragraph[-1] in ".!?;:"
                    and len(current_paragraph) < 150
                ):
                    # Строка не заканчивается знаком препинания - вероятно разрыв
                    current_paragraph += " " + line
                else:
                    result.append(current_paragraph)
                    current_paragraph = line
            else:
                current_paragraph = line

        if current_paragraph:
            result.append(current_paragraph)

        return "\n\n".join(result)

    def _final_cleanup(self, text: str) -> str:
        """Финальная очистка текста."""
        # Удаляем повторяющиеся пустые строки
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Удаляем паттерны колонтитулов
        lines = text.split("\n")
        cleaned_lines = []

        for line in lines:
            line = line.strip()

            # Пропускаем строки с чистыми номерами (номера страниц)
            if re.match(r"^\d+$", line):
                continue

            # Пропускаем строки с DOI в начале
            if line.startswith("DOI:") and len(line) < 50:
                continue

            # Пропускаем короткие строки с email
            if "@" in line and len(line) < 100:
                continue

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines)

    def _remove_soft_hyphens(self, text: str) -> str:
        """Удаляет мягкие переносы из текста и склеивает разорванные слова."""
        # Символы мягкого переноса
        soft_hyphens = ["\u00ad", "\u2010", "\u2011", "\u200b"]

        for hyphen in soft_hyphens:
            text = text.replace(hyphen, "")

        # Склеиваем слова, разорванные переносом с переносом строки
        text = re.sub(r"(\w)\s*[-\u00AD\u2010\u2011]?\s*\n\s*(\w)", r"\1\2", text)

        return text

    def _fix_broken_words(self, text: str) -> str:
        """
        Исправляет слова, разорванные пробелами внутри строки.
        Обрабатывает только специфические паттерны, которые точно являются разорванными словами.
        """
        # Только приставки, которые почти никогда не встречаются как отдельные слова
        # или встречаются только в составе сложных слов
        safe_prefixes = [
            "при",
            "пре",
            "про",
            "под",
            "пред",
            "пере",
            "над",
            "недо",
            "за",
            "со",
            "съ",
            "воз",
            "вос",
            "вз",
            "вс",
            "низ",
            "нис",
            "из",
            "изо",
            "ис",
            "раз",
            "рас",
            "разо",
            "через",
            "чере",
            "черес",
            "чрез",
            "чрес",
            "без",
            "бес",
            "безо",
        ]

        # Обрабатываем только безопасные приставки
        # и только если после них идет буква (не пробел, не пунктуация)
        for prefix in safe_prefixes:
            # Шаблон: приставка + пробел + продолжение слова (минимум 3 буквы)
            pattern = rf"\b{prefix}\s+([а-яё]{{3,}})"
            replacement = rf"{prefix}\1"
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        return text

    def get_page_count(self, pdf_path: Path) -> int:
        """Возвращает количество страниц в PDF."""
        doc = fitz.open(str(pdf_path))
        count = len(doc)
        doc.close()
        return count

    def suggest_crop_settings(self, pdf_path: Path, sample_pages: int = 3) -> dict:
        """Анализирует PDF и предлагает настройки обрезки."""
        doc = fitz.open(str(pdf_path))
        total_pages = len(doc)

        all_font_sizes = []
        top_texts = []
        bottom_texts = []

        for i in range(min(sample_pages, total_pages)):
            page = doc[i]
            page_height = page.rect.height

            text_dict = page.get_text("dict")

            for block in text_dict.get("blocks", []):
                if "lines" not in block:
                    continue

                y0, y1 = block["bbox"][1], block["bbox"][3]

                # Собираем размеры шрифтов
                for line in block["lines"]:
                    for span in line["spans"]:
                        all_font_sizes.append(span["size"])

                # Текст в верхней части
                if y0 < page_height * 0.2:
                    text = ""
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text += span["text"]
                    top_texts.append({"y": y0, "text": text[:50]})

                # Текст в нижней части
                if y1 > page_height * 0.8:
                    text = ""
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text += span["text"]
                    bottom_texts.append({"y": y1, "text": text[:50]})

        doc.close()

        if all_font_sizes:
            font_sizes_sorted = sorted(all_font_sizes)
            n = len(font_sizes_sorted)
            main_font_size = font_sizes_sorted[n // 2]
            min_main_font = main_font_size * 0.7
        else:
            main_font_size = 11
            min_main_font = 8

        # Определяем отступы на основе позиций текста
        header_crop = 50
        footer_crop = 50

        if top_texts:
            # Находим нижнюю границу верхних блоков
            max_y = max(t["y"] for t in top_texts)
            if max_y < 60:
                header_crop = int(max_y) + 15

        if bottom_texts:
            page_height = 842  # A4
            min_y = min(b["y"] for b in bottom_texts)
            if min_y > page_height - 60:
                footer_crop = int(page_height - min_y) + 15

        return {
            "suggested_header_crop": header_crop,
            "suggested_footer_crop": footer_crop,
            "suggested_min_font_size": round(min_main_font, 1),
            "main_font_size": round(main_font_size, 1),
        }


def convert_pdf_to_markdown(
    pdf_path: Path | str,
    page_range_str: Optional[str] = None,
    output_path: Optional[Path | str] = None,
    header_crop: float = DEFAULT_HEADER_CROP,
    footer_crop: float = DEFAULT_FOOTER_CROP,
    min_font_size: float = DEFAULT_MIN_FONT_SIZE,
) -> Path:
    """Упрощенная функция для конвертации PDF в Markdown."""
    converter = PDFConverter(header_crop, footer_crop, min_font_size)
    page_range = PageRange(page_range_str) if page_range_str else None

    return converter.convert(
        pdf_path=Path(pdf_path),
        page_range=page_range,
        output_path=Path(output_path) if output_path else None,
    )


def interactive_convert(
    ui,
    pdf_path: Path,
    default_output: Optional[Path] = None,
) -> Optional[Path]:
    """Интерактивная конвертация PDF."""
    converter = PDFConverter()

    try:
        total_pages = converter.get_page_count(pdf_path)
        ui.display_message(f"\nPDF файл: {pdf_path.name}")
        ui.display_message(f"Всего страниц: {total_pages}")
    except Exception as e:
        ui.display_message(f"Не удалось определить количество страниц: {e}")
        total_pages = None

    # Предлагаем настройки
    ui.display_message("\nАнализ PDF для определения оптимальных настроек...")
    try:
        suggestions = converter.suggest_crop_settings(pdf_path)
        ui.display_message(f"Основной размер шрифта: {suggestions['main_font_size']}pt")
        ui.display_message(
            f"Рекомендуемый отступ сверху: {suggestions['suggested_header_crop']}pt"
        )
        ui.display_message(
            f"Рекомендуемый отступ снизу: {suggestions['suggested_footer_crop']}pt"
        )
        ui.display_message(
            f"Минимальный размер шрифта: {suggestions['suggested_min_font_size']}pt"
        )
    except Exception as e:
        ui.display_message(f"Не удалось проанализировать PDF: {e}")
        suggestions = None

    if ui.confirm("Использовать рекомендуемые настройки?"):
        if suggestions:
            converter = PDFConverter(
                header_crop=suggestions["suggested_header_crop"],
                footer_crop=suggestions["suggested_footer_crop"],
                min_font_size=suggestions["suggested_min_font_size"],
            )
    else:
        header = ui.get_input("Отступ сверху", "50")
        footer = ui.get_input("Отступ снизу", "50")
        min_font = ui.get_input("Минимальный размер шрифта", "7")

        try:
            converter = PDFConverter(
                header_crop=float(header),
                footer_crop=float(footer),
                min_font_size=float(min_font),
            )
        except ValueError:
            ui.display_message("Неверные значения, используются настройки по умолчанию")

    # Запрашиваем диапазон страниц
    ui.display_message("\nВведите диапазон страниц с текстом статьи:")
    ui.display_message("  Форматы: '1-10', '1,3,5', '1-5,8,10-12'")

    if total_pages:
        range_str = ui.get_input(f"Страницы (1-{total_pages})", "")
    else:
        range_str = ui.get_input("Страницы", "")

    page_range = PageRange(range_str) if range_str else None

    if page_range and not page_range.is_empty():
        ui.display_message(f"Выбраны страницы: {page_range}")
    else:
        ui.display_message("Обрабатываются все страницы")

    if default_output is None:
        default_output = pdf_path.with_suffix(".md")

    output_str = ui.get_input(f"Путь для сохранения", str(default_output))
    output_path = Path(output_str)

    ui.display_message(f"\nКонвертация {pdf_path.name}...")
    try:
        result_path = converter.convert(
            pdf_path=pdf_path,
            page_range=page_range,
            output_path=output_path,
        )
        ui.display_message(f"✓ Сохранено: {result_path}")
        return result_path
    except Exception as e:
        ui.display_message(f"✗ Ошибка конвертации: {e}")
        import traceback

        ui.display_message(traceback.format_exc())
        return None


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Использование: python pdf_converter.py <pdf_file> [page_range]")
        sys.exit(1)

    pdf_file = Path(sys.argv[1])
    page_range = sys.argv[2] if len(sys.argv) > 2 else None

    output = convert_pdf_to_markdown(pdf_file, page_range)
    print(f"Сохранено: {output}")

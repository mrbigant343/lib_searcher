@echo off
echo ==========================================
echo  Запуск Streamlit из .lib_searcher_env
echo ==========================================
echo.

REM Activate virtual environment
if exist ".lib_searcher_env\Scripts\activate.bat" (
    call .lib_searcher_env\Scripts\activate.bat
) else (
    echo ОШИБКА: Не найдено виртуальное окружение .lib_searcher_env
    echo Убедитесь, что папка .lib_searcher_env существует
    pause
    exit /b 1
)

echo Окружение активировано: %VIRTUAL_ENV%
echo.

REM Check if streamlit is installed
python -c "import streamlit" 2>nul
if errorlevel 1 (
    echo Streamlit не установлен. Устанавливаю...
    pip install streamlit
)

REM Check semantic search dependencies
echo Проверка зависимостей...
python -c "import chonkie; import qdrant_client; import sentence_transformers" 2>nul
if errorlevel 1 (
    echo Установка зависимостей для семантического поиска...
    pip install chonkie qdrant-client sentence-transformers
)

echo.
echo Запуск Streamlit...
echo ==========================================
streamlit run main.py

pause

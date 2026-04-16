#!/bin/bash

echo "=========================================="
echo "  Запуск Streamlit из .lib_searcher_env"
echo "=========================================="
echo ""

# Activate virtual environment
if [ -f ".lib_searcher_env/bin/activate" ]; then
    source .lib_searcher_env/bin/activate
elif [ -f ".lib_searcher_env/Scripts/activate" ]; then
    source .lib_searcher_env/Scripts/activate
else
    echo "ОШИБКА: Не найдено виртуальное окружение .lib_searcher_env"
    echo "Убедитесь, что папка .lib_searcher_env существует"
    exit 1
fi

echo "Окружение активировано"
echo ""

# Check if streamlit is installed
python -c "import streamlit" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Streamlit не установлен. Устанавливаю..."
    pip install streamlit
fi

# Check semantic search dependencies
echo "Проверка зависимостей..."
python -c "import chonkie; import qdrant_client; import sentence_transformers" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Установка зависимостей для семантического поиска..."
    pip install chonkie qdrant-client sentence-transformers
fi

echo ""
echo "Запуск Streamlit..."
echo "=========================================="
streamlit run main.py

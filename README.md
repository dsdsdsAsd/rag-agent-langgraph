### **Полная документация проекта "RAG-агент на LangGraph"**

Этот документ описывает архитектуру, логику работы и взаимодействие компонентов Telegram-бота, который использует Retrieval-Augmented Generation (RAG) для ответов на вопросы о каталоге товаров и общей базе знаний.

---

#### **1. Общая архитектура и используемые технологии**

Проект построен на фреймворке **LangGraph**, который позволяет создавать сложные цепочки (графы) взаимодействия между различными компонентами, такими как языковые модели (LLM), инструменты поиска (ретриверы) и пользовательские функции.

**Ключевые компоненты:**

*   **LangGraph:** Оркестрация всего процесса, определение узлов и переходов.
*   **Ollama:** Локально развернутая языковая модель (LLM) для:
    *   Классификации вопросов (роутинг).
    *   Оценки релевантности найденных документов.
    *   Генерации финальных ответов.
*   **OllamaEmbeddings:** Модель для создания векторных представлений текста (эмбеддингов), используемая для поиска в векторной базе данных.
*   **ChromaDB:** Локальная векторная база данных для хранения эмбеддингов:
    *   Каталога товаров.
    *   Общей базы знаний.
*   **Telegram Bot API:** Интерфейс для взаимодействия с пользователем через Telegram.
*   **Python:** Основной язык разработки.

---

#### **2. Структура проекта и назначение файлов**

```
.
├── .env                        # Переменные окружения (API-токены, хосты Ollama/ChromaDB)
├── main.py                     # Точка входа в приложение, настройка Telegram-бота
├── requirements.txt            # Список зависимостей Python
├── vectorize_data.py           # Скрипт для загрузки и векторизации данных в ChromaDB
├── app/
│   ├── graph.py                # Определение графа LangGraph (узлы, переходы)
│   ├── state.py                # Определение состояния графа (GraphState)
│   └── __pycache__/
├── configs/
│   ├── settings.py             # Конфигурационные настройки проекта
│   └── __pycache__/
├── data/
│   ├── knowledge_base.md       # Единый файл общей базы знаний (доставка, оплата и т.д.)
│   └── products_rows.csv       # Каталог товаров в формате CSV
├── prompts/
│   ├── general_kb_system_prompt.txt # Системный промпт для ответов из общей базы знаний
│   └── local_search_system_prompt.txt # Системный промпт для ответов по каталогу товаров
├── tools/
│   ├── retriever.py            # Инициализация ретриверов для ChromaDB
│   └── __pycache__/
└── venv/                       # Виртуальное окружение Python (игнорируется Git)
```

---

#### **3. Детальное описание компонентов и логики**

##### **3.1. `app/state.py` - Определение состояния графа (`GraphState`)**

```python
from typing import List, TypedDict
from langchain_core.documents import Document

class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: The user's original question.
        generation: The final generated answer from the LLM.
        documents: A list of retrieved documents (from product or general KB).
        retrieval_grade: The LLM's decision on document relevance ('relevant_docs' or 'irrelevant_docs').
        route_decision: The initial routing decision ('retrieve_product', 'retrieve_general', 'unrelated_query').
    """
    question: str
    generation: str
    documents: List[Document]
    retrieval_grade: str
    route_decision: str
```

*   **Назначение:** `GraphState` — это центральный объект, который хранит все данные, необходимые для работы графа. Каждый узел графа получает текущее состояние, обрабатывает его и возвращает обновленное состояние.
*   **Ключевые поля:**
    *   `question`: Исходный вопрос пользователя.
    *   `generation`: Финальный ответ, сгенерированный LLM.
    *   `documents`: Список документов, найденных ретриверами.
    *   `retrieval_grade`: Результат LLM-оценки релевантности документов.
    *   `route_decision`: Решение маршрутизатора о типе вопроса (каталог, база знаний, нерелевантный). **Это поле критически важно для динамического выбора промптов и форматирования ответов.**

---

##### **3.2. `configs/settings.py` - Конфигурационные настройки**

Этот файл содержит все изменяемые параметры, такие как:
*   `LLM_MODEL`: Название модели LLM (например, `llama3`).
*   `OLLAMA_HOST`: Адрес сервера Ollama.
*   `CHROMA_HOST`, `CHROMA_PORT`: Адрес и порт ChromaDB.
*   `PRODUCT_COLLECTION_NAME`, `GENERAL_KB_COLLECTION_NAME`: Названия коллекций в ChromaDB для товаров и базы знаний.
*   `PRODUCTS_CSV_PATH`, `GENERAL_KB_PATH`: Пути к исходным данным.

**Масштабирование:** Изменение этих параметров позволяет легко переключаться между разными моделями LLM, хостами баз данных или источниками данных без изменения основного кода.

---

##### **3.3. `tools/retriever.py` - Инициализация ретриверов**

```python
from langchain_community.vectorstores import Chroma
from langchain_ollama.embeddings import OllamaEmbeddings
from configs import settings
import chromadb

# Инициализация модели эмбеддингов Ollama
embeddings = OllamaEmbeddings(
    model=settings.EMBEDDING_MODEL,
    base_url=settings.OLLAMA_HOST
)

# Создание клиента ChromaDB
client = chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)

# Инициализация векторных хранилищ Chroma из существующих коллекций
product_vector_store = Chroma(
    collection_name=settings.PRODUCT_COLLECTION_NAME,
    embedding_function=embeddings,
    client=client
)

general_vector_store = Chroma(
    collection_name=settings.GENERAL_KB_COLLECTION_NAME,
    embedding_function=embeddings,
    client=client
)

# Предоставление ретриверов для использования графом
product_retriever = product_vector_store.as_retriever(search_kwargs={"k": 5})
general_retriever = general_vector_store.as_retriever(search_kwargs={"k": 3})

print("Retriever tools initialized successfully.")
```

*   **Назначение:** Этот файл отвечает за подключение к ChromaDB и создание объектов `retriever`. Ретриверы — это инструменты, которые умеют искать наиболее релевантные документы в векторной базе данных по заданному вопросу.
*   **`OllamaEmbeddings`:** Используется для преобразования текстовых запросов в векторы, которые затем сравниваются с векторами документов в ChromaDB.
*   **`Chroma.from_documents(...)`:** (Используется в `vectorize_data.py`, но здесь инициализируется доступ к ним) Создает или подключается к коллекциям документов в ChromaDB.
*   **`as_retriever(search_kwargs={"k": 5})`:** Превращает векторное хранилище в ретривер, который при запросе будет возвращать `k` наиболее похожих документов.

**Масштабирование:** Если вы захотите использовать другую векторную базу данных (например, Pinecone, Weaviate) или другую модель эмбеддингов, изменения будут в основном сосредоточены здесь.

---

##### **3.4. `vectorize_data.py` - Скрипт векторизации данных**

```python
# ... (импорты) ...

def main():
    print("--- Starting Data Vectorization ---")
    # ... (инициализация OllamaEmbeddings и ChromaDB клиента) ...

    # --- Очистка старых коллекций (для чистого старта) ---
    # Удаляет существующие коллекции, чтобы избежать дублирования при повторном запуске.
    # Это важно при обновлении данных.

    # --- Векторизация каталога товаров ---
    # Загружает данные из settings.PRODUCTS_CSV_PATH (data/products_rows.csv)
    # Использует CSVLoader для чтения CSV.
    # Пост-обработка: создает более информативное поле page_content для каждого документа,
    # объединяя название, описание, цену и наличие.
    # Сохраняет документы в ChromaDB в коллекцию settings.PRODUCT_COLLECTION_NAME.

    # --- Векторизация общей базы знаний ---
    # Загружает данные из settings.GENERAL_KB_PATH (папка data/)
    # Использует DirectoryLoader и UnstructuredMarkdownLoader для чтения всех .md файлов.
    # Сохраняет документы в ChromaDB в коллекцию settings.GENERAL_KB_COLLECTION_NAME.

    # --- Верификация ---
    # Проверяет количество документов в каждой коллекции для подтверждения успешной загрузки.

if __name__ == "__main__":
    main()
```

*   **Назначение:** Этот скрипт — одноразовый инструмент для подготовки данных. Он берет "сырые" данные (CSV-файл с товарами, Markdown-файлы с общей информацией), обрабатывает их и загружает в ChromaDB в виде векторов.
*   **`CSVLoader`:** Для чтения данных из CSV-файлов.
*   **`DirectoryLoader`, `UnstructuredMarkdownLoader`:** Для чтения Markdown-файлов из указанной директории.
*   **`Chroma.from_documents(...)`:** Основная функция для создания эмбеддингов и сохранения их в ChromaDB.

**Масштабирование:** При добавлении новых источников данных (например, PDF-файлов, веб-страниц) или изменении структуры существующих данных, этот скрипт нужно будет модифицировать и перезапускать.

---

##### **3.5. `prompts/` - Системные промпты**

*   **`prompts/local_search_system_prompt.txt` (для товаров):**
    *   Содержит строгие инструкции для LLM по форматированию ответа в виде "карточки товара".
    *   Указывает, какие поля должны быть включены (Название, Цена, Наличие, Ссылка).
    *   Дает указания для случаев "В наличии" и "Нет в наличии".
    *   **Масштабирование:** Если формат карточки товара изменится, или появятся новые поля, редактировать нужно будет здесь.

*   **`prompts/general_kb_system_prompt.txt` (для базы знаний):**
    *   Содержит инструкции для LLM просто возвращать предоставленный контекст из базы знаний, не изменяя его структуру и смысл.
    *   **Масштабирование:** Если вы захотите, чтобы ответы из базы знаний были более "перефразированными" или "обобщенными", этот промпт нужно будет изменить.

---

##### **3.6. `app/graph.py` - Ядро логики LangGraph**

Этот файл определяет весь поток обработки запроса пользователя.

**3.6.1. `llm` и `format_docs`**

```python
llm = ChatOllama(model=settings.LLM_MODEL, base_url=settings.OLLAMA_HOST, temperature=0)

def format_docs(docs: List[Document]) -> str:
    # ... (логика форматирования документов для карточки товара) ...
    return formatted_string
```

*   **`llm`:** Инициализация языковой модели Ollama, которая будет использоваться во всех узлах для классификации, оценки и генерации. `temperature=0` делает ответы более детерминированными.
*   **`format_docs`:** Вспомогательная функция, которая берет список найденных документов (обычно товаров) и форматирует их в читаемый вид для включения в промпт LLM.

**3.6.2. Узлы графа (Nodes)**

Каждая функция ниже является "узлом" в графе LangGraph.

*   **`route_question(state: GraphState)`**
    *   **Назначение:** Первый узел, который классифицирует вопрос пользователя.
    *   **Вход:** `state["question"]` (вопрос пользователя).
    *   **Логика:** Использует LLM с жестким промптом, чтобы получить одно из трех решений: `product`, `general_kb`, `unrelated`.
    *   **Выход:** Обновляет `state` с ключом `route_decision`.
    *   **Масштабирование:** Если появятся новые типы вопросов (например, "погода", "новости"), этот узел и его промпт нужно будет расширить.

*   **`retrieve_product(state: GraphState)`**
    *   **Назначение:** Извлекает документы из векторного хранилища товаров.
    *   **Вход:** `state["question"]`, `state["route_decision"]`.
    *   **Логика:** Использует `product_retriever` для поиска `k` наиболее релевантных документов по вопросу.
    *   **Выход:** Обновляет `state` с ключами `documents` (найденные товары), `question` и `route_decision`.

*   **`retrieve_general(state: GraphState)`**
    *   **Назначение:** Извлекает документы из векторного хранилища общей базы знаний.
    *   **Вход:** `state["question"]`, `state["route_decision"]`.
    *   **Логика:** Использует `general_retriever` для поиска `k` наиболее релевантных документов по вопросу.
    *   **Выход:** Обновляет `state` с ключами `documents` (найденные документы базы знаний), `question` и `route_decision`.

*   **`check_retrieval_relevance(state: GraphState)`**
    *   **Назначение:** Проверяет, были ли вообще найдены какие-либо документы.
    *   **Вход:** `state["documents"]`.
    *   **Логика:** Если `documents` пуст, принимает решение `no_docs_found`. Иначе — `docs_found`.
    *   **Выход:** Обновляет `state` с ключом `retrieval_decision`.

*   **`grade_retrieval(state: GraphState)`**
    *   **Назначение:** Оценивает релевантность найденных документов с помощью LLM.
    *   **Вход:** `state["question"]`, `state["documents"]`, `state["route_decision"]`.
    *   **Логика:** Использует LLM с промптом, который просит ответить "yes" или "no" на вопрос, релевантны ли найденные документы исходному вопросу пользователя. Это позволяет отсеять "похожие", но нерелевантные документы (например, "форма Реал Мадрид" на запрос "форма Ливерпуля").
    *   **Выход:** Обновляет `state` с ключами `retrieval_grade` и `route_decision`.

*   **`generate(state: GraphState)`**
    *   **Назначение:** Генерирует финальный ответ пользователю.
    *   **Вход:** `state["question"]`, `state["documents"]`, `state["route_decision"]`.
    *   **Логика:**
        1.  **Динамически выбирает системный промпт:** Использует `state["route_decision"]` для выбора между `local_search_system_prompt.txt` (для товаров) и `general_kb_system_prompt.txt` (для базы знаний).
        2.  **Форматирует контекст:** Для товаров использует `format_docs` для создания карточки. Для базы знаний просто объединяет `page_content` документов.
        3.  Передает вопрос и отформатированный контекст в LLM.
        4.  LLM генерирует ответ, используя промпт для базы знаний.
    *   **Выход:** Обновляет `state` с ключами `generation` и `documents`.

*   **`fallback_no_docs(state: GraphState)`**
    *   **Назначение:** Возвращает стандартное сообщение, если документы не найдены или признаны нерелевантными.
    *   **Выход:** Обновляет `state` с ключом `generation`.

*   **`fallback_unrelated(state: GraphState)`**
    *   **Назначение:** Возвращает сообщение для вопросов, которые не относятся ни к товарам, ни к базе знаний.
    *   **Выход:** Обновляет `state` с ключом `generation`.

**3.6.3. Построение графа (`workflow`)**

```python
from langgraph.graph import END, StateGraph

workflow = StateGraph(GraphState)

# Define the nodes (добавление всех функций-узлов)
workflow.add_node("route_question", route_question)
# ... другие узлы ...

# Build graph (определение потока)
workflow.set_entry_point("route_question") # Точка входа в граф

# Условные переходы от route_question
workflow.add_conditional_edges(
    "route_question",
    lambda state: state["route_decision"], # Решение принимается на основе route_decision
    {
        "retrieve_product": "retrieve_product",
        "retrieve_general": "retrieve_general",
        "unrelated_query": "fallback_unrelated",
    },
)

# Прямые переходы после извлечения
workflow.add_edge("retrieve_product", "check_retrieval_relevance")
workflow.add_edge("retrieve_general", "check_retrieval_relevance")

# Условные переходы после проверки наличия документов
workflow.add_conditional_edges(
    "check_retrieval_relevance",
    lambda state: state["retrieval_decision"],
    {
        "no_docs_found": "fallback_no_docs",
        "docs_found": "grade_retrieval", # Если документы найдены, идем на LLM-оценку
    },
)

# Условные переходы после LLM-оценки релевантности
workflow.add_conditional_edges(
    "grade_retrieval",
    lambda state: state["retrieval_grade"],
    {
        "relevant_docs": "generate",      # Если релевантны, генерируем ответ
        "irrelevant_docs": "fallback_no_docs", # Если нерелевантны, сообщаем об отсутствии
    },
)

# Завершающие переходы
workflow.add_edge("generate", END)
workflow.add_edge("fallback_no_docs", END)
workflow.add_edge("fallback_unrelated", END)

app = workflow.compile() # Компиляция графа
```

*   **`StateGraph(GraphState)`:** Создает экземпляр графа, указывая, какой объект `GraphState` будет использоваться для хранения состояния.
*   **`add_node(...)`:** Добавляет каждый узел (функцию) в граф.
*   **`set_entry_point(...)`:** Определяет, с какого узла начинается выполнение графа.
*   **`add_conditional_edges(...)`:** Определяет условные переходы. Это позволяет графу принимать решения о следующем шаге на основе данных в `state`. Например, после `route_question` граф переходит либо к `retrieve_product`, либо к `retrieve_general`, либо к `fallback_unrelated`.
*   **`add_edge(...)`:** Определяет прямые, безусловные переходы между узлами.
*   **`END`:** Специальный узел LangGraph, который означает завершение выполнения графа.
*   **`compile()`:** Компилирует граф в исполняемое приложение.

---

##### **3.7. `main.py` - Точка входа и Telegram-бот**

```python
# ... (импорты) ...
from telegram.ext import Application, MessageHandler, filters
from app.graph import app # Импорт скомпилированного графа

# ... (настройка логирования) ...

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_message = update.message.text
    chat_id = update.effective_chat.id

    print(f"ChatID {chat_id} said: {user_message}")

    # Вызов LangGraph приложения
    inputs = {"question": user_message}
    final_state = app.invoke(inputs) # Запуск графа

    response = final_state.get("generation", "Произошла ошибка при обработке запроса.")
    await context.bot.send_message(chat_id=chat_id, text=response)
    print(f"Bot responded to ChatID {chat_id}: {response}")

def main():
    # ... (загрузка TELEGRAM_BOT_TOKEN из .env) ...
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    # Добавление обработчика сообщений
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Bot started polling...")
    application.run_polling()

if __name__ == "__main__":
    main()
```

*   **Назначение:** Этот файл запускает Telegram-бота и связывает его с нашим LangGraph приложением.
*   **`handle_message`:** Асинхронная функция, которая вызывается каждый раз, когда бот получает текстовое сообщение.
    1.  Берет текст сообщения пользователя.
    2.  Создает входные данные для графа (`{"question": user_message}`).
    3.  **`app.invoke(inputs)`:** Запускает выполнение всего графа LangGraph.
    4.  Получает финальный ответ (`generation`) из итогового состояния графа.
    5.  Отправляет ответ обратно пользователю в Telegram.
*   **`main()`:** Основная функция для настройки и запуска Telegram-бота в режиме "polling" (бот периодически проверяет новые сообщения).

**Масштабирование:** Если вы захотите использовать другую платформу для бота (например, Discord, Slack), изменения будут в основном здесь.

---

#### **4. Типичный поток выполнения запроса**

Давайте проследим, как запрос пользователя `КАКИЕ УСЛОВИЯ ДОСТАВКИ` проходит через систему:

1.  **Пользователь:** Отправляет `КАКИЕ УСЛОВИЯ ДОСТАВКИ`.
2.  **`main.py`:** Получает сообщение, вызывает `app.invoke({"question": "КАКИЕ УСЛОВИЯ ДОСТАВКИ"})`.
3.  **`route_question` (в `app/graph.py`):**
    *   Получает `state = {"question": "КАКИЕ УСЛОВИЯ ДОСТАВКИ"}`.
    *   LLM классифицирует вопрос как `general_kb`.
    *   Возвращает `{"route_decision": "retrieve_general"}`.
4.  **Граф:** Переходит к узлу `retrieve_general`.
5.  **`retrieve_general`:**
    *   Получает `state = {"question": "КАКИЕ УСЛОВИИЯ ДОСТАВКИ", "route_decision": "retrieve_general"}`.
    *   Использует `general_retriever` для поиска в `knowledge_base.md`.
    *   Находит релевантный документ (например, часть `knowledge_base.md` про доставку).
    *   Возвращает `{"documents": [найденный_документ], "question": ..., "route_decision": "retrieve_general"}`.
6.  **Граф:** Переходит к узлу `check_retrieval_relevance`.
7.  **`check_retrieval_relevance`:**
    *   Получает `state` с найденными документами.
    *   Видит, что `documents` не пуст.
    *   Возвращает `{"retrieval_decision": "docs_found"}` (и сохраняет `question`, `documents`, `route_decision`).
8.  **Граф:** Переходит к узлу `grade_retrieval`.
9.  **`grade_retrieval`:**
    *   Получает `state` с вопросом и найденными документами.
    *   LLM оценивает, релевантны ли найденные документы вопросу.
    *   Возвращает `{"retrieval_grade": "relevant_docs", "route_decision": "retrieve_general"}` (и сохраняет `question`, `documents`).
10. **Граф:** Переходит к узлу `generate`.
11. **`generate`:**
    *   Получает `state` со всеми данными.
    *   Видит `route_decision: "retrieve_general"`.
    *   Загружает `prompts/general_kb_system_prompt.txt`.
    *   Форматирует `documents` (просто объединяет их текст).
    *   Передает вопрос и контекст в LLM.
    *   LLM генерирует ответ, используя промпт для базы знаний.
    *   Возвращает `{"generation": "Ваш ответ о доставке...", "documents": ...}`.
12. **Граф:** Завершается (`END`).
13. **`main.py`:** Получает `final_state`, извлекает `generation` и отправляет его пользователю.

---

#### **5. Масштабирование и расширение проекта**

*   **Добавление новых источников данных:**
    *   Создайте новый файл данных (например, `data/faq.md`, `data/new_products.csv`).
    *   Измените `vectorize_data.py`, чтобы он загружал и векторизовал эти новые данные в новую или существующую коллекцию ChromaDB.
    *   При необходимости создайте новый ретривер в `tools/retriever.py`.
*   **Добавление новых типов вопросов/интентов:**
    *   Измените промпт в `route_question` (в `app/graph.py`), чтобы LLM могла классифицировать новый тип вопроса.
    *   Добавьте новый узел в `app/graph.py` для обработки этого нового типа (например, `retrieve_orders` для вопросов о заказах).
    *   Добавьте условные переходы в графе, чтобы направлять вопросы к новому узлу.
*   **Изменение логики генерации ответов:**
    *   Модифицируйте существующие промпты в папке `prompts/` или создайте новые.
    *   Измените функцию `generate` в `app/graph.py`, чтобы она использовала новые промпты или логику форматирования.
*   **Интеграция новых инструментов:**
    *   Создайте новый файл в папке `tools/` для инициализации нового инструмента (например, API для проверки статуса заказа, калькулятор).
    *   Добавьте новый узел в `app/graph.py`, который будет использовать этот инструмент.
    *   Обновите `route_question` или добавьте новый узел маршрутизации, чтобы направлять запросы к этому инструменту.

---

Надеюсь, эта подробная инструкция поможет вам полностью понять проект и масштабировать его под любые будущие задачи!

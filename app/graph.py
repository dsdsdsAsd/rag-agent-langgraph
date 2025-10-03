from typing import List
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_ollama.chat_models import ChatOllama
from langchain_core.documents import Document # <-- ADDED THIS LINE

from app.state import GraphState
from tools.retriever import product_retriever, general_retriever
from configs import settings

# --- LLM and Parsers Definition ---
llm = ChatOllama(model=settings.LLM_MODEL, base_url=settings.OLLAMA_HOST, temperature=0)

# --- Helper Functions ---
def format_docs(docs: List[Document]) -> str:
    formatted_string = ""
    for i, doc in enumerate(docs):
        formatted_string += f"--- Документ {i+1} ---\n"
        formatted_string += f"Название: {doc.metadata.get('name', 'Неизвестно')}\n"
        formatted_string += f"Цена: {doc.metadata.get('price', 'Не указана')}\n"
        in_stock_raw = doc.metadata.get('in_stock', 'false')
        in_stock_text = "В наличии" if str(in_stock_raw).lower() == 'true' else "Нет в наличии"
        formatted_string += f"Наличие: {in_stock_text}\n"
        formatted_string += f"Описание: {doc.page_content}\n"
        formatted_string += "\n"
    return formatted_string

# --- Nodes for the Graph ---

def route_question(state: GraphState):
    """
    Route question to either product, general knowledge, or unrelated query.
    """
    print("---NODE: ROUTE QUESTION---")
    question = state["question"]
    
    prompt = PromptTemplate(
        template="""Вы - роутер, который классифицирует вопрос пользователя.
        Определите, относится ли вопрос к:
        1. Конкретному товару (например, 'форма Барселоны', 'футболка', 'цена', 'наличие'). Ответьте: 'product'
        2. Общей информации из базы знаний (например, 'доставка', 'возврат', 'о магазине', 'контакты'). Ответьте: 'general_kb'
        3. Если вопрос не относится ни к товарам, ни к общей базе знаний. Ответьте: 'unrelated'

        Ваш ответ ДОЛЖЕН быть ТОЛЬКО одним из этих трех слов: 'product', 'general_kb', 'unrelated'.

        Вопрос: {question}
        Ответ:""",
        input_variables=["question"],
    )
    
    chain = prompt | llm | StrOutputParser()
    route = chain.invoke({"question": question}).strip().lower()
    
    print(f"Decision: Route to {route}")
    if "product" in route:
        return {"route_decision": "retrieve_product"}
    elif "general_kb" in route:
        return {"route_decision": "retrieve_general"}
    else:
        return {"route_decision": "unrelated_query"} # Fallback for unrelated or mixed

def retrieve_product(state: GraphState):
    """
    Retrieve documents from the product vector store.
    """
    print("---NODE: RETRIEVE PRODUCT DOCUMENTS---")
    question = state["question"]
    product_docs = product_retriever.invoke(question)
    print(f"Retrieved {len(product_docs)} product docs.")
    return {"documents": product_docs, "question": question, "route_decision": state["route_decision"]}

def retrieve_general(state: GraphState):
    """
    Retrieve documents from the general knowledge vector store.
    """
    print("---NODE: RETRIEVE GENERAL DOCUMENTS---")
    question = state["question"]
    general_docs = general_retriever.invoke(question)
    print(f"Retrieved {len(general_docs)} general docs.")
    return {"documents": general_docs, "question": question, "route_decision": state["route_decision"]}

def check_retrieval_relevance(state: GraphState):
    """
    Checks if any documents were retrieved. If not, routes to fallback.
    """
    print("---NODE: CHECK RETRIEVAL RELEVANCE---")
    if not state["documents"]:
        print("Decision: No documents retrieved. Routing to fallback_no_docs.")
        return {"retrieval_decision": "no_docs_found"}
    else:
        print("Decision: Documents retrieved. Routing to generate.")
        return {"retrieval_decision": "docs_found"}

def grade_retrieval(state: GraphState):
    """
    Grades the relevance of retrieved documents to the user's question using an LLM.
    """
    print("---NODE: GRADE RETRIEVAL (LLM-BASED)---")
    question = state["question"]
    documents = state["documents"]

    # Extract just the names for a cleaner prompt
    doc_names = [doc.metadata.get("name", "") for doc in documents]
    doc_names_str = "\n".join(f"- {name}" for name in doc_names if name)

    prompt = PromptTemplate(
        template="""Вы - эксперт по оценке релевантности. Ваша задача - определить, соответствует ли какой-либо из найденных документов вопросу пользователя.

Вопрос пользователя: "{question}"

Найденные названия документов:
{doc_names}

Основываясь на смысле, есть ли среди найденных документов хотя бы один, который является точным и релевантным ответом на вопрос пользователя?
Ответьте только 'yes' или 'no'.""",
        input_variables=["question", "doc_names"],
    )

    chain = prompt | llm | StrOutputParser()
    decision = chain.invoke({"question": question, "doc_names": doc_names_str}).strip().lower()
    print(f"LLM Grade Decision: '{decision}'")

    if "yes" in decision:
        print("Decision: Documents are relevant.")
        return {"retrieval_grade": "relevant_docs", "route_decision": state["route_decision"]}
    else:
        print("Decision: Documents are NOT relevant.")
        return {"retrieval_grade": "irrelevant_docs", "route_decision": state["route_decision"]}

def generate(state: GraphState):
    """
    Generate answer using the RAG setup.
    """
    print("---NODE: GENERATE ANSWER---")
    question = state["question"]
    documents = state["documents"]
    route_decision = state["route_decision"]

    system_prompt_path = ""
    if route_decision == "retrieve_product":
        system_prompt_path = "prompts/local_search_system_prompt.txt"
    elif route_decision == "retrieve_general":
        system_prompt_path = "prompts/general_kb_system_prompt.txt"
    else:
        # Fallback, though this should ideally not be reached if routing is correct
        system_prompt_path = "prompts/local_search_system_prompt.txt"

    # Load system prompt from file
    try:
        with open(system_prompt_path, 'r', encoding='utf-8') as f:
            system_prompt_template = f.read()
    except FileNotFoundError:
        print(f"ERROR: System prompt file not found: {system_prompt_path}!")
        system_prompt_template = "You are a helpful assistant." # Fallback

    prompt = PromptTemplate(
        template=system_prompt_template,
        input_variables=["context", "question"],
    )

    rag_chain = prompt | llm | StrOutputParser()

    # Format documents explicitly based on route decision
    formatted_context = ""
    if route_decision == "retrieve_product":
        formatted_context = format_docs(documents) # Use product card formatting
    elif route_decision == "retrieve_general":
        # For general KB, just concatenate page_content
        formatted_context = "\n---\n".join([doc.page_content for doc in documents])
    else:
        formatted_context = "\n---\n".join([doc.page_content for doc in documents])

    generation = rag_chain.invoke({"context": formatted_context, "question": question})
    print(f"Generated response: {generation}")
    
    return {"generation": generation, "documents": documents}

def fallback_no_docs(state: GraphState):
    """
    Returns a generic 'not found' message when no documents are retrieved.
    """
    print("---NODE: FALLBACK NO DOCS---")
    # The router already determined this was a product or general KB query
    # So if no docs, it means it's not in the assortment/KB
    return {"generation": "К сожалению, такого товара нет в нашем ассортименте."}

def fallback_unrelated(state: GraphState):
    """
    Returns a message for unrelated queries.
    """
    print("---NODE: FALLBACK UNRELATED---")
    return {"generation": "К сожалению, у меня нет информации по вашему вопросу, и я не обучен отвечать на такие вопросы. Вы можете связаться с моим коллегой в Telegram: @itbezcoda_dev"}

# --- Build the Graph ---
from langgraph.graph import END, StateGraph

workflow = StateGraph(GraphState)

# Define the nodes
workflow.add_node("route_question", route_question)
workflow.add_node("retrieve_product", retrieve_product)
workflow.add_node("retrieve_general", retrieve_general)
workflow.add_node("check_retrieval_relevance", check_retrieval_relevance)
workflow.add_node("grade_retrieval", grade_retrieval) # Re-added this node
workflow.add_node("generate", generate)
workflow.add_node("fallback_no_docs", fallback_no_docs)
workflow.add_node("fallback_unrelated", fallback_unrelated)

# Build graph
workflow.set_entry_point("route_question")
workflow.add_conditional_edges(
    "route_question",
    lambda state: state["route_decision"],
    {
        "retrieve_product": "retrieve_product",
        "retrieve_general": "retrieve_general",
        "unrelated_query": "fallback_unrelated",
    },
)
workflow.add_edge("retrieve_product", "check_retrieval_relevance")
workflow.add_edge("retrieve_general", "check_retrieval_relevance")

workflow.add_conditional_edges(
    "check_retrieval_relevance",
    lambda state: state["retrieval_decision"],
    {
        "no_docs_found": "fallback_no_docs",
        "docs_found": "grade_retrieval", # Route to the new LLM grader
    },
)

workflow.add_conditional_edges(
    "grade_retrieval",
    lambda state: state["retrieval_grade"],
    {
        "relevant_docs": "generate",
        "irrelevant_docs": "fallback_no_docs",
    },
)

workflow.add_edge("generate", END)
workflow.add_edge("fallback_no_docs", END)
workflow.add_edge("fallback_unrelated", END)

# Compile the graph
app = workflow.compile()

print("LangGraph application compiled successfully.")

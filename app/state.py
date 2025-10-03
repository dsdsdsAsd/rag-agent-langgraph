from typing import List, TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        documents: list of documents
    """

    question: str
    generation: str
    documents: List[Document]
    retrieval_grade: str # <-- ADDED THIS LINE
    route_decision: str # <-- ADDED THIS LINE

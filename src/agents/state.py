from typing_extensions import TypedDict
from src.models.schemas import ResearchTask, SearchResult


class ResearchState(TypedDict):
    job_id: str
    query: str
    tasks: list[ResearchTask]
    search_results: list[SearchResult]
    chunk_ids: list[str]
    error: str | None
    status: str  # "planning" | "searching" | "extracting" | "done" | "failed"
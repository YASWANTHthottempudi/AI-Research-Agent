import logging

from tavily import TavilyClient

from src.agents.state import ResearchState
from src.config import settings
from src.models.schemas import SearchResult, TaskStatus

logger = logging.getLogger(__name__)

MAX_RESULTS_PER_QUERY = 5


def search_one(task) -> list[SearchResult]:
    client = TavilyClient(api_key=settings.tavily_api_key)
    try:
        response = client.search(
            query=task.query,
            max_results=MAX_RESULTS_PER_QUERY,
            include_raw_content=True,
            search_depth="advanced",
        )
        results = []
        for r in response.get("results", []):
            results.append(
                SearchResult(
                    url=r.get("url", ""),
                    title=r.get("title", ""),
                    content=r.get("content", "") or r.get("raw_content", ""),
                    score=r.get("score", 0.0),
                    source="tavily",
                )
            )
        logger.info(f"[Search] '{task.query[:50]}' → {len(results)} results")
        return results
    except Exception as e:
        logger.error(f"[Search] Task {task.id} failed: {e}")
        return []


def search_node(state: ResearchState) -> ResearchState:
    tasks = [t for t in state["tasks"] if t.status == TaskStatus.PENDING]
    logger.info(f"[Search] Running {len(tasks)} tasks")

    all_results: list[SearchResult] = []
    seen_urls: set[str] = set()

    for task in tasks:
        for r in search_one(task):
            if r.url not in seen_urls:
                seen_urls.add(r.url)
                all_results.append(r)
        task.status = TaskStatus.DONE

    logger.info(f"[Search] Collected {len(all_results)} unique results")
    return {**state, "search_results": all_results, "status": "extracting"}
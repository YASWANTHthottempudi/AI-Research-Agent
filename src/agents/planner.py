import logging
import uuid

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from src.agents.state import ResearchState
from src.config import settings
from src.models.schemas import ResearchTask, TaskType

logger = logging.getLogger(__name__)

PLANNER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a research planning assistant. "
        "Break the given research query into 3-5 focused search sub-tasks. "
        "Each task should target a different angle: recent papers, industry reports, "
        "technical methods, real-world applications, and limitations or critiques. "
        "Return ONLY a structured list of search queries.",
    ),
    ("human", "Research query: {query}\n\nGenerate search sub-tasks:"),
])


class TaskList(BaseModel):
    tasks: list[str] = Field(..., description="List of focused search queries, 3-5 items")


def get_llm():
    if settings.openai_api_key:
        return ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
        )
    return ChatAnthropic(
        model="claude-3-5-sonnet-20241022",
        temperature=settings.llm_temperature,
        api_key=settings.anthropic_api_key,
    )


def planner_node(state: ResearchState) -> ResearchState:
    logger.info(f"[Planner] Decomposing: {state['query'][:80]}")
    llm = get_llm()
    chain = PLANNER_PROMPT | llm.with_structured_output(TaskList)

    try:
        result: TaskList = chain.invoke({"query": state["query"]})
        tasks = [
            ResearchTask(
                id=str(uuid.uuid4()),
                type=TaskType.SEARCH,
                query=q,
                priority=i + 1,
            )
            for i, q in enumerate(result.tasks)
        ]
        logger.info(f"[Planner] Created {len(tasks)} tasks")
        return {**state, "tasks": tasks, "status": "searching"}
    except Exception as e:
        logger.error(f"[Planner] Failed: {e}")
        return {**state, "error": str(e), "status": "failed"}
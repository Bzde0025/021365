# state.py
import operator
from typing import Annotated, Optional
from typing_extensions import TypedDict

_RESET = "__RESET__"

def results_reducer(left: list, right: list) -> list:
    left = left or []
    right = right or []
    if right == [_RESET]:
        return []
    return left + right


class ResearchState(TypedDict):
    topic: str
    search_queries: list[str]
    raw_results: Annotated[list[str], results_reducer]  # 支持并行写入 + 重置
    analysis: str
    report: str
    critique: str
    critique_type: Optional[str]        # "data" | "writing" | None
    is_satisfactory: bool
    iteration_count: int
    retrieved_memory: list[str]         # ← 新增：从向量库召回的历史相关内容
    filtered_results_count: int         # ← 新增：过滤后的有效结果数量（用于日志）
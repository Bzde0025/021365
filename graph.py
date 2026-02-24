# graph.py
from langgraph.graph import StateGraph, END
from langgraph.constants import Send
from state import ResearchState
from agents.search_agent import query_generator_agent, search_node
from agents.memory_retrieval_agent import memory_retrieval_agent
from agents.dedup_filter_agent import dedup_filter_agent
from agents.analysis_agent import analysis_agent
from agents.writer_agent import writer_agent
from agents.critic_agent import critic_agent

MAX_ITERATIONS = 3


def should_continue(state: ResearchState) -> str:
    if state["is_satisfactory"]:
        return "end"
    if state["iteration_count"] >= MAX_ITERATIONS:
        print(f"\n⚠️  已达到最大迭代次数（{MAX_ITERATIONS}次），强制输出当前报告")
        return "end"
    if state.get("critique_type") == "writing":
        return "rewrite"
    return "search"


def dispatch_searches(state: ResearchState):
    """Fan-out：将每个 query 分发给独立的并行 search_node"""
    return [
        Send("search_node", {"query": q, "topic": state["topic"]})
        for q in state["search_queries"]
    ]


def build_graph():
    workflow = StateGraph(ResearchState)

    # ── 注册所有节点 ────────────────────────────────────────────────
    workflow.add_node("memory_retrieval", memory_retrieval_agent)  # 新增
    workflow.add_node("query_generator",  query_generator_agent)
    workflow.add_node("search_node",      search_node)
    workflow.add_node("dedup_filter",     dedup_filter_agent)       # 新增
    workflow.add_node("analysis_agent",   analysis_agent)
    workflow.add_node("writer_agent",     writer_agent)
    workflow.add_node("critic_agent",     critic_agent)

    # ── 入口改为 memory_retrieval ───────────────────────────────────
    workflow.set_entry_point("memory_retrieval")

    # ── 固定边 ──────────────────────────────────────────────────────
    workflow.add_edge("memory_retrieval", "query_generator")

    # query_generator → fan-out 并行 search_node
    workflow.add_conditional_edges(
        "query_generator",
        dispatch_searches,
        ["search_node"]
    )

    # fan-in → dedup_filter → analysis → writer → critic
    workflow.add_edge("search_node",    "dedup_filter")
    workflow.add_edge("dedup_filter",   "analysis_agent")
    workflow.add_edge("analysis_agent", "writer_agent")
    workflow.add_edge("writer_agent",   "critic_agent")

    # ── 条件边 ──────────────────────────────────────────────────────
    workflow.add_conditional_edges(
        "critic_agent",
        should_continue,
        {
            "search":  "memory_retrieval",  # 数据不足 → 先召回历史记忆，再搜索
            "rewrite": "writer_agent",       # 文笔问题 → 直接重写，不消耗搜索配额
            "end":     END
        }
    )

    return workflow.compile()
    # agents/search_agent.py
import json
from utils.llm import get_llm
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage

_RESET = "__RESET__"


def _extract_snippet(result: str, max_len: int = 150) -> str:
    """从格式化结果中提取简短摘要，用于注入 prompt"""
    for line in result.split("\n"):
        if line.startswith("内容："):
            content = line.replace("内容：", "").strip()
            return content[:max_len] + ("..." if len(content) > max_len else "")
    return result[:max_len]


def query_generator_agent(state: dict) -> dict:
    """
    根据 topic / critique / retrieved_memory 生成本轮搜索词。

    retrieved_memory 的作用：
    - 告知 LLM「这些角度已经有数据了」
    - LLM 被引导去生成覆盖新角度的查询词
    - 有效防止多轮迭代中搜索方向重复
    """
    print("\n🧠 [Query Generator] 正在生成搜索策略...")

    llm = get_llm(temperature=0)
    topic = state["topic"]
    critique = state.get("critique", "")
    retrieved_memory = state.get("retrieved_memory", [])

    # 将召回的历史片段压缩成摘要注入 prompt
    memory_context = ""
    if retrieved_memory:
        snippets = "\n".join(
            f"  - {_extract_snippet(m)}" for m in retrieved_memory[:5]
        )
        memory_context = (
            f"\n已知信息摘要（请勿针对以下内容重复生成查询，聚焦在尚未覆盖的角度）：\n"
            f"{snippets}\n"
        )

    if critique and state.get("iteration_count", 0) > 0:
        prompt = f"""你是一个研究助手。研究主题是：{topic}
上一轮报告的不足之处：{critique}
{memory_context}
请根据以上不足，生成3个针对性的搜索查询来补充缺失信息。
只返回JSON格式的列表，例如：["查询1", "查询2", "查询3"]
不要返回其他任何内容。"""
    else:
        prompt = f"""你是一个研究助手。研究主题是：{topic}
{memory_context}
请生成3个搜索查询来全面了解这个主题的不同方面。
只返回JSON格式的列表，例如：["查询1", "查询2", "查询3"]
不要返回其他任何内容。"""

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        queries = json.loads(response.content.strip())
        if not isinstance(queries, list):
            queries = [topic]
    except json.JSONDecodeError:
        queries = [topic]

    print(f"   生成搜索词：{queries}")

    return {
        "search_queries": queries,
        "raw_results": [_RESET],  # 触发 results_reducer 清空上一轮数据
    }


def search_node(state: dict) -> dict:
    """单个并行搜索节点，通过 Send API 调用，逻辑不变"""
    query = state["query"]
    print(f"   🔍 [Search Node] 正在搜索：{query}")

    search_tool = TavilySearch(max_results=3)
    results = []

    try:
        raw = search_tool.invoke(query)

        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                results.append(f"搜索词：{query}\n内容：{raw}")
                return {"raw_results": results}
        else:
            parsed = raw

        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            items = parsed.get("results", [parsed])
        else:
            results.append(f"搜索词：{query}\n内容：{str(parsed)}")
            return {"raw_results": results}

        for item in items:
            if isinstance(item, dict):
                formatted = (
                    f"搜索词：{query}\n"
                    f"内容：{item.get('content', '')}\n"
                    f"来源：{item.get('url', '未知')}"
                )
            else:
                formatted = f"搜索词：{query}\n内容：{str(item)}"
            results.append(formatted)

    except Exception as e:
        print(f"   ⚠️  搜索出错（{query}）：{e}")

    print(f"   ✅ [{query}] 获取 {len(results)} 条结果")
    return {"raw_results": results}
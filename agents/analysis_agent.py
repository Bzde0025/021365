# agents/analysis_agent.py

from utils.llm import get_llm
from langchain_core.messages import HumanMessage


def analysis_agent(state: dict) -> dict:
    """
    综合当前轮次新搜索结果 + 向量库历史召回内容进行深度分析。

    retrieved_memory 的价值：
    - 第一轮为空，分析仅基于当前搜索结果
    - 后续轮：分析可以站在历史积累的基础上，
      识别新旧信息之间的关联、矛盾和补充关系
    """
    print("\n📊 [Analysis Agent] 正在综合分析...")

    llm = get_llm(temperature=0)
    topic = state["topic"]
    raw_results = state.get("raw_results", [])
    retrieved_memory = state.get("retrieved_memory", [])

    # 格式化当前轮次新搜索结果
    current_text = (
        "\n\n".join(raw_results)
        if raw_results
        else "（本轮无新搜索结果）"
    )

    # 格式化历史记忆片段
    memory_section = ""
    if retrieved_memory:
        memory_text = "\n\n".join(retrieved_memory[:8])  # 最多取8条避免超出 context
        memory_section = f"""
【历史已知信息（来自向量记忆库）】
{memory_text}
【历史信息结束】

"""

    prompt = f"""你是一位专业研究分析师，请对以下关于「{topic}」的资料进行深度分析。

{memory_section}【本轮新搜索结果】
{current_text}
【新搜索结果结束】

请综合以上所有信息，输出结构化分析，包含：
1. 核心发现与关键事实
2. 不同信息源之间的共识与分歧
3. 重要趋势或规律
4. 仍存在的信息缺口（尚不清楚的方面）

请用中文输出。"""

    response = llm.invoke([HumanMessage(content=prompt)])
    analysis = response.content

    print(f"   分析完成（{len(analysis)} 字）")
    return {"analysis": analysis}
  # agents/writer_agent.py
from utils.llm import get_llm
from langchain_core.messages import HumanMessage


def writer_agent(state: dict) -> dict:
    print("\n✍️  [Writer Agent] 正在撰写调研报告...")

    llm = get_llm(temperature=0.3)

    topic = state["topic"]
    analysis = state["analysis"]
    critique = state.get("critique", "")
    iteration_count = state.get("iteration_count", 0)
    critique_type = state.get("critique_type")

    # 根据是否是重写模式，拼接不同的指令
    if critique and iteration_count > 0:
        if critique_type == "writing":
            revision_instruction = f"""
⚠️  这是第 {iteration_count} 次修改（写作质量问题）。
上一版报告存在以下写作问题，请务必针对性改进：
{critique}

改进要求：
- 在原有数据和分析内容的基础上重新组织
- 重点改善报告的表达、结构和逻辑
- 不需要补充新数据，专注于提升写作质量
"""
        else:
            # critique_type == "data"，新数据已由 search/analysis agent 补充进来
            revision_instruction = f"""
⚠️  这是第 {iteration_count} 次修改（数据补充后重写）。
上一版报告存在以下不足，本次已补充了新的分析数据，请结合改进意见重新撰写：
{critique}

改进要求：
- 充分利用上方最新的分析结果
- 确保数据、事实和案例更加充实具体
- 同时保持报告结构清晰、逻辑严谨
"""
    else:
        revision_instruction = "请根据以上分析结果，撰写一份完整、专业的调研报告。"

    prompt = f"""你是一个专业的调研报告撰写专家。研究主题是：{topic}

分析结果如下：
{analysis}

{revision_instruction}

报告结构如下：

# {topic} 调研报告

## 一、执行摘要

## 二、背景与现状

## 三、核心发现

## 四、深度分析

## 五、结论与建议

请使用 Markdown 格式，语言专业清晰，逻辑严谨。"""

    response = llm.invoke([HumanMessage(content=prompt)])

    if iteration_count > 0:
        print(f"   第 {iteration_count} 次修改完成（类型：{critique_type}）")
    else:
        print("   报告初稿完成")

    return {"report": response.content}
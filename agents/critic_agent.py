import json
from utils.llm import get_llm
from langchain_core.messages import HumanMessage


def critic_agent(state: dict) -> dict:
    print("\n🔎 [Critic Agent] 正在评审报告质量...")

    llm = get_llm(temperature=0)

    topic = state["topic"]
    report = state["report"]
    iteration_count = state.get("iteration_count", 0)

    prompt = f"""你是一个严格的报告审核专家。研究主题是：{topic}

待审核报告：
{report}

请从以下四个维度严格评估报告质量：
1. 内容完整性：是否覆盖了主题的核心方面
2. 数据支撑：是否有足够的数据、事实和具体案例
3. 逻辑结构：论述是否清晰有条理
4. 实用价值：结论和建议是否具体可行

如果报告不满意，请判断主要问题类型：
- "data"：数据不足、信息缺失、需要补充搜索新资料才能改善
- "writing"：数据已足够，但表达、结构、逻辑需要重新组织写作

请严格按照以下JSON格式返回（不要包含其他任何内容）：
{{
    "is_satisfactory": true或false,
    "critique_type": "data"或"writing"或null,
    "critique": "如果不满意，请写出具体的改进意见；如果满意，写'报告质量良好，无需修改'"
}}

评估标准：
- 只有报告在所有维度都表现优秀时，才返回 is_satisfactory 为 true
- is_satisfactory 为 true 时，critique_type 返回 null
- is_satisfactory 为 false 时，critique_type 必须是 "data" 或 "writing" 之一"""

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        content = response.content.strip()
        start = content.find('{')
        end = content.rfind('}') + 1
        json_str = content[start:end]
        result = json.loads(json_str)

        is_satisfactory = bool(result.get("is_satisfactory", False))
        critique = result.get("critique", "需要改进但未提供具体意见")
        # 做一次保底校验，防止 LLM 返回意外值
        critique_type = result.get("critique_type")
        if critique_type not in ("data", "writing", None):
            critique_type = "data"

    except (json.JSONDecodeError, ValueError):
        is_satisfactory = False
        critique = response.content
        critique_type = "data"  # 解析失败时默认重新搜索，更保守

    if is_satisfactory:
        print("   ✅ 报告质量达标，准备输出最终结果")
    else:
        type_label = "数据不足，需重新搜索" if critique_type == "data" else "写作质量问题，需重新撰写"
        print(f"   ⚠️  报告需要改进（第{iteration_count + 1}次迭代）- {type_label}")
        print(f"   改进意见：{critique[:100]}...")

    return {
        "is_satisfactory": is_satisfactory,
        "critique": critique,
        "critique_type": critique_type,
        "iteration_count": iteration_count + 1,
    }

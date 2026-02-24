# main.py
import os
from dotenv import load_dotenv
from graph import build_graph
from utils.save_report import save_report

# 加载.env文件中的环境变量
load_dotenv()


def main():
    print("=" * 55)
    print("     🤖 自动化调研报告生成系统")
    print("     基于 LangGraph + Multi-Agent")
    print("=" * 55)

    # 检查API密钥是否配置
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("❌ 错误：未找到 deepseek_API_KEY，请检查 .env 文件")
        return
    if not os.getenv("TAVILY_API_KEY"):
        print("❌ 错误：未找到 TAVILY_API_KEY，请检查 .env 文件")
        return

    # 获取用户输入的研究主题
    topic = input("\n📌 请输入您的研究主题：").strip()
    if not topic:
        print("❌ 研究主题不能为空！")
        return

    print(f"\n🚀 开始研究主题：「{topic}」")
    print("-" * 55)
    print("流程：Search → Analysis → Writer → Critic → (循环或输出)")
    print("-" * 55)

    # 构建并运行LangGraph工作流
    graph = build_graph()

    initial_state = {
        "topic": topic,
        "search_queries": [],
        "raw_results": [],
        "analysis": "",
        "report": "",
        "critique": "",
        "is_satisfactory": False,
        "iteration_count": 0,
    }

    # 执行整个图，获取最终State
    final_state = graph.invoke(initial_state)

    # 保存报告到本地
    filepath = save_report(final_state)

    print("\n" + "=" * 55)
    print("🎉 报告生成完成！")
    print(f"📄 已保存至：{os.path.abspath(filepath)}")
    print(f"🔄 总迭代次数：{final_state['iteration_count']} 次")
    print("=" * 55)
    print("\n📋 报告预览（前300字）：")
    print("-" * 55)
    print(final_state["report"][:300] + "...\n")


if __name__ == "__main__":
    main()
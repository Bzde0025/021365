# agents/memory_retrieval_agent.py

from utils.vector_store import ResearchVectorStore


def memory_retrieval_agent(state: dict) -> dict:
    """
    在 query_generator 之前运行。

    第一轮：向量库为空，重置单例（清除上一个 topic 的残留数据），直接返回空列表。
    后续轮：用 topic 和 critique 双路召回相关历史片段，
           传给 query_generator（避免重复搜索方向）
           和 analysis_agent（丰富分析上下文）。
    """
    print("\n📚 [Memory Retrieval] 正在召回历史研究记忆...")

    iteration = state.get("iteration_count", 0)

    # 第一轮开始时重置向量库，确保不同 topic 之间互不污染
    if iteration == 0:
        ResearchVectorStore.reset()
        print("   第一轮，向量库已重置，跳过记忆召回")
        return {"retrieved_memory": []}

    store = ResearchVectorStore.get_instance()

    if store.count() == 0:
        print("   向量库为空，跳过记忆召回")
        return {"retrieved_memory": []}

    topic = state["topic"]
    critique = state.get("critique", "")

    # 用 topic 宽泛召回整体相关内容
    topic_memories = store.search(topic, n_results=6, min_similarity=0.65)

    # 用 critique 精准召回与当前报告缺陷相关的已知内容
    # 例如 critique 指出「缺少数据支撑」，召回到的历史片段可能直接补上
    critique_memories = []
    if critique:
        critique_memories = store.search(critique, n_results=3, min_similarity=0.65)

    # 合并去重（保持顺序）
    seen: set[str] = set()
    all_memories: list[str] = []
    for m in topic_memories + critique_memories:
        if m not in seen:
            seen.add(m)
            all_memories.append(m)

    print(f"   召回历史相关内容：{len(all_memories)} 条（向量库总量：{store.count()} 条）")

    return {"retrieved_memory": all_memories}
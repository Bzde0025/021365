# agents/dedup_filter_agent.py

import hashlib
from utils.vector_store import ResearchVectorStore

# ── 过滤参数（可按需调整） ──────────────────────────────────────────
MIN_CONTENT_LENGTH = 50        # 内容部分少于 50 字符直接丢弃
SEMANTIC_DUP_THRESHOLD = 0.92  # 余弦相似度超过此值视为近似重复


def _extract_content(result: str) -> str:
    """从格式化字符串中提取实际内容部分"""
    for line in result.split("\n"):
        if line.startswith("内容："):
            return line.replace("内容：", "").strip()
    return result.strip()


def _passes_quality_check(result: str) -> bool:
    """
    启发式质量检查。
    目前规则：提取内容部分，长度不足 MIN_CONTENT_LENGTH 则过滤。
    可扩展：检查是否包含关键词、是否为错误页面内容等。
    """
    content = _extract_content(result)
    return len(content) >= MIN_CONTENT_LENGTH


def dedup_filter_agent(state: dict) -> dict:
    """
    搜索 fan-in 之后、analysis_agent 之前运行。

    三步过滤流水线：
      Step 1 - 精确去重：MD5 hash，O(n)，零成本
      Step 2 - 启发式质量过滤：内容长度、格式有效性
      Step 3 - 语义去重：对比向量库已有内容，过滤近似重复

    过滤后将高质量新结果写入向量库，
    供后续轮次的 memory_retrieval_agent 召回使用。
    """
    print("\n🧹 [Dedup Filter] 正在去重和质量过滤...")

    raw_results: list[str] = state.get("raw_results", [])
    iteration: int = state.get("iteration_count", 0)
    store = ResearchVectorStore.get_instance()

    total_in = len(raw_results)

    # ── Step 1: 精确去重（hash） ──────────────────────────────────────
    seen_hashes: set[str] = set()
    after_exact: list[str] = []
    for result in raw_results:
        h = hashlib.md5(result.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            after_exact.append(result)

    print(f"   Step1 精确去重：{total_in} → {len(after_exact)} 条")

    # ── Step 2: 启发式质量过滤 ────────────────────────────────────────
    after_quality = [r for r in after_exact if _passes_quality_check(r)]
    filtered_by_quality = len(after_exact) - len(after_quality)
    print(f"   Step2 质量过滤：丢弃 {filtered_by_quality} 条低质量结果，保留 {len(after_quality)} 条")

    # ── Step 3: 语义去重（对比向量库已有内容） ───────────────────────
    # 注意：第一轮向量库为空，此步骤相当于直接通过
    after_semantic: list[str] = []
    semantic_dup_count = 0

    for result in after_quality:
        if store.is_near_duplicate(result, threshold=SEMANTIC_DUP_THRESHOLD):
            semantic_dup_count += 1
        else:
            after_semantic.append(result)

    print(f"   Step3 语义去重：过滤掉 {semantic_dup_count} 条与历史内容近似重复的结果")
    print(f"   最终保留：{len(after_semantic)} 条高质量新结果")

    # ── 写入向量库（供后续轮次记忆召回） ────────────────────────────
    added = store.add(after_semantic, iteration=iteration)
    print(
        f"   ✅ 已将 {added} 条新结果写入向量库"
        f"（当前库总量：{store.count()} 条）"
    )

    return {
        "raw_results": after_semantic,
        "filtered_results_count": len(after_semantic),
    }
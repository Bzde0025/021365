# utils/save_report.py
import os
from datetime import datetime


def save_report(state: dict, output_dir: str = "reports") -> str:
    """
    将最终报告保存为本地Markdown文件
    返回保存的文件路径
    """
    # 如果reports目录不存在则自动创建
    os.makedirs(output_dir, exist_ok=True)

    # 生成文件名：时间戳_主题前20字符.md
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    topic_safe = state["topic"].replace(" ", "_").replace("/", "_")[:20]
    filename = f"{timestamp}_{topic_safe}.md"
    filepath = os.path.join(output_dir, filename)

    # 构建完整报告内容（报告正文 + 元数据）
    meta_info = f"""

---

## 报告元数据

| 项目 | 内容 |
|------|------|
| 研究主题 | {state['topic']} |
| 生成时间 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
| 迭代次数 | {state['iteration_count']} 次 |
| 最终质量 | {'✅ 达标' if state['is_satisfactory'] else '⚠️ 强制输出'} |
| 搜索关键词 | {', '.join(state.get('search_queries', []))} |
"""

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(state["report"])
        f.write(meta_info)

    return filepath
# utils/llm.py
import os
from langchain_openai import ChatOpenAI
def get_llm(temperature: float = 0) -> ChatOpenAI:
    """
    统一的LLM工厂函数
    DeepSeek API与OpenAI格式兼容
    """
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()

    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY 环境变量未设置或为空")

    return ChatOpenAI(
        model="deepseek-chat",
        api_key=api_key,
        base_url="https://api.deepseek.com",
        temperature=temperature,
    )
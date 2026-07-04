# 使用AI大模型

import os

from langchain_community.tools import TavilySearchResults
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, ToolMessage


class NvidiaChatOpenAI(ChatOpenAI):
    """专门适配 NVIDIA API 的 ChatOpenAI 子类。"""
    def _get_request_payload(self, messages: list, *, stop: list | None = None, **kwargs) -> dict:
        """重写请求负载构建，对 NVIDIA API 做兼容处理。"""
        from langchain_openai.chat_models.base import (
            _convert_message_to_dict, _convert_from_v1_to_chat_completions,
        )
        payload = {**self._default_params, **kwargs}
        if self._use_responses_api(payload):
            from langchain_openai.chat_models import _construct_responses_api_payload
            payload = _construct_responses_api_payload(messages, payload)
        else:
            payload["messages"] = []
            for idx, m in enumerate(messages):
                if isinstance(m, AIMessage):
                    d = _convert_message_to_dict(_convert_from_v1_to_chat_completions(m))
                else:
                    d = _convert_message_to_dict(m)

                # 修复1: assistant + tool_calls 时 content 必须为 null
                if d.get("role") == "assistant" and "tool_calls" in d and d.get("content") == "":
                    d["content"] = None

                # 修复2: tool 角色的 content 必须是字符串，不是 list
                if d.get("role") == "tool" and isinstance(d.get("content"), list):
                    text_parts = []
                    for part in d["content"]:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text_parts.append(part["text"])
                        elif isinstance(part, str):
                            text_parts.append(part)
                    d["content"] = "".join(text_parts)

                payload["messages"].append(d)
        return payload

# llm = ChatOpenAI(
#     temperature=0,
#     model="GLM-4-0520",
#     openai_api_key="4afc2ced3f174bc89dd17b3e47d2586d.qqcyAW2zEEqj5rY3",
#     openai_api_base="https://open.bigmodel.cn/api/paas/v4/",
# )


# llm = ChatOpenAI(   # 用的自己的服务器部署的大模型
#     temperature=0.8,
#     model="Qwen-7B",
#     openai_api_key="EMPTY",
#     openai_api_base="http://localhost:6006/v1"
# )

# llm = ChatOpenAI(  # openai的
#     temperature=0,
#     model='gpt-4o',
#     api_key="sk-doD81WgxSoF9A6xYzhgW7GUh5frRwPETI8mDq3ce4UaWnCPF",
#     base_url="https://xiaoai.plus/v1")

# llm = ChatOpenAI(  # openai的
#     temperature=0,
#     model='claude-3-7-sonnet-20250219',
#     api_key="sk-doD81WgxSoF9A6xYzhgW7GUh5frRwPETI8mDq3ce4UaWnCPF",
#     base_url="https://xiaoai.plus/v1")

# llm = ChatOpenAI(
#     temperature=0,
#     model='deepseek-chat',
#     api_key="sk-6c90758171ea4cf799171ec689a26444",
#     base_url="https://api.deepseek.com")
llm = NvidiaChatOpenAI(  # openai的
    temperature=0.8,
    model='openai/gpt-oss-120b',
    api_key=os.getenv("NVIDIA_API_KEY"),
    base_url="https://integrate.api.nvidia.com/v1")


# 初始化搜索工具，限制结果数量为2
os.environ["TAVILY_API_KEY"] = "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"
tavily_tool = TavilySearchResults(max_results=1)
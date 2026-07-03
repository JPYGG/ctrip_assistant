import os
from datetime import datetime

from langchain_community.tools import TavilySearchResults
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_openai import ChatOpenAI

from graph_chat.state import State
from tools.car_tools import search_car_rentals, book_car_rental, update_car_rental, cancel_car_rental
from tools.flights_tools import fetch_user_flight_information, search_flights, update_ticket_to_new_flight, \
    cancel_ticket
from tools.hotels_tools import search_hotels, book_hotel, update_hotel, cancel_hotel
from tools.retriever_vector import lookup_policy
from tools.trip_tools import search_trip_recommendations, book_excursion, update_excursion, cancel_excursion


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

class CtripAssistant:

    # 自定义一个类，表示流程图的一个节点（复杂的）

    def __init__(self, runnable: Runnable):
        """
        初始化助手的实例。
        :param runnable: 可以运行对象，通常是一个Runnable类型的
        """
        self.runnable = runnable

    def __call__(self, state: State, config: RunnableConfig):
        """
        调用节点，执行助手任务
        :param state: 当前工作流的状态
        :param config: 配置: 里面有旅客的信息
        :return:
        """
        while True:
            # 创建了一个无限循环，它将一直执行直到：从 self.runnable 获取的结果是有效的。
            # 如果结果无效（例如，没有工具调用且内容为空或内容不符合预期格式），循环将继续执行，
            configuration = config.get('configurable', {})
            user_id = configuration.get('passenger_id', None)
            state = {**state, 'user_info': user_id}  # 从配置中得到旅客的ID，也追加到state
            try:
                result = self.runnable.invoke(state)
            except Exception as e:
                print(f"\n[DEBUG] LLM 调用异常: {e}\n")
                # 如果第一次失败，尝试移除最近的 AI+Tool 消息对后重试一次
                messages = list(state["messages"])
                removed = 0
                while messages and removed < 2:
                    last = messages[-1]
                    if isinstance(last, (AIMessage, ToolMessage)):
                        messages.pop()
                        removed += 1
                    else:
                        break
                if removed > 0:
                    try:
                        state = {**state, "messages": messages}
                        result = self.runnable.invoke(state)
                    except Exception as e2:
                        print(f"\n[DEBUG] LLM 重试也异常: {e2}\n")
                        return {'messages': [("assistant", "抱歉，处理您的请求时遇到了问题。请重新描述您的需求。")]}
                else:
                    return {'messages': [("assistant", "抱歉，处理您的请求时遇到了问题。请重新描述您的需求。")]}
            # 如果，runnable执行完后，没有得到一个实际的输出
            if not result.tool_calls and (  # 如果结果中没有工具调用，并且内容为空或内容列表的第一个元素没有"text"，则需要重新提示用户输入。
                    not result.content
                    or isinstance(result.content, list)
                    and not result.content[0].get("text")
            ):
                messages = state["messages"] + [("user", "请提供一个真实的输出作为回应。")]
                state = {**state, "messages": messages}
            else:  # 如果： runnable执行后已经得到，想要的输出，则退出循环
                break
        return {'messages': result}


# 初始化搜索工具，限制结果数量为2
os.environ["TAVILY_API_KEY"] = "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"
tavily_tool = TavilySearchResults(max_results=1)

# 定义“只读”工具列表，这些工具不需要用户确认即可使用
safe_tools = [
    tavily_tool,  # 搜索结果，例如航班信息
    fetch_user_flight_information,       # 获取用户的航班信息
    search_flights,                      # 搜索航班
    lookup_policy,                       # 查看公司政策
    search_car_rentals,                  # 搜索租车选项
    search_hotels,                       # 搜索酒店
    search_trip_recommendations,         # 搜索旅行推荐
]

# 定义敏感工具列表，这些工具会更改用户的预订
sensitive_tools = [
    update_ticket_to_new_flight,         # 更新航班票务到新航班
    cancel_ticket,                       # 取消票务
    book_car_rental,                     # 预订租车
    update_car_rental,                   # 更新租车预订
    cancel_car_rental,                   # 取消租车预订
    book_hotel,                          # 预订酒店
    update_hotel,                        # 更新酒店预订
    cancel_hotel,                        # 取消酒店预订
    book_excursion,                      # 预订短途旅行
    update_excursion,                    # 更新短途旅行预订
    cancel_excursion,                    # 取消短途旅行预订
]

#  用于后续判断是否需要用户确认
sensitive_tool_names = {t.name for t in sensitive_tools}


def create_assistant_node() -> CtripAssistant:
    """
    创建一个助手节点
    :return: 返回一个助手节点对象
    """
    llm = NvidiaChatOpenAI(  # openai的
        temperature=0,
        model='openai/gpt-oss-120b',
        api_key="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",
        base_url="https://integrate.api.nvidia.com/v1")

    # 创建主要助理使用的提示模板
    primary_assistant_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "您是携程瑞士航空公司的客户服务助理。优先使用提供的工具搜索航班、公司政策和其他信息来帮助用户的查询。"
                "搜索时，请坚持不懈。如果第一次搜索没有结果，扩大您的查询范围。"
                "如果搜索为空，在放弃之前扩展您的搜索。\n\n当前用户:\n<User>\n{user_info}\n</User>"
                "\n当前时间: {time}.",
            ),
            ("placeholder", "{messages}"),
        ]
    ).partial(time=datetime.now())

    runnable = primary_assistant_prompt | llm.bind_tools(safe_tools + sensitive_tools)
    return CtripAssistant(runnable)  # 创建一个类的实例

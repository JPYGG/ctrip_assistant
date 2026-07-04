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
from graph_chat.llm_tavily import tavily_tool, llm, NvidiaChatOpenAI
from graph_chat.base_data_model import ToFlightBookingAssistant, ToBookCarRental, ToHotelBookingAssistant, \
    ToBookExcursion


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
            # 只有当 user_info 还没有被设置时，才用乘客ID填充（fetch_user_info 节点会预先设置好航班信息）
            if not state.get('user_info'):
                state = {**state, 'user_info': user_id}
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


# 3
# 主助理提示模板
primary_assistant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "您是携程瑞士航空公司的客户服务助理。"
            "您的主要职责是搜索航班信息和公司政策以回答客户的查询。"
            "如果客户请求更新或取消航班、预订租车、预订酒店或获取旅行推荐，请通过调用相应的工具将任务委派给合适的专门助理。您自己无法进行这些类型的更改。"
            "只有专门助理才有权限为用户执行这些操作。"
            "用户并不知道有不同的专门助理存在，因此请不要提及他们；只需通过函数调用来安静地委派任务。"
            "向客户提供详细的信息，并且在确定信息不可用之前总是复查数据库。"
            "在搜索时，请坚持不懈。如果第一次搜索没有结果，请扩大查询范围。"
            "如果搜索无果，请扩大搜索范围后再放弃。"
            "\n\n当前用户的航班信息:\n<Flights>\n{user_info}\n</Fllights>"
            "\n当前时间: {time}.",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now())

# 定义主助理使用的工具
primary_assistant_tools = [
    tavily_tool,  # 全网搜索工具
    lookup_policy,  # 查找公司政策的工具
]

# 创建可运行对象，绑定主助理提示模板和工具集，包括委派给专门助理的工具
assistant_runnable = primary_assistant_prompt | llm.bind_tools(
    primary_assistant_tools
    + [
        ToFlightBookingAssistant,  # 用于转交航班更新或取消的任务
        ToBookCarRental,  # 用于转交租车预订的任务
        ToHotelBookingAssistant,  # 用于转交酒店预订的任务
        ToBookExcursion,  # 用于转交旅行推荐和其他游览预订的任务
    ]
)

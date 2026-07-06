from typing import TypedDict, Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


def update_dialog_stack(left: list[str] | None, right: str | None) -> list[str]:
    """更新当前激活的子助手栈。"""
    if left is None:
        left = []
    if right is None:
        return left
    if right == "pop":
        return left[:-1]
    return [*left, right]


# 状态类
class State(TypedDict):
    """
    定义状态字典的结构。

    参数:
        messages (list[AnyMessage]): 消息列表。
        user_info (str): 用户信息。
        dialog_state (list[str]): 当前激活的子助手栈。
    """
    messages: Annotated[list[AnyMessage], add_messages]
    user_info: str
    dialog_state: Annotated[list[str], update_dialog_stack]

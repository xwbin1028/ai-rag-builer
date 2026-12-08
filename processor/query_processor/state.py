import copy
from typing import TypedDict, List, NotRequired


class QueryGraphState(TypedDict, total=False):
    """
    查询流程图状态
    包含整个查询流程中传递的所有数据。
    """
    session_id: str              # 会话ID
    message_id: str              # 消息ID

    original_query: str          # 用户原始问题

    # 检索过程中的中间数据
    embedding_chunks: list       # 普通向量检索回来的切片
    hyde_embedding_chunks: list  # 已向量化的假设性问题切片
    web_search_docs: list        # 网络搜索回来的文档

    # 排序过程中的数据
    rrf_chunks: list             # RRF 融合排序后的切片
    reranked_docs: list          # 重排序后的最终 Top-K 文档

    # 生成过程中的数据
    prompt: str                  # 组装好的 Prompt
    answer: str                  # 最终生成的答案 (拒绝/澄清/回答)

    # 辅助信息
    item_names: List[str]        # 提取出的商品名称
    rewritten_query: str         # 改写后的问题
    history: list                # 历史对话记录
    is_stream: bool              # 是否流式输出


GRAPH_DEFAULT_STATE: QueryGraphState = {
    "session_id": "",
    "message_id": "",
    "original_query": "",
    "embedding_chunks": [],
    "hyde_embedding_chunks": [],
    "web_search_docs": [],
    "rrf_chunks": [],
    "reranked_docs": [],
    "prompt": "",
    "answer": "",
    "item_names": [],
    "rewritten_query": "",
    "history": [],
    "is_stream": False,
}


def create_default_state(**kwargs) -> QueryGraphState:
    """
    创建带初始值的新状态.

    深拷贝默认模板, 避免任务间共享可变对象.

    Args:
        **kwargs: 需要覆盖的字段.

    Returns:
        QueryGraphState: 新状态.
    """
    new_state: QueryGraphState = copy.deepcopy(GRAPH_DEFAULT_STATE)
    new_state.update(kwargs)  # type: ignore[typeddict-item]
    return new_state


def get_default_state() -> QueryGraphState:
    """
    创建完全默认的状态.

    Returns:
        QueryGraphState: 新状态.
    """
    return create_default_state()
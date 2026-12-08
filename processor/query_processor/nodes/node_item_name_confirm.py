from processor.base import BaseNode
from processor.query_processor.state import QueryGraphState


class NodeItemNameConfirm(BaseNode):
    """
    节点功能：确认用户问题中的核心商品名称。
    """
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """
        print("意图识别节点 is running ...")

        # return state
        return state

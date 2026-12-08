from processor.base import BaseNode
from processor.query_processor.state import QueryGraphState


class NodeRerank(BaseNode):

    name: str = "node_rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("结果重排序 is running ...")

        return state
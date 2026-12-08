from processor.base import BaseNode
from processor.query_processor.state import QueryGraphState


class NodeRrf(BaseNode):

    name: str = "node_rrf"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("rrf算法融合 is running ...")

        return state
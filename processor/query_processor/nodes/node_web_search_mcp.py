from processor.base import BaseNode
from processor.query_processor.state import QueryGraphState


class NodeWebSearchMcp(BaseNode):

    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("联网搜索 is running ...")

        # return state
        return {"web_search_docs": []}
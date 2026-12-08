from processor.base import BaseNode
from processor.query_processor.state import QueryGraphState


class NodeSearchEmbedding(BaseNode):
    name: str = "node_search_embedding"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """
        print("原始问题向量检索 is running ...")

        # return state
        return {"embedding_chunks": []}

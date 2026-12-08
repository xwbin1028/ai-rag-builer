from processor.base import BaseNode
from processor.query_processor.state import QueryGraphState


class NodeSearchEmbeddingHyde(BaseNode):

    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("假设性问题向量检索 is running ...")

        # return state
        return {"hyde_embedding_chunks": []}
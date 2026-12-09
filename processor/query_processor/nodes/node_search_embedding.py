import json

from config.milvus_config import milvus_config
from processor.base import BaseNode
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import get_milvus_client, hybrid_search, create_hybrid_search_requests


class NodeSearchEmbedding(BaseNode):
    name: str = "node_search_embedding"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """
        print("原始问题向量检索 is running ...")

        # 条件
        item_names = state.get("item_names", [])  # 标量过滤条件
        query = state.get("rewritten_query", {})  # 搜索问题

        # 向量化
        embeddings = generate_embeddings([query])
        dense_vector = embeddings["dense"][0]
        sparse_vector = embeddings["sparse"][0]

        # 向量搜索
        client = get_milvus_client()
        collection_name = milvus_config.chunks_collection

        reqs = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            expr=f'item_name in {item_names}'  # 标量条件过滤
        )

        response = hybrid_search(
            client=client,
            collection_name=collection_name,
            reqs=reqs,
            ranker_weights=(0.8, 0.2),
            output_fields=["chunk_id", "content", "item_name"]
        )

        # return state
        return {"embedding_chunks": [response[0] if response else []]}


if __name__ == "__main__":
    init_state = {
        "item_names": ["华为MateBookB5-440笔记本电脑", "百度一下"],
        "rewritten_query": "你好，帮我查询一下b5电脑的安装流程?"
    }
    response = NodeSearchEmbedding().process(state=init_state)
    print(json.dumps(response, ensure_ascii=False, indent=4))

from config.milvus_config import milvus_config
from processor.base import BaseNode
from processor.query_processor.prompt.search_embedding_hyde import HYDE_PROMPT
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search


class NodeSearchEmbeddingHyde(BaseNode):
    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑：先让ai对rewritten_query进行补充和扩展，在用扩展后问题进行向量搜索
        """

        print("假设性问题向量检索 is running ...")

        # 0 获取参数
        item_names = state["item_names"]
        rewritten_query = state["rewritten_query"]

        # 1 大模型假设性补充文档
        hyde_doc = self._step_1_create_embedding_hyde_doc(rewritten_query)
        print("hyde_doc is {}".format(hyde_doc))

        # 2 向量假设文档搜索
        response = self._step_2_search_embedding_hyde(
            rewritten_query=rewritten_query,
            hyde_doc=hyde_doc,
            item_names=item_names
        )
        print(response[0])

        # 3 结果解析
        return {"hyde_embedding_chunks": [response[0] if response else []], "hyde_doc": hyde_doc}

    # 步骤1-生成假设性文档
    def _step_1_create_embedding_hyde_doc(self, rewritten_query):
        print("假设性文档节点,_step_1_create_embedding_hyde_doc...")
        # ai
        ai_client = get_llm_client()

        # 提示词
        hyde_prompt = HYDE_PROMPT.format(rewritten_query=rewritten_query)

        # 调用模型
        hyde_doc = ai_client.invoke(hyde_prompt).content

        return hyde_doc

    # 步骤2-假设性搜索
    def _step_2_search_embedding_hyde(self, rewritten_query, hyde_doc, item_names):

        # 拼接上下文
        embedding_context = rewritten_query + " " + hyde_doc

        # 向量化
        embeddings = generate_embeddings([embedding_context])
        dense_vector = embeddings["dense"][0]
        sparse_vector = embeddings["sparse"][0]

        # 检索
        milvus_client = get_milvus_client()
        collection_name= milvus_config.chunks_collection
        reqs = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            expr=f'item_name in {item_names}',
        )
        response = hybrid_search(
            client=milvus_client,
            collection_name=collection_name,
            reqs=reqs,
            output_fields=["chunk_id", "content", "item_name"]
        )

        return response


if __name__ == "__main__":
    init_state = {
        "item_names": ["华为MateBookB5-440笔记本电脑", "百度一下"],
        "rewritten_query": "你好，帮我查询一下b5电脑的安装流程?"
    }
    response = NodeSearchEmbeddingHyde().process(init_state)
    print(response)

from langchain_core.messages import SystemMessage, HumanMessage
from pymilvus import DataType

from config.milvus_config import milvus_config
from utils.embedding_utils import generate_embeddings
from processor.import_processor.base import BaseNode
from processor.import_processor.prompt.item_name_recognition import ITEM_NAME_SYSTEM_PROMPT
from processor.import_processor.state import ImportGraphState
from utils.llm_utils import get_llm_client
from utils.milvus_utils import get_milvus_client,escape_milvus_string


class NodeItemNameRecognition(BaseNode):
    """
    主体识别节点：主体识别与标签提取
    """

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):

        file_title, chunks = self._get_inputs(state)

        context = self._build_context(file_title, chunks)

        item_name = self._call_llm(file_title, context)

        self._update_chunks(state, chunks, item_name)

        dense_vector, sparse_vector = self._generatr_vectors(item_name)

        self._save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector)

        return state

    def _get_inputs(self, state):
        file_title = state.get("file_title")
        if not file_title:
            raise

        chunks = state.get("chunks")
        if not chunks:
            raise
        return file_title, chunks

    def _build_context(self, file_title, chunks):
        # 阈值
        k = self.config.item_name_chunk_k
        chunk_size = self.config.item_name_chunk_size

        parts: list[str] = []
        total_chars = 0

        for index, chunk in enumerate(chunks[:k], start=1):
            chunk_title = chunk.get("title")
            chunk_content = chunk.get("content")

            piece = f"[切片{index}]\n标题:{chunk_title}\n内容:{chunk_content}"
            parts.append(piece)

            # 计算长度
            total_chars += len(piece)

            # 检查长度
            if total_chars > chunk_size:
                break

        # 截断处理
        context = "\n\n".join(parts).strip()
        final_context = context[:chunk_size]

        return final_context

    # 步骤3-调用大模型
    def _call_llm(self, file_title, context):
        print("node_item_name_recognition,_step_3_call_llm is running...")
        if not context:
            return file_title

        # llm
        # ChatOpenAI()
        ai = get_llm_client()

        # 拼接提示词
        prompt = f"""
        请从以下信息中识别出商品名称与型号：
        文件名：{file_title}

        正文切片（用于辅助识别）：
        {context}

        要求：
        1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称。比如：苏伯尓5000W大功率电磁炉；
        2. 返回结果应该只包含商品名称，不要添加任何解释或其他内容；
        3. 如果无法识别商品名称,请返回空字符串。
        """
        messages = [
            SystemMessage(ITEM_NAME_SYSTEM_PROMPT),
            HumanMessage(content=prompt)
        ]

        # 调用
        response = ai.invoke(messages)
        item_name = getattr(response, "content", "").strip()
        item_name = item_name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")

        if not item_name:
            item_name = file_title  # 兜底

        return item_name

    # 步骤4-数据回填
    def _update_chunks(self, state, chunks, item_name):
        state["item_name"] = item_name
        for chunk in chunks:
            chunk["item_name"] = item_name
        return state

    # 步骤5-向量转化
    def _generatr_vectors(self, item_name):
        embeddings = generate_embeddings([item_name])
        item_name_dense_vector = embeddings["dense"][0]
        item_name_sparse_vector = embeddings["sparse"][0]
        return item_name_dense_vector, item_name_sparse_vector

    # 步骤6-向量入库
    def _save_to_milvus(self, state, file_title, item_name, dense_vector, sparse_vector):
        milvus_client = get_milvus_client()

        schema = milvus_client.create_schema(auto_id=True, enable_dynamic_filed=True)
        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="IVF_FLAT",
            metric_type="COSINE",
            params={
                "nlist": 128
            }
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",
                "normalize": True,
                "quantization": "none"
            }
        )

        collection_name = milvus_config.item_name_collection
        if not milvus_client.has_partition(collection_name):
            milvus_client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)

        safe_item_name = escape_milvus_string(item_name)
        filter_expr = f'item_name == "{safe_item_name}"'
        milvus_client.delete(collection_name=collection_name, filter=filter_expr)

        data = {"file_title": file_title, "item_name": item_name, "dense_vector": dense_vector, "sparse_vector": sparse_vector}

        milvus_client.insert(collection_name, [data])
        milvus_client.load_collection(collection_name)

        state["item_name"] = item_name
        pass

import logging

from langchain_core.messages import SystemMessage, HumanMessage
from pymilvus import DataType

from config.milvus_config import milvus_config
from utils.embedding_utils import generate_embeddings
from processor.import_processor.base import BaseNode
from processor.import_processor.prompt.item_name_recognition import ITEM_NAME_SYSTEM_PROMPT
from processor.import_processor.state import ImportGraphState
from utils.llm_utils import get_llm_client
from utils.milvus_utils import get_milvus_client, escape_milvus_string
from processor.import_processor.exceptions import (
    StateFieldError,
    LLMError,
    EmbeddingError,
    MilvusError,
)

logger = logging.getLogger(__name__)


class NodeItemNameRecognition(BaseNode):
    """
    主体识别节点：主体识别与标签提取
    """

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        logger.info("[%s] 开始执行主体识别节点", self.name)

        file_title, chunks = self._get_inputs(state)
        logger.info(
            "[%s] 输入校验通过，file_title=%s，chunks 数量=%d",
            self.name,
            file_title,
            len(chunks),
        )

        context = self._build_context(file_title, chunks)
        logger.info(
            "[%s] 上下文构建完成，上下文长度=%d",
            self.name,
            len(context),
        )

        item_name = self._call_llm(file_title, context)
        logger.info("[%s] 主体识别结果 item_name=%s", self.name, item_name)

        self._update_chunks(state, chunks, item_name)
        logger.info("[%s] 已将 item_name 回填到 state 和 chunks", self.name)

        dense_vector, sparse_vector = self._generatr_vectors(item_name)
        logger.info(
            "[%s] 向量生成完成，dense_dim=%s，sparse_len=%s",
            self.name,
            len(dense_vector) if dense_vector is not None else -1,
            len(sparse_vector) if sparse_vector is not None else -1,
        )

        self._save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector)
        logger.info("[%s] 向量入库完成，item_name=%s", self.name, item_name)

        logger.info("[%s] 主体识别节点执行完成", self.name)
        return state

    def _get_inputs(self, state):
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(
                node_name=self.name,
                field_name="file_title",
                expected_type=str,
                message="状态字段 'file_title' 缺失或为空，无法进行主体识别",
            )

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(
                node_name=self.name,
                field_name="chunks",
                expected_type=list,
                message="状态字段 'chunks' 缺失或为空，无法进行主体识别",
            )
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
        logger.info("[%s] 开始调用 LLM 识别商品名称", self.name)
        if not context:
            logger.warning(
                "[%s] 上下文为空，直接使用 file_title 作为 item_name=%s",
                self.name,
                file_title,
            )
            return file_title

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
            HumanMessage(content=prompt),
        ]

        try:
            response = ai.invoke(messages)
        except Exception as e:
            raise LLMError(
                node_name=self.name,
                cause=e,
                message=f"调用 LLM 识别商品名称失败，file_title={file_title}",
            )

        item_name = getattr(response, "content", "").strip()
        item_name = (
            item_name.replace(" ", "")
            .replace("\n", "")
            .replace("\t", "")
            .replace("\r", "")
        )

        if not item_name:
            logger.warning(
                "[%s] LLM 未识别出商品名称，使用 file_title 兜底：%s",
                self.name,
                file_title,
            )
            item_name = file_title

        return item_name

    # 步骤4-数据回填
    def _update_chunks(self, state, chunks, item_name):
        state["item_name"] = item_name
        for chunk in chunks:
            chunk["item_name"] = item_name
        return state

    # 步骤5-向量转化
    def _generatr_vectors(self, item_name):
        try:
            embeddings = generate_embeddings([item_name])
        except Exception as e:
            raise EmbeddingError(
                node_name=self.name,
                cause=e,
                message=f"生成 item_name 向量失败，item_name={item_name}",
            )

        item_name_dense_vector = embeddings["dense"][0]
        item_name_sparse_vector = embeddings["sparse"][0]
        return item_name_dense_vector, item_name_sparse_vector

    # 步骤6-向量入库
    def _save_to_milvus(self, state, file_title, item_name, dense_vector, sparse_vector):
        milvus_client = get_milvus_client()

        try:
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
                params={"nlist": 128},
            )
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_vector_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={
                    "inverted_index_algo": "DAAT_MAXSCORE",
                    "normalize": True,
                    "quantization": "none",
                },
            )

            collection_name = milvus_config.item_name_collection
            if not milvus_client.has_collection(collection_name=collection_name):
                logger.info(
                    "[%s] collection 不存在，创建 collection：%s",
                    self.name,
                    collection_name,
                )
                milvus_client.create_collection(
                    collection_name=collection_name,
                    schema=schema,
                    index_params=index_params,
                )

            safe_item_name = escape_milvus_string(item_name)
            filter_expr = f'item_name == "{safe_item_name}"'
            milvus_client.delete(collection_name=collection_name, filter=filter_expr)

            data = {
                "file_title": file_title,
                "item_name": item_name,
                "dense_vector": dense_vector,
                "sparse_vector": sparse_vector,
            }

            milvus_client.insert(collection_name, [data])
            milvus_client.load_collection(collection_name)
        except Exception as e:
            raise MilvusError(
                node_name=self.name,
                cause=e,
                message=f"item_name 向量入库失败，collection={milvus_config.item_name_collection}，item_name={item_name}",
            )

        state["item_name"] = item_name
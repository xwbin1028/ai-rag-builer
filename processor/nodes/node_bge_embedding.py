import logging

from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState
from processor.import_processor.exceptions import StateFieldError
from utils.embedding_utils import generate_embeddings
logger = logging.getLogger(__name__)


class NodeBGEEmbedding(BaseNode):
    """
    混合向量化节点：使用 BGE-M3 模型将文本转换为向量
    """

    name = "node_bge_embedding"

    def process(self, state: ImportGraphState):
        logger.info("[%s] 开始执行向量化节点", self.name)

        chunks = self._validate_paths(state)
        logger.info(
            "[%s] 输入校验通过，待向量化 chunks 数量=%d",
            self.name,
            len(chunks),
        )

        logger.info("[%s] 开始调用 BGE-M3 生成混稠密跟稀疏向量", self.name)
        output_data = self._generate_embeddings(chunks)

        output_count = len(output_data) if isinstance(output_data, (list, tuple)) else -1
        logger.info(
            "[%s] 混稠密跟稀疏向量生成完成，输出 chunks 数量=%s",
            self.name,
            output_count,
        )

        state["chunks"] = output_data
        logger.info("[%s] 已将向量结果回填到 state['chunks']", self.name)

        logger.info("[%s] 向量化节点执行完成", self.name)
        return state

    def _validate_paths(self, state):
        chunks = state.get("chunks")

        if not chunks:
            raise StateFieldError(
                node_name=self.name,
                field_name="chunks",
                expected_type=list,
                message="状态字段 'chunks' 缺失或为空，无法进行向量化",
            )

        if not isinstance(chunks, list):
            raise StateFieldError(
                node_name=self.name,
                field_name="chunks",
                expected_type=list,
                message=f"状态字段 'chunks' 类型错误，期望 list，实际为 {type(chunks).__name__}",
            )

        logger.debug(
            "[%s] chunks 校验通过，数量=%d",
            self.name,
            len(chunks),
        )
        return chunks

    def _generate_embeddings(self, chunks):
        batch_size = 5
        output_data = []

        for index in range(0, len(chunks), batch_size):
            five_texts = chunks[index, index + batch_size]
            five_ready_texts = []

            for doc in five_texts:
                item_name = doc["item_name"]
                content = doc["content"]
                five_ready_texts.append(f"{item_name}\n{content}")

            embeddings = generate_embeddings(five_ready_texts)

            for j, doc in enumerate(five_texts):
                item = doc.copy()
                dense = embeddings["dense"][j]
                sparse = embeddings["sparse"][j]
                item["dense_vector"] = dense
                item["sparse_vector"] = sparse
                output_data.append(item)

        return output_data

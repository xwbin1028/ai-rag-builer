import logging

from pymilvus import DataType

from config.milvus_config import milvus_config
from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState
from processor.import_processor.exceptions import StateFieldError, MilvusError
from utils.milvus_utils import get_milvus_client, escape_milvus_string

logger = logging.getLogger(__name__)


class NodeImportMilvus(BaseNode):
    """
    导入向量库节点：数据持久化
    """

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        logger.info("[%s] 开始执行向量库导入节点", self.name)

        chunks_json_data = self._check_inputs(state)
        logger.info(
            "[%s] 输入校验通过，待入库 chunks 数量=%d",
            self.name,
            len(chunks_json_data),
        )

        milvus_client = self._prepare_collection()
        logger.info(
            "[%s] collection 准备完成，collection=%s",
            self.name,
            milvus_config.chunks_collection,
        )

        self._clean_old_data(milvus_client, chunks_json_data)

        update_chunks = self._insert_data(milvus_client, chunks_json_data)
        logger.info(
            "[%s] 向量入库完成，回填 chunk_id 数量=%d",
            self.name,
            len(update_chunks) if isinstance(update_chunks, list) else -1,
        )

        state["chunks"] = update_chunks
        logger.info("[%s] 向量库导入节点执行完成", self.name)

        return state

    def _check_inputs(self, state):
        chunks_json_data = state.get("chunks")

        if not chunks_json_data:
            raise StateFieldError(
                node_name=self.name,
                field_name="chunks",
                expected_type=list,
                message="状态字段 'chunks' 缺失或为空，无法导入向量库",
            )

        return chunks_json_data

    def _prepare_collection(self):
        milvus_client = get_milvus_client()

        collection_name = milvus_config.chunks_collection

        if not milvus_client.has_collection(collection_name=collection_name):
            logger.info(
                "[%s] collection 不存在，开始创建：%s",
                self.name,
                collection_name,
            )
            self.create_chunks_collection(milvus_client, collection_name)
        else:
            logger.info(
                "[%s] collection 已存在，直接复用：%s",
                self.name,
                collection_name,
            )

        return milvus_client

    def create_chunks_collection(self, milvus_client, collection_name):
        # 字段
        schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="part", datatype=DataType.INT8)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="AUTOINDEX",
            metric_type="COSINE",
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

        if not milvus_client.has_collection(collection_name=collection_name):
            try:
                milvus_client.create_collection(
                    collection_name=collection_name,
                    schema=schema,
                    index_params=index_params,
                )
            except Exception as e:
                raise MilvusError(
                    node_name=self.name,
                    cause=e,
                    message=f"创建 chunks collection 失败，collection={collection_name}",
                )
            logger.info(
                "[%s] chunks collection 创建成功：%s",
                self.name,
                collection_name,
            )

        return milvus_client

    def _clean_old_data(self, milvus_client, chunks_json_data):
        file_title = chunks_json_data[0]["file_title"]
        logger.info(
            "[%s] 开始按 file_title 清理旧 chunks，file_title=%s",
            self.name,
            file_title,
        )

        self.clear_chunks_by_file_title(milvus_client, file_title)

    def clear_chunks_by_file_title(self, milvus_client, file_title):
        try:
            safe_file_title = escape_milvus_string(file_title)
            milvus_client.delete(
                collection_name=milvus_config.chunks_collection,
                filter=f'file_title=="{safe_file_title}"',
            )
            logger.info(
                "[%s] 旧 chunks 清理完成，file_title=%s",
                self.name,
                file_title,
            )
        except Exception as e:
            raise MilvusError(
                node_name=self.name,
                cause=e,
                message=f"按 file_title 清理 chunks 失败，file_title={file_title}",
            )

    def _insert_data(self, milvus_client, chunks_json_data):
        data_to_insert = []
        for chunk in chunks_json_data:
            item = chunk.copy()
            if "part" not in item:
                item["part"] = 0
            data_to_insert.append(item)

        try:
            insert_result = milvus_client.insert(
                collection_name=milvus_config.chunks_collection,
                data=data_to_insert,
            )
        except Exception as e:
            raise MilvusError(
                node_name=self.name,
                cause=e,
                message=f"chunks 插入 Milvus 失败，待插入数量={len(data_to_insert)}",
            )

        insert_count = insert_result.get("insert_count")
        insert_ids = insert_result.get("ids")

        logger.info(
            "[%s] Milvus 插入成功，insert_count=%s，返回 ids 数量=%s",
            self.name,
            insert_count,
            len(insert_ids) if insert_ids is not None else -1,
        )

        for index, item in enumerate(chunks_json_data):
            item["chunk_id"] = str(insert_ids[index])

        return chunks_json_data
"""
导入流程自定义异常类

统一错误处理，提供更清晰的错误信息；
同时在异常实例化时统一记录日志，业务代码只需 raise 即可。
"""
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ImportProcessError(Exception):
    """导入流程基础异常。

    所有子类在实例化时会自动记录一条 error 级日志（含 node_name、异常信息、
    cause 的 traceback），业务代码无需重复写 logger.error(...)。
    """

    def __init__(self, message: str, node_name: str = "", cause: Exception = None):
        self.node_name = node_name
        self.cause = cause
        super().__init__(message)
        self._log()

    def _log(self) -> None:
        """统一记录异常日志。

        - 仅首次实例化时记录，避免同一异常被反复抛出导致日志重复。
        - cause 为异常实例时附带 traceback。
        """
        if getattr(self, "_logged", False):
            return
        self._logged = True

        # 带上异常类型名，便于日志检索
        template = "[%s] %s"
        if isinstance(self.cause, BaseException):
            logger.error(template, type(self).__name__, self, exc_info=self.cause)
        else:
            logger.error(template, type(self).__name__, self)

    def __str__(self):
        parts = []
        if self.node_name:
            parts.append(f"[{self.node_name}]")
        parts.append(super().__str__())
        if self.cause:
            parts.append(f"(原因: {self.cause})")
        return " ".join(parts)


class StateFieldError(ImportProcessError):
    """状态字段错误。

    从 state 中获取必需字段缺失、为空或类型不符时抛出。

    Attributes:
        field_name: 缺失或无效的字段名称。
        expected_type: 期望的字段类型（可选）。
    """

    def __init__(
        self,
        node_name: str = "",
        field_name: str = "",
        expected_type: type = None,
        message: str = "",
        cause: Exception = None,
    ):
        self.field_name = field_name
        self.expected_type = expected_type
        if not message:
            message = f"状态字段 '{field_name}' 缺失或无效"
            if expected_type:
                message += f"，期望类型: {expected_type.__name__}"
        super().__init__(message, node_name=node_name, cause=cause)


class PathError(ImportProcessError):
    """路径处理错误。

    当文件路径非法、不存在、类型不符或访问受限时抛出。

    Attributes:
        path: 出错的路径（已转为 str）。
        operation: 出错的路径操作，如 resolve/exists/is_file/read。
    """

    def __init__(
        self,
        path: str | Path = "",
        operation: str = "",
        message: str = "",
        node_name: str = "",
        cause: Exception = None,
    ):
        self.path = str(path)
        self.operation = operation
        if not message:
            message = f"路径处理失败: '{self.path}'"
            if operation:
                message += f" (操作: {operation})"
        super().__init__(message, node_name=node_name, cause=cause)

    def __str__(self):
        base = super().__str__()
        return f"{base} [path={self.path!r}, op={self.operation or '-'}]"


class ValidationError(ImportProcessError):
    """数据验证错误：输入数据不符合预期。

    Attributes:
        field: 出错的字段名（可选）。
        value: 出错的原始值（可选）。
    """

    def __init__(
        self,
        field: str = "",
        value: object = None,
        message: str = "",
        node_name: str = "",
        cause: Exception = None,
    ):
        self.field = field
        self.value = value
        if not message:
            message = f"数据验证失败: {field}={value!r}"
        super().__init__(message, node_name=node_name, cause=cause)


class ConfigurationError(ImportProcessError):
    """配置错误：环境变量缺失或配置值无效"""
    pass


class FileProcessingError(ImportProcessError):
    """文件处理错误：文件不存在、格式错误、读写失败"""
    pass


class PdfConversionError(FileProcessingError):
    """PDF 转换错误：MinerU 转换失败"""
    pass


class ImageProcessingError(FileProcessingError):
    """图片处理错误：图片总结、上传失败"""
    pass


class DocumentSplitError(ImportProcessError):
    """文档切分错误：切分逻辑异常"""
    pass


class EmbeddingError(ImportProcessError):
    """向量化错误：模型调用失败、向量生成异常"""
    pass


class LLMError(ImportProcessError):
    """LLM 调用错误：API 调用失败、响应解析失败"""
    pass


class StorageError(ImportProcessError):
    """存储错误：数据库操作失败"""
    pass


class MilvusError(StorageError):
    """Milvus 存储错误"""
    pass


class MinioError(StorageError):
    """MinIO 存储错误"""
    pass
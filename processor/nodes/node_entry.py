from processor.import_processor.state import *
from processor.import_processor.exceptions import *
from processor.import_processor.base import *


class NodeEntry(BaseNode):
    """入口节点：任务分发"""

    name = "node_entry"

    SUPPORTED_SUFFIXES = {".md", ".pdf"}

    def process(self, state: ImportGraphState):
        task_id: str = state.get("task_id", "")
        file_path: str = state.get("import_file_path")

        if not file_path:
            raise StateFieldError(
                node_name=self.name,
                field_name="import_file_path",
                expected_type=str,
                message=f"[{task_id}] import_file_path 为空: {file_path!r}",
            )

        file_path_obj = Path(file_path)

        if not file_path_obj.exists():
            raise PathError(
                path=file_path_obj,
                operation="exists",
                node_name=self.name,
                message=f"[{task_id}] 文件不存在: {file_path_obj}",
            )

        suffix = file_path_obj.suffix.lower()

        if suffix not in self.SUPPORTED_SUFFIXES:
            raise ValidationError(
                node_name=self.name,
                field="import_file_path",
                value=file_path_obj.name,
                message=f"[{task_id}] 不支持的文件类型: {file_path_obj.name!r}，仅支持 {sorted(self.SUPPORTED_SUFFIXES)}",
            )

        if suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = str(file_path_obj)
        else:
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = str(file_path_obj)

        state["file_title"] = file_path_obj.stem
        return state


if __name__ == "__main__":
    setup_logging()

    init_state = create_default_state(task_id="001",
                                      is_pdf_read_enabled=True,
                                      import_file_path=r"D:\project_dir\ai-rag-builer\doc\华为显示器 B3-241H 用户指南-(SSN-24BZ,VGA,04,zh-cn).pdf")
    node_entry = NodeEntry()

    result = node_entry(init_state)

    logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=4))

import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from processor.import_processor.state import *
from processor.import_processor.exceptions import *
from processor.import_processor.base import *


class NodeDocumentSplit(BaseNode):
    """
    文档切分节点：智能文档切片
    """

    name = "node_document_split"

    def process(self, state: ImportGraphState):

        # 1. 参数校验和数据获取
        md_content, file_title, md_path_obj = self._validates_and_get_data(state)
        # 2. 根据语义进行初步切割
        title_chunks: list[dict[str, Any]] = self._document_split_by_title(md_content)
        # 3. 进行同一个标题下的长度优化处理和添加重叠部分
        chunks: list[dict[str, Any]] = self._improve_chunk_size(title_chunks)
        # 4. 元数据的补充和完善
        append_chunk_meta_data(chunks, file_title)
        # 5. 数据备份
        backup_chunks_json(chunks, md_path_obj)
        # 6. 更新state
        state['chunks'] = chunks
        # 7. 返回结果
        return state

    def _validates_and_get_data(self, state: ImportGraphState) -> tuple[str, str, Path]:
        md_content: str = state.get("md_content")
        md_path: str = state.get("md_path")
        file_title: str = state.get("file_title")

        if not md_path:
            raise StateFieldError(
                node_name=self.name,
                field_name="md_path",
                expected_type=str,
                message=f"[md_path 为空: {md_path!r}",
            )

        md_path_po: Path = Path(md_path)

        if not md_path_po.is_file():
            raise

        if not md_content:
            md_content = md_path_po.read_text(encoding="utf-8")
            if not md_content:
                raise
            state["md_content"] = md_content

        if not file_title:
            file_title = md_path_po.stem

        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

        return md_content, file_title, md_path_po

    def _document_split_by_title(self, md_content: str) -> list[dict[str, Any]]:
        chunks_title: list[dict[str, Any]] = []
        current_title: str = None
        current_title_lines: list[str] = []
        is_code: bool = False
        title_re = re.compile(r"^\s*#{1,6}\s.+")

        md_lines: list[str] = md_content.split("\n")

        for line in md_lines:

            line = line.strip()
            if not line:
                continue

            if line.startswith("```") or line.startswith("~~~"):
                is_code = not is_code
                current_title_lines.append(line)
                continue

            match = title_re.match(line)

            if not is_code and match:
                if current_title and len(current_title_lines) > 1:
                    chunks_title.append(
                        {
                            "title": current_title,
                            "content": "\n".join(current_title_lines)
                        }
                    )

                # 没有标题并且标题行内容为空格
                if not current_title and len(current_title_lines) > 0:
                    current_title = line
                    current_title_lines.append(line)
                    continue

                current_title = line
                current_title_lines = [line]
            else:
                current_title_lines.append(line)
        if current_title and len(current_title_lines) > 1:
            chunks_title.append(
                {
                    "title": current_title,
                    "content": "\n".join(current_title_lines)
                }
            )
        return chunks_title

    def _improve_chunk_size(self, chunks:list[dict[str,Any]]):
        final_chunks: list[dict[str, Any]] = []
        for chunk in chunks:
            if len(chunk.get("content")) > 600:
                final_chunks.extend(_content_split(chunk))
            else:
                final_chunks.append(chunk)
        final_chunks = _content_merge(final_chunks)
        return final_chunks


def _content_split(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    current_title_chunks: list[dict[str, Any]] = []
    content: str = chunk.get("content")
    title: str = chunk.get("title")
    content = content[len(title) + 1:]
    pre_fix: str = title + "\n"
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "；"],
        chunk_size=600 - len(pre_fix),
        chunk_overlap=50
    )
    chunk_list: list[str] = text_splitter.split_text(content)
    for index, chunk_content in enumerate(chunk_list, start=1):
        sub_chunk = {
            "parent_title": title,
            "title": f"{title}_{index}",
            "part": index,
            "content": pre_fix + chunk_content
        }
        current_title_chunks.append(sub_chunk)
    return current_title_chunks


def _content_merge(final_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    base_chunk: dict[str, Any] = None
    for next_chunk in final_chunks:
        if not base_chunk:
            base_chunk = next_chunk
            continue
        if len(base_chunk.get("content")) < 400:
            if base_chunk.get("parent_title") and base_chunk.get("parent_title") == next_chunk.get("parent_title"):
                if (len(base_chunk.get("content")) + len(next_chunk.get("content"))) < 1000:
                    base_chunk['content'] = base_chunk.get("content") + "\n" + next_chunk.get("content")
                else:
                    chunks.append(base_chunk)
                    base_chunk = next_chunk
            else:
                chunks.append(base_chunk)
                base_chunk = next_chunk
        else:
            chunks.append(base_chunk)
            base_chunk = next_chunk
    if base_chunk:
        chunks.append(base_chunk)
    return chunks


def append_chunk_meta_data(chunks: list[dict[str, Any]], file_title: str):
    for chunk in chunks:
        chunk['file_title'] = file_title
        if "part" not in chunk:
            chunk['part'] = 1
        if "parent_title" not in chunk:
            chunk['parent_title'] = chunk['title']


def backup_chunks_json(chunks, md_path_obj: Path):
    chunks_json_obj: Path = md_path_obj.parent / "chunks.json"
    chunks_json_obj.write_text(data=json.dumps(chunks, indent=4, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    setup_logging()

    md_path = r"D:\project_dir\ai-rag-builer\output\万用表RS-12的使用\万用表RS-12的使用_new.md"
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()

    init_state = {
        "md_path": md_path,
        "md_content": md_content,
        "file_title": "万用表RS-12的使用_new.md"
    }
    # 执行文档切分节点
    node_document_split = NodeDocumentSplit()
    result = node_document_split(init_state)

    logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=4))
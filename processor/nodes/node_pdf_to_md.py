import time
import zipfile

from processor.import_processor.state import *
from processor.import_processor.exceptions import *
from processor.import_processor.base import *
from config.mineru_config import mineru_config
import requests
import shutil

class NodePDFToMD(BaseNode):
    """
    PDF 转 Markdown 节点：PDF结构化解析
    """
    name = "node_pdf_to_md"

    PROJECT_ROOT: ClassVar[Path] = Path(__file__).resolve().parents[2]
    DEFAULT_OUTPUT_DIR: ClassVar[Path] = PROJECT_ROOT / "output"

    POLL_TIMEOUT_SECONDS: ClassVar[int] = 600
    POLL_INTERVAL_SECONDS: ClassVar[int] = 3
    HTTP_TIMEOUT_SECONDS: ClassVar[int] = 10

    def process(self, state: ImportGraphState):
        pdf_path_obj, file_dir_obj = self._validate_paths(state)

        full_zip_url = self._upload_and_poll(state, pdf_path_obj)

        md_path = self._download_and_extract(state, full_zip_url, file_dir_obj, pdf_path_obj.stem)

        with open(md_path, "r", encoding="utf-8") as f:
            md_content = f.read()

        state["md_path"] = md_path
        state["md_content"] = md_content
        return state

    def _validate_paths(self, state: ImportGraphState) -> tuple[Path, Path]:
        task_id: str = state.get("task_id", "")
        pdf_path: str = state.get("pdf_path", "")
        file_dir: str = state.get("file_dir", "")

        if not pdf_path:
            raise StateFieldError(
                node_name=self.name,
                field_name="pdf_path",
                expected_type=str,
                message=f"[{task_id}] pdf_path 为空: {pdf_path!r}",
            )

        pdf_path_obj = Path(pdf_path)

        if not pdf_path_obj.exists():
            raise PathError(
                path=pdf_path_obj,
                operation="exists",
                node_name=self.name,
                message=f"[{task_id}] PDF 文件不存在: {pdf_path_obj}",
            )

        file_dir_obj = Path(file_dir) if file_dir else self.DEFAULT_OUTPUT_DIR

        if not file_dir_obj.exists():
            file_dir_obj = self.DEFAULT_OUTPUT_DIR
            file_dir_obj.mkdir(parents=True, exist_ok=True)
            state["file_dir"] = str(file_dir_obj)
            self.logger.info(f"[{task_id}] file_dir 为空或不存在，已使用默认目录: {file_dir_obj}")

        return pdf_path_obj, file_dir_obj

    def _upload_and_poll(self, state: ImportGraphState, pdf_path_obj: Path) -> str:
        task_id: str = state.get("task_id", "")
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {mineru_config.api_token}",
        }

        url = f"{mineru_config.base_url}/file-urls/batch"
        data = {
            "files": [{"name": pdf_path_obj.name}],
            "model_version": "vlm",
        }

        response = requests.post(url, headers=header, json=data, timeout=self.HTTP_TIMEOUT_SECONDS)
        if response.status_code != 200:
            raise PdfConversionError(
                message=f"[{task_id}] 申请上传链接 HTTP {response.status_code}: {response.text}",
                node_name=self.name,
            )

        result = response.json()
        if result["code"] != 0:
            raise PdfConversionError(
                message=f"[{task_id}] 申请上传链接业务错误: {result}",
                node_name=self.name,
            )

        batch_id = result["data"]["batch_id"]
        signed_url = result["data"]["file_urls"][0]

        with open(pdf_path_obj, "rb") as f:
            res_upload = requests.put(signed_url, data=f, timeout=self.HTTP_TIMEOUT_SECONDS)
            if res_upload.status_code != 200:
                raise PdfConversionError(
                    message=f"[{task_id}] 上传 PDF HTTP {res_upload.status_code}: {res_upload.text}",
                    node_name=self.name,
                )
            self.logger.info(f"[{task_id}] PDF 上传成功: {pdf_path_obj.name}")

        poll_url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
        start_time = time.time()

        while True:
            if time.time() - start_time > self.POLL_TIMEOUT_SECONDS:
                raise PdfConversionError(
                    message=f"[{task_id}] 轮询超时({self.POLL_TIMEOUT_SECONDS}s)，batch_id={batch_id}",
                    node_name=self.name,
                )

            try:
                res_poll = requests.get(poll_url, headers=header, timeout=self.HTTP_TIMEOUT_SECONDS)
            except Exception as e:
                self.logger.warning(
                    f"[{task_id}] 轮询请求异常({e})，{self.POLL_INTERVAL_SECONDS}s 后重试"
                )
                time.sleep(self.POLL_INTERVAL_SECONDS)
                continue

            if res_poll.status_code != 200:
                raise PdfConversionError(
                    message=f"[{task_id}] 轮询 HTTP {res_poll.status_code}: {res_poll.text}",
                    node_name=self.name,
                )

            poll_data = res_poll.json()
            if poll_data["code"] != 0:
                raise PdfConversionError(
                    message=f"[{task_id}] 轮询业务错误: {poll_data}",
                    node_name=self.name,
                )

            result_item = poll_data["data"]["extract_result"][0]
            data_state = result_item["state"]

            if data_state == "done":
                full_zip_url = result_item["full_zip_url"]
                self.logger.info(f"[{task_id}] 转换完成，full_zip_url={full_zip_url}")
                return full_zip_url

            if data_state == "failed":
                err_msg = result_item.get("err_msg", "未知错误")
                raise PdfConversionError(
                    message=f"[{task_id}] 转换失败: {err_msg}",
                    node_name=self.name,
                )

            self.logger.info(
                f"[{task_id}] 转换中(state={data_state})，{self.POLL_INTERVAL_SECONDS}s 后重试"
            )
            time.sleep(self.POLL_INTERVAL_SECONDS)

    def _download_and_extract(self, state: ImportGraphState, full_zip_url: str, file_dir_obj: Path,
                              pdf_file_name: str) -> str:
        task_id: str = state.get("task_id", "")

        try:
            resp = requests.get(full_zip_url, timeout=self.HTTP_TIMEOUT_SECONDS)
        except requests.RequestException as e:
            raise PdfConversionError(
                message=f"[{task_id}] 下载结果 zip 异常: {e}",
                node_name=self.name,
                cause=e,
            )

        if resp.status_code != 200:
            raise PdfConversionError(
                message=f"[{task_id}] 下载结果 zip HTTP {resp.status_code}: {full_zip_url}",
                node_name=self.name,
            )

        zip_dir = self.DEFAULT_OUTPUT_DIR
        zip_dir.mkdir(parents=True, exist_ok=True)

        zip_save_path: Path = zip_dir / f"{pdf_file_name}_result.zip"
        zip_save_path.write_bytes(resp.content)
        self.logger.info(f"[{task_id}] 结果 zip 已保存: {zip_save_path}")

        extract_target_dir: Path = zip_dir / pdf_file_name
        if extract_target_dir.exists():
            shutil.rmtree(extract_target_dir)
            self.logger.info(f"[{task_id}] 已清理旧解压目录: {extract_target_dir}")

        extract_target_dir.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(zip_save_path, "r") as zip_file_obj:
                zip_file_obj.extractall(extract_target_dir)
        except zipfile.BadZipFile as e:
            raise PdfConversionError(
                message=f"[{task_id}] 解压 zip 失败(文件损坏?): {zip_save_path}",
                node_name=self.name,
                cause=e,
            )

        self.logger.info(f"[{task_id}] 解压完成: {extract_target_dir}")

        md_files = list(extract_target_dir.rglob("*.md"))
        if not md_files:
            raise PdfConversionError(
                message=f"[{task_id}] 解压目录中未找到 .md 文件: {extract_target_dir}",
                node_name=self.name,
            )

        src_md = next(
            (p for p in md_files if p.name.lower() == "full.md"),
            md_files[0],
        )

        target_md = extract_target_dir / f"{pdf_file_name}.md"
        if src_md != target_md:
            if target_md.exists():
                target_md.unlink()
            shutil.move(str(src_md), str(target_md))
            self.logger.info(
                f"[{task_id}] md 文件已重命名: {src_md.name} -> {target_md.name}"
            )
        else:
            self.logger.info(f"[{task_id}] md 文件名已符合规则: {target_md}")

        return str(target_md)


if __name__ == "__main__":
    setup_logging(logging.INFO)

    init_state = create_default_state(
        task_id="001",
        file_dir=r"D:\project_dir\ai-rag-builer\output",
        pdf_path=r"D:\project_dir\ai-rag-builer\doc\hak180使用说明书.pdf",
    )

    result = NodePDFToMD()(init_state)
    print(json.dumps(result, ensure_ascii=False, indent=4))

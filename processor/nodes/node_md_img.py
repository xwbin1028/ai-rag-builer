import base64
import os
import re
import time
from collections import deque
from typing import Tuple, List, Dict, Deque
from utils.llm_utils import get_llm_client
from utils.minio_utils import *
from processor.import_processor.state import *
from processor.import_processor.exceptions import *
from processor.import_processor.base import *
from minio.deleteobjects import DeleteObject

class NodeMDImg(BaseNode):
    """
    MarkDown图片处理节点：多模态图片理解
    """

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        md_content, md_path_obj, images_dir = self._step_1_get_content(state)

        target_images = self._step_2_scan_images(md_content, images_dir)

        summaries = self._step_3_generate_summaries(md_path_obj.stem, target_images)

        new_md_content = self._step_4_upload_and_replace(md_path_obj.stem, target_images, summaries, md_content)

        new_md_file_path = self._step_5_backup_new_md_file(state["md_path"], new_md_content)

        state["md_content"] = new_md_content
        state["md_path"] = new_md_file_path

        return state

    def _step_1_get_content(self, state: ImportGraphState) -> Tuple[str, Path, Path]:
        md_path = state.get("md_path")
        task_id = state.get("task_id")
        if not md_path:
            raise StateFieldError(
                node_name=self.name,
                field_name="md_path",
                expected_type=str,
                message=f"[{task_id}] md_path 为空: {md_path!r}",
            )

        md_path_obj: Path = Path(md_path)

        if not md_path_obj.exists():
            raise PathError(
                path=md_path_obj,
                operation="exists",
                node_name=self.name,
                message=f"[{task_id}] md 文件不存在: {md_path_obj}",
            )

        md_content = state["md_content"]

        images_dir = md_path_obj.parent / "images"

        return md_content, md_path_obj, images_dir

    def _step_2_scan_images(self, md_content, images_dir) -> List[Tuple[str, str, Tuple[str, str]]]:
        target_images = []

        for image_file  in os.listdir(images_dir):

            file_suffix = os.path.splitext(image_file)[1].lower()

            if file_suffix not in self.config.image_extensions:
                self.logger.warning(f"图片格式不支持{file_suffix}")
                continue

            image_path = str(images_dir / image_file)

            context = self._find_image_in_md(md_content, image_file)

            if not context:
                self.logger.warning(f"图片未被引用{image_file}")
                continue

            target_images.append((image_file, image_path, context))
        return target_images

    def _find_image_in_md(self, md_content, image_file) -> Tuple[str, str]:
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")

        match = pattern.search(md_content)

        if not match:
            return "", ""

        start, end = match.span()

        pre_text = md_content[max(0, start - 100): start]
        post_text = md_content[end:min(len(md_content), end + 100)]
        return pre_text, post_text

    def _step_3_generate_summaries(self, md_stem: str, target_images: List[Tuple[str, str, Tuple[str, str]]]) -> Dict[
        str, str]:
        summaries = {}

        request_times = deque()

        for image_file, image_path, context in target_images:
            self._apply_api_rate_limit(request_times=request_times, max_requests=45)

            summaries[image_file] = self._summarize_image(image_path, md_stem, context)

        return summaries

    def _apply_api_rate_limit(self, request_times: Deque[float], max_requests: int, window_seconds: int = 60):
        current_time = time.time()

        # 1. 清理滑动窗口外的过期请求时间戳，保证队列仅存窗口内的请求
        while request_times and current_time - request_times[0] >= window_seconds:
            request_times.popleft()

        # 2. 窗口内请求数达上限，计算并阻塞等待剩余时间
        if len(request_times) >= max_requests:
            # 计算需要等待的时长（窗口总时长 - 最早请求已存在的时长）
            sleep_duration = window_seconds - (current_time - request_times[0])
            if sleep_duration > 0:
                logging.getLogger().info(
                    f"触发API速率限制，窗口{window_seconds}秒内最多{max_requests}次，需等待：{sleep_duration:.2f} 秒")
                time.sleep(sleep_duration)
                # 等待后更新当前时间，重新清理过期请求（避免等待期间有请求过期）
                current_time = time.time()
                while request_times and current_time - request_times[0] >= window_seconds:
                    request_times.popleft()

        # 3. 记录当前请求时间戳，加入滑动窗口队列
        request_times.append(current_time)
        logging.getLogger().info(f"API请求时间戳已记录，当前{window_seconds}秒窗口内请求数：{len(request_times)}")

    def _summarize_image(self, image_path: str, md_stem: str, context: Tuple[str, str]) -> str:
        with open(image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode("utf-8")

        client = get_llm_client(model=self.config.vl_model)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"""这是"{md_stem}"文件中的一张图片，图片上文部分为"{context[0]}"，下文部分为"{context[1]}"，请用中文简要总结这张图片的内容，用于 Markdown 图片标题。"""
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]

        resp = client.invoke(messages)

        return resp.content.strip().replace("\n", "")

    def _step_4_upload_and_replace(self, md_stem: str, target_images: List[Tuple[str, str, Tuple[str, str]]],
                                   summaries: Dict[str, str], md_content: str) -> str:

        minio_client: Minio = get_minio_client()

        upload_dir = f"{self.config.minio_image_dir}/{md_stem}".replace(" ", "")

        self._clean_minio_directory(minio_client, upload_dir)

        urls = self._upload_images_batch(minio_client, upload_dir, target_images)

        images_info = self._merge_summary_and_url(summaries, urls)

        md_content = self._process_md_file(md_content, images_info)

        return md_content

    def _clean_minio_directory(self, minio_client: Minio, prefix: str):
        objects_to_delete = minio_client.list_objects(self.config.minio_bucket, prefix=prefix, recursive=True)

        delete_list = [DeleteObject(obj) for obj in objects_to_delete]

        if delete_list:
            errors = minio_client.remove_objects(minio_config.bucket_name, delete_list)
            for error in errors:
                self.logger.error(f"删除失败：{error}")

    def _upload_images_batch(self, minio_client: Minio, upload_dir: str, target_images: List[Tuple]) -> Dict[str, str]:
        urls = {}
        for image_path, image_file, _ in target_images:
            object_name = f"{upload_dir}/{image_file}"
            urls[image_file] = self._upload_to_minio(minio_client, image_path, object_name)
        return urls

    def _upload_to_minio(self, minio_client, image_path, object_name):
        minio_client.fput_object(
            bucket_name=self.config.minio_bucket,
            object_name=object_name,
            file_path=image_path,
            content_type=f"image/{os.path.splitext(image_path)[1][1:]}"
        )

        base_url = f"http://{self.config.minio_endpoint}/{self.config.minio_bucket}/{object_name}"

        return base_url

    def _merge_summary_and_url(self, summaries: Dict[str, str], urls: Dict[str, str]) -> Dict[str, Tuple[str, str]]:
        images_info = {}
        
        for images_file, summary in summaries.items():
            if url := urls.get(images_file):
                images_info[images_file] = (summary, url)
                
        return images_info

    def _process_md_file(self, md_content: str, image_info: Dict[str, Tuple[str, str]]) -> str:
        for image_file, (summary, new_url) in image_info.items():
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")

            md_content = pattern.sub(lambda m: f"![{summary}]({new_url})", md_content)

        self.logger.info(f"MD文件图片引用替换完成，共替换{len(image_info)}处图片引用")

        return md_content

    def _step_5_backup_new_md_file(self, origin_md_path: str, md_content: str) -> str:
        new_md_file_name = os.path.splitext(origin_md_path)[0] + "_new.md"


        with open(new_md_file_name, "w", encoding="utf-8") as f:
            f.write(md_content)

        self.logger.info(f"处理后MD文件已保存，新文件路径：{new_md_file_name}")

        return new_md_file_name

if __name__ == "__main__":

    setup_logging()

    md_path = r"D:\project_dir\ai-rag-builer\output\hak180使用说明书\hak180使用说明书.md"
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()

    init_state = {
        "md_path": md_path,
        "md_content": md_content
    }

    node_md_img = NodeMDImg()
    result = node_md_img(init_state)

    logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=4))


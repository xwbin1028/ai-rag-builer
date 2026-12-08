from processor.base import BaseNode
from processor.query_processor.state import QueryGraphState


class NodeAnswerOutput(BaseNode):

    name: str = "node_answer_output"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("答案生成 is running ...")

        return state
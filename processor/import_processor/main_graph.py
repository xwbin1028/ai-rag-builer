from langgraph.constants import END
from langgraph.graph import StateGraph

from processor.base import setup_logging
from processor.import_processor.state import ImportGraphState, create_default_state
from processor.import_processor.nodes.node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.node_entry import NodeEntry
from processor.import_processor.nodes.node_import_milvus import NodeImportMilvus
from processor.import_processor.nodes.node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.node_md_img import NodeMDImg
from processor.import_processor.nodes.node_pdf_to_md import NodePDFToMD


class RAGImportWorkFlow:
    """
    知识库导入工作流
    """

    def __init__(self, config=None):
        """
        初始化工作流
        """
        self.__compiled_graph = None

    @property
    def graph(self):
        """
        懒加载
        """
        if self.__compiled_graph is None:
            self.__compiled_graph = self.build_graph()

        return self.__compiled_graph

    @staticmethod
    def route_after_entry(state: ImportGraphState):
        """
        入口节点后的条件路由函数
        :param state: 当前状态
        :return: 下一个节点名称
        """
        if state.get("is_pdf_read_enabled", False):
            return "node_pdf_to_md"
        elif state.get("is_md_read_enabled", False):
            return "node_md_img"
        else:
            return END

    def build_graph(self):
        """
        创建图结构
        :return: 编译后的图
        """
        # 初始化LangGraph状态图
        graph = StateGraph(ImportGraphState)

        # 注册节点到工作流
        graph.add_node("node_entry", NodeEntry())
        graph.add_node("node_pdf_to_md", NodePDFToMD())
        graph.add_node("node_md_img", NodeMDImg())
        graph.add_node("node_document_split", NodeDocumentSplit())
        graph.add_node("node_item_name_recognition", NodeItemNameRecognition())
        graph.add_node("node_bge_embedding", NodeBGEEmbedding())
        graph.add_node("node_import_milvus", NodeImportMilvus())

        # 设置入口节点
        graph.set_entry_point("node_entry")

        # 注册条件边
        graph.add_conditional_edges(
            "node_entry",
            self.route_after_entry,
            {
                "node_md_img": "node_md_img",
                "node_pdf_to_md": "node_pdf_to_md",
                END: END
            }
        )

        # 注册普通边
        graph.add_edge("node_pdf_to_md", "node_md_img")
        graph.add_edge("node_md_img", "node_document_split")
        graph.add_edge("node_document_split", "node_item_name_recognition")
        graph.add_edge("node_item_name_recognition", "node_bge_embedding")
        graph.add_edge("node_bge_embedding", "node_import_milvus")
        graph.add_edge("node_import_milvus", END)

        # 编译工作流
        return graph.compile()

    def run(self, state: ImportGraphState, stream: bool = False):
        """
        统一执行入口
        :param state: 初始状态
        :param stream: 是否流式输出
        :return: 执行结果
        """
        if stream:
            return self.graph.stream(state, stream_mode="values")
        else:
            return self.graph.invoke(state)


if __name__ == "__main__":
    # 启用日志
    setup_logging()

    import_file_path_list = [
        r"D:\project_dir\ai-rag-builer\doc\华为擎云 W515y 用户指南-(PGUY,KOS&UOS_01,zh-cn).pdf",
        r"D:\project_dir\ai-rag-builer\doc\华为擎云 W585y 用户指南-(PGUY,KOS&UOS_01,zh-cn).pdf",
        r"D:\project_dir\ai-rag-builer\doc\华为擎云W515X 用户指南-(PGUX,KOS&UOS_02,zh-cn).pdf",
        r"D:\project_dir\ai-rag-builer\doc\华为显示器 B3-243H 用户指南-(SSNB-24BZ,01,zh-cn).pdf",
        r"D:\project_dir\ai-rag-builer\doc\万用表RS-12的使用.pdf",
    ]

    for import_file_path in import_file_path_list:
        init_state = create_default_state(
            is_pdf_read_enabled=True,
            import_file_path=import_file_path,   # 直接传路径字符串
        )

        workflow = RAGImportWorkFlow()
        final_state = workflow.run(init_state, stream=False)

    # 打印编译后的图结构
    # workflow.graph.get_graph().print_ascii()

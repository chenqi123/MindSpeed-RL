from typing import List, Dict
import threading

from .code_interpreter import CodeInterpreter
from .py_interpreter import PyInterpreter

from tree_sitter_language_pack import get_parser


# Copied from codehub: Code_Syntax_Check_and_Execution
class SyntaxCheck:
    _lock = threading.Lock()

    @classmethod
    def instance(cls, *args, **kwargs):
        if not hasattr(SyntaxCheck, "_instance"):
            with SyntaxCheck._lock:
                if not hasattr(SyntaxCheck, "_instance"):
                    SyntaxCheck._instance = SyntaxCheck(*args)
        return SyntaxCheck._instance

    def __init__(self):
        self.supported_lang = ["c", "cpp", "csharp", "go", "html", "java", "javascript", "python", "ruby", "rust",
                               "verilog", "bash"]
        self.lang_to_parser = {}
        for lang in self.supported_lang:
            self.lang_to_parser[lang] = get_parser(lang)

    def check(self, lang, code):
        if lang not in self.supported_lang:
            return False, "Unsupported language"
        parser = self.lang_to_parser[lang]
        try:
            tree = parser.parse(bytes(code, 'utf-8'))
        except Exception as e:
            return False, f"Paser code exception: {e}"

        try:
            traverse_nodes = []
            # 对解析后的语法树进行各种操作，比如遍历节点等
            SyntaxCheck.traverse_tree(tree.root_node, traverse_nodes)
        except Exception as e:
            return False, f"Traverse tree exception: {e}"

        for tup in traverse_nodes:
            node_type = tup[0]
            node_start_point = tup[1]
            node_end_point = tup[2]
            node_text = tup[3]
            if 'ERROR' == node_type:
                bug_str = node_text
                return False, str({
                    'start_point': node_start_point, 'end_point': node_end_point, 'index_to_code': bug_str})
        return True, "success"

    @staticmethod
    def traverse_tree(node, traverse_nodes):
        traverse_nodes.append((node.type, node.start_point, node.end_point, node.text.decode('utf-8')))
        for child in node.children:
            SyntaxCheck.traverse_tree(child, traverse_nodes)


class InterpreterFactory:
    lang_to_interpreter = {
        "python": PyInterpreter,
    }

    @classmethod
    def create(cls, lang: str, code: str, code_type: str, test_cases: List[Dict], timeout_ms: int = 15000,
               data_struct: str = "", complete: str = None):
        default_interpreter = CodeInterpreter(lang, code, test_cases, code_type, timeout_ms, data_struct, complete)
        # 做静态代码编译
        check_result, _ = SyntaxCheck.instance().check(lang, code)

        # 编译失败（可能是不支持的语言，也可能是语法问题）
        if not check_result:
            default_interpreter.result["compile"] = "fail"
            return default_interpreter

        # 如果没有测试用例，就直接返回
        if len(test_cases) == 0:
            return default_interpreter

        if lang not in cls.lang_to_interpreter:
            default_interpreter.result["compile"] = "fail"
            return default_interpreter

        assert code_type.lower() == 'acm'

        return cls.lang_to_interpreter[lang](code, test_cases, code_type, timeout_ms, data_struct, complete)

import pytest

from rag_agentic.models.rerank_passage import clean_passage


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("这是一段普通的文本内容", "这是一段普通的文本内容"),
        (
            "前文 ![图片说明](https://example.com/img.png) 后文",
            "前文  后文",
        ),
        (
            "请参考 [官方文档](https://docs.example.com) 了解详情",
            "请参考 官方文档 了解详情",
        ),
        ("访问 https://example.com/path?q=1&b=2 获取更多信息", "访问  获取更多信息"),
        (
            "示例代码：\n```python\nprint('hello')\n```\n以上是示例",
            "示例代码：\nprint('hello')\n以上是示例",
        ),
        ("公式如下 $$E=mc^2$$ 其中E是能量", "公式如下 E=mc^2 其中E是能量"),
        (
            "| 名称 | 值 |\n| --- | --- |\n| A | 1 |",
            "名称, 值\n\nA, 1",
        ),
        ("## 第二章 概述\n### 2.1 背景", "第二章 概述\n2.1 背景"),
        ("> 这是一段引用\n> 第二行引用", "这是一段引用\n第二行引用"),
        (
            "这是 **加粗** 和 *斜体* 以及 ***粗斜体*** 文本",
            "这是 加粗 和 斜体 以及 粗斜体 文本",
        ),
        (
            "- 项目一\n- 项目二\n1. 有序一\n2. 有序二",
            "项目一\n项目二\n有序一\n有序二",
        ),
        (
            '文本<br>换行<div class="test">内容</div>结尾',
            "文本换行内容结尾",
        ),
        ("段落一\n\n\n\n\n段落二", "段落一\n\n段落二"),
        (
            "## 产品介绍\n\n这是一个 **重要的** 产品。详见 "
            "[产品页面](https://example.com/product)。\n\n"
            "![产品截图](images/product.png)\n\n"
            "> 用户评价：非常好用\n\n- 功能一\n- 功能二\n\n"
            '```json\n{"key": "value"}\n```',
            "产品介绍\n\n这是一个 重要的 产品。详见 产品页面。\n\n"
            "用户评价：非常好用\n\n功能一\n功能二\n\n"
            '{"key": "value"}',
        ),
        ("| col1 | col2 | col3 |", "col1, col2, col3"),
        (
            "| Header1 | Header2 |\n| --- | --- |\n| data1 | data2 |\n| data3 | data4 |",
            "Header1, Header2\n\ndata1, data2\ndata3, data4",
        ),
        ("| --- | --- |", ""),
        ("   \n\n   ", ""),
    ],
)
def test_clean_passage_removes_prose_markup_but_preserves_meaning(text, expected):
    assert clean_passage(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "```xml\n<refund-policy days=\"7\"/>\n```",
            "<refund-policy days=\"7\"/>",
        ),
        (
            '```python\nurl = "https://api.example.com/v1"\n'
            "value = 2 ** 3 ** 2\n```",
            'url = "https://api.example.com/v1"\nvalue = 2 ** 3 ** 2',
        ),
        (
            "```markdown\n# Heading\n- item\n| A | B |\n| --- | --- |\n"
            "![alt](image.png)\n[label](https://example.com)\n```",
            "# Heading\n- item\n| A | B |\n| --- | --- |\n"
            "![alt](image.png)\n[label](https://example.com)",
        ),
        ("```text\nbefore\n\n\n\nafter $$price$$\n```", "before\n\n\n\nafter $$price$$"),
        (
            "````markdown\n```xml\n<policy/>\n```\n````",
            "```xml\n<policy/>\n```",
        ),
        ("~~~xml\n<policy/>\n~~~", "<policy/>"),
        ("```text\n~~~\n<policy/>\n```", "~~~\n<policy/>"),
        (
            "```text\n```not-a-close\n<policy/>\n```",
            "```not-a-close\n<policy/>",
        ),
        ("```xml\n<policy/>\n`````", "<policy/>"),
        (
            "```xml\n<policy/>\nhttps://api.example.com",
            "<policy/>\nhttps://api.example.com",
        ),
        (
            "```xml\r\n<one/>\r\n<two/>\r\n```\r\n",
            "<one/>\r\n<two/>",
        ),
        ("   ~~~xml\r\n<policy/>\r\n   ~~~ \t\r\n", "<policy/>"),
        (
            "## Example\n```xml\n<one/>\n```\n**Explanation** "
            "[docs](https://example.com)\n~~~shell\ncurl https://api.example.com\n~~~\n> End",
            "Example\n<one/>\nExplanation docs\ncurl https://api.example.com\nEnd",
        ),
        ("Text ```not a block\n**bold**", "Text ```not a block\nbold"),
        ("    ```xml\n<policy/>\n    ```", "```xml\n\n    ```"),
        ("```bad`info\n**bold**", "```bad`info\nbold"),
    ],
)
def test_clean_passage_preserves_fenced_code(text, expected):
    assert clean_passage(text) == expected

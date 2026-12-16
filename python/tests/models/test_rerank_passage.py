import pytest

from rag_agentic.models.rerank_passage import (
    PassageSource,
    clean_passage,
    enriched_passage,
    model_passage,
)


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
        (
            "a URL https://example.com/path\u00a0following-text",
            "a URL",
        ),
        ("##\u00a0Title\n-\u00a0item", "##\u00a0Title\n-\u00a0item"),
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


def test_enriched_passage_combines_distinct_image_text_and_generated_questions():
    source = PassageSource(
        content="A policy covers refunds.",
        image_info_json=(
            '[{"caption":"Refund policy chart","ocr_text":"Within 7 days"}]'
        ),
        chunk_metadata_json=(
            '{"generated_questions":[{"id":"q1",'
            '"question":"When can I request a refund?"}]}'
        ),
    )

    assert enriched_passage(source) == (
        "A policy covers refunds.\n\n"
        "Refund policy chart\nWithin 7 days\n"
        "When can I request a refund?"
    )


def test_enriched_passage_does_not_duplicate_image_body():
    source = PassageSource(
        content="OCR text",
        image_info_json='[{"caption":"OCR text","ocr_text":"OCR text"}]',
    )

    assert enriched_passage(source) == "OCR text"


def test_enriched_passage_tolerates_null_struct_entries_like_go_json_decode():
    source = PassageSource(
        content="body",
        image_info_json='[null,{"caption":"visual detail"}]',
        chunk_metadata_json=(
            '{"generated_questions":[null,{"question":"related question"}]}'
        ),
    )

    assert enriched_passage(source) == "body\n\nvisual detail\n; related question"


def test_enriched_passage_omits_generated_questions_when_disabled():
    source = PassageSource(
        content="chunk body",
        chunk_metadata_json=(
            '{"generated_questions":[{"id":"q1",'
            '"question":"stale question"}]}'
        ),
        skip_generated_questions=True,
    )

    assert enriched_passage(source) == "chunk body"


def test_enriched_passage_keeps_questions_generated_for_earlier_revision():
    source = PassageSource(
        content="edited chunk body",
        chunk_metadata_json=(
            '{"generated_questions_revision":1,"generated_questions":['
            '{"id":"old","question":"question from before the edit"}]}'
        ),
    )

    assert "question from before the edit" in enriched_passage(source)


@pytest.mark.parametrize(
    "source",
    [
        PassageSource(content="```go\nfunc answer() int { return 42 }\n```"),
        PassageSource(content="$$\nE = mc^2\n$$"),
    ],
)
def test_enriched_passage_keeps_code_and_math_candidates(source):
    assert clean_passage(enriched_passage(source))


def test_model_passage_adds_title_then_heading_breadcrumb():
    source = PassageSource(
        content="7 天内可申请",
        knowledge_title="售后手册",
        context_header="退款政策 > 申请条件",
    )

    assert model_passage(source) == "售后手册\n\n退款政策 > 申请条件\n\n7 天内可申请"


def test_model_passage_keeps_faq_question_without_document_title():
    source = PassageSource(
        content="How do I reset my password?",
        knowledge_title="Account help",
        context_header="Credentials",
        chunk_type="faq",
    )

    assert model_passage(source) == "How do I reset my password?"


def test_model_passage_does_not_return_title_without_evidence():
    source = PassageSource(content=" \n", knowledge_title="A useful looking title")

    assert model_passage(source) == ""


def test_enriched_passage_ignores_invalid_optional_metadata(caplog):
    source = PassageSource(
        content="body",
        image_info_json="not-json",
        chunk_metadata_json='{"generated_questions":"wrong-shape"}',
    )

    assert enriched_passage(source) == "body"
    assert "Failed to parse image info" in caplog.text
    assert "Failed to parse chunk metadata" in caplog.text


def test_enriched_passage_rejects_metadata_integer_overflow_like_go(caplog):
    source = PassageSource(
        content="body",
        image_info_json='[{"start_pos":9223372036854775808}]',
        chunk_metadata_json=(
            '{"generated_questions":[{"content_revision":9223372036854775808}]}'
        ),
    )

    assert enriched_passage(source) == "body"
    assert "Failed to parse image info" in caplog.text
    assert "Failed to parse chunk metadata" in caplog.text

from __future__ import annotations

import base64
from io import BytesIO
from types import SimpleNamespace

from PIL import Image
import pytest

from rag_agentic.application import knowledge_image_resolver as resolver


def _png(width=200, height=140):
    output = BytesIO()
    Image.new("RGB", (width, height), "blue").save(output, format="PNG")
    return output.getvalue()


def _data_uri(data=None, mime="image/png"):
    encoded = base64.b64encode(data or _png()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class FileService:
    def __init__(self, fail_at=None, *, delete_error=None):
        self.fail_at = fail_at
        self.delete_error = delete_error
        self.saved = []
        self.deleted = []

    def save_bytes(self, data, tenant_id, file_name, temp=False):
        if len(self.saved) + 1 == self.fail_at:
            raise OSError("storage unavailable")
        ref = f"local://{tenant_id}/{file_name}"
        self.saved.append((data, tenant_id, file_name, temp, ref))
        return ref

    def delete_file(self, storage_ref, *, timeout):
        self.deleted.append((storage_ref, timeout))
        if self.delete_error:
            raise self.delete_error


class RemoteResponse:
    def __init__(self, data, content_type="image/png"):
        self.data = data
        self.offset = 0
        self.headers = {"Content-Type": content_type}
        self.closed = False

    def read(self, size=-1):
        if size < 0:
            size = len(self.data) - self.offset
        chunk = self.data[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk

    def close(self):
        self.closed = True


class RemoteClient:
    def __init__(self, data=None, content_type="image/png", error=None):
        self.data = data if data is not None else _png()
        self.content_type = content_type
        self.error = error
        self.urls = []
        self.responses = []

    def request(self, method, url, **kwargs):
        self.urls.append((method, url, kwargs))
        if self.error:
            raise self.error
        response = RemoteResponse(self.data, self.content_type)
        self.responses.append(response)
        return response


def test_parse_data_uri_and_flexible_base64_variants():
    mime, encoded = resolver.parse_image_data_uri("DATA:IMAGE/PNG;BASE64,QUJD")
    assert mime == "image/png"
    assert resolver.decode_base64_flexible(encoded) == b"ABC"
    assert resolver.decode_base64_flexible("-__v") == base64.urlsafe_b64decode("-__v")
    assert resolver.clean_base64_payload("Q U\nJ\tD\r") == "QUJD"


def test_unresolved_inline_payload_guard_ignores_prose_and_code():
    encoded = base64.b64encode(_png()).decode("ascii")
    assert resolver.has_unresolved_inline_image_payload(
        f"data:image/png;base64,{encoded}"
    )
    assert not resolver.has_unresolved_inline_image_payload(
        f"Tutorial: base64,{encoded[:32]}\n\n`data:image/png;base64,{encoded}`"
    )


def test_scanner_handles_titles_nested_parentheses_and_escaped_markers():
    markdown = r"escaped \![](data:image/png;base64,AAA) ![x](path_(1).png \"caption\")"
    matches = resolver.scan_markdown_image_targets(markdown)
    assert len(matches) == 1
    match = matches[0]
    assert markdown[match.image_start : match.target_start] == "![x]("
    assert markdown[match.target_start : match.target_end] == 'path_(1).png \\"caption\\"'


def test_resolves_data_uri_and_preserves_alt_text_title_and_surrounding_text():
    uri = _data_uri()
    markdown = f'Before ![diagram](<{uri}> "caption") after'
    files = FileService()

    updated, images = resolver.resolve_markdown_data_uri_images(markdown, files, 12)

    assert len(images) == 1
    assert images[0].original_ref == uri
    assert images[0].mime_type == "image/png"
    assert images[0].inline and images[0].newly_stored
    assert updated == f'Before ![diagram](<local://12/{files.saved[0][2]}> "caption") after'
    assert files.saved[0][0] == _png()
    assert files.saved[0][1:4] == (12, files.saved[0][2], False)


def test_resolves_linked_image_and_leaves_code_examples_untouched():
    uri = _data_uri()
    markdown = (
        f"[![linked]({uri})](https://example.test)\n\n"
        f"`![](data:image/png;base64,{base64.b64encode(_png()).decode()})`\n\n"
        f"```md\n![](data:image/png;base64,{base64.b64encode(_png()).decode()})\n```"
    )
    files = FileService()

    updated, images = resolver.resolve_markdown_data_uri_images(markdown, files, 1)

    assert len(images) == 1
    assert len(files.saved) == 1
    assert updated.startswith(f"![linked](local://1/{files.saved[0][2]})")
    assert updated.count("data:image/png;base64,") == 2


def test_resolves_html_data_uri_and_replaces_entire_img_tag():
    uri = _data_uri()
    markdown = f'Before <img class="chart" src="{uri}" alt="plot"> after'
    files = FileService()

    updated, images = resolver.resolve_html_data_uri_images(
        markdown, files, 14, id_factory=lambda: "html-image"
    )

    assert updated == "Before ![image](local://14/html-image.png) after"
    assert len(images) == 1
    assert images[0].original_ref == "html-img-data-uri"
    assert images[0].mime_type == "image/png"
    assert images[0].inline and images[0].newly_stored
    assert files.saved == [(_png(), 14, "html-image.png", False, "local://14/html-image.png")]


def test_html_data_uri_skips_code_literals_and_removes_icons():
    uri = _data_uri()
    icon = _data_uri(_png(16, 16))
    markdown = (
        f'`<img src="{uri}">`\n'
        f'```html\n<img src="{uri}">\n```\n'
        f'<pre><img src="{uri}"></pre>\n'
        f'<img src="{icon}">\n'
        f'<img src="{uri}">'
    )
    files = FileService()

    updated, images = resolver.resolve_html_data_uri_images(markdown, files, 2)

    assert len(images) == 1
    assert len(files.saved) == 1
    assert updated.count(f'<img src="{uri}">') == 3
    assert updated.count("![image](local://2/") == 1
    assert f'<img src="{icon}">' not in updated


def test_html_data_uri_malformed_and_quota_excess_are_omitted():
    uri = _data_uri()
    markdown = (
        '<img src="data:image/png;base64,not-valid"> '
        f'<img src="{uri}"> '
        f'<img src="{uri}">'
    )
    files = FileService()

    updated, images = resolver.resolve_html_data_uri_images(
        markdown, files, 3, quota=resolver.InlineImageQuota(count=999)
    )

    assert len(images) == len(files.saved) == 1
    assert updated.count(resolver._IMAGE_OMITTED) == 2
    assert updated.count("local://3/") == 1
    assert "base64," not in updated


def test_html_multimodal_budget_is_independent_and_keeps_document_order():
    uri = _data_uri()
    markdown = "\n".join(f'<img src="{uri}">' for _ in range(32))
    files = FileService()

    updated, images = resolver.resolve_html_data_uri_images(markdown, files, 9)

    assert len(images) == len(files.saved) == 32
    assert [image.skip_multimodal for image in images] == [False] * 30 + [True, True]
    positions = [updated.index(image.serving_url) for image in images]
    assert positions == sorted(positions)
    assert len(set(image.serving_url for image in images)) == 32
    assert all(image.original_ref == "html-img-data-uri" for image in images)


def test_html_storage_failure_rolls_back_partial_writes_and_preserves_source():
    uri = _data_uri()
    markdown = f'<img src="{uri}">\n<img src="{uri}">'
    files = FileService(fail_at=2)

    with pytest.raises(
        resolver.ImageStorageError,
        match="save HTML data URI image: storage unavailable",
    ):
        resolver.resolve_html_data_uri_images(markdown, files, 5)

    assert len(files.saved) == 1
    assert files.deleted == [(files.saved[0][4], 5.0)]


def test_resolves_bare_data_uri_and_keeps_surrounding_prose():
    encoded = base64.b64encode(_png()).decode("ascii")
    wrapped = "\n".join(encoded[index : index + 76] for index in range(0, len(encoded), 76))
    markdown = f"Before\ndata:image/png;base64,{wrapped}\nAfter"
    files = FileService()

    updated, images = resolver.resolve_bare_base64_content(
        markdown, files, 8, id_factory=lambda: "bare-data"
    )

    assert updated == "Before\n![image](local://8/bare-data.png)\nAfter"
    assert len(images) == 1
    assert images[0].original_ref == "bare-data-uri"
    assert images[0].mime_type == "image/png"


def test_resolves_bare_base64_prefix_and_preserves_non_image_examples():
    encoded = base64.b64encode(_png()).decode("ascii")
    image = f"base64,{encoded}"
    xml = base64.b64encode(("<?xml version='1.0'?><document><!--" + "notes " * 40 + "--></document>").encode()).decode()
    markdown = f"{image}\n\n{image}\n\nbase64,{xml}"
    files = FileService()

    updated, images = resolver.resolve_bare_base64_content(
        markdown, files, 5, id_factory=lambda: "bare-prefix"
    )

    assert updated.count("![image](local://5/") == 2
    assert updated.endswith("base64," + xml)
    assert len(images) == 2
    assert [image.original_ref for image in images] == ["bare-base64", "bare-base64"]
    assert all(image.skip_multimodal is False for image in images)


def test_bare_data_uri_keeps_wrappers_and_code_examples_untouched():
    uri = _data_uri()
    encoded = base64.b64encode(_png()).decode("ascii")
    markdown = (
        f"Use `{uri}` as an example.\n\n"
        f"```text\n{uri}\n```\n\n"
        f"Use ``base64,{encoded}`` as an example.\n\n"
        f"```text\nbase64,{encoded}\n```\n\n"
        f"text ({uri}) more"
    )
    files = FileService()

    updated, images = resolver.resolve_bare_base64_content(markdown, files, 4)

    assert len(images) == 1
    assert updated.count(uri) == 2
    assert updated.count(f"base64,{encoded}") == 4
    assert "![image]" not in updated
    assert f"text (local://4/{files.saved[0][2]}) more" in updated


def test_bare_invalid_image_is_omitted_but_short_examples_are_preserved():
    invalid = "data:image/png;base64," + "A" * 100 + "!" + "A" * 500
    markdown = f"{invalid}\n\nTutorial: base64,SGVsbG8="

    updated, images = resolver.resolve_bare_base64_content(markdown, FileService(), 1)

    assert images == []
    assert resolver._IMAGE_OMITTED in updated
    assert "base64," not in updated.split("Tutorial:", 1)[0]
    assert "Tutorial: base64,SGVsbG8=" in updated


def test_truncated_wrapped_image_raises_ambiguity_without_storage():
    encoded = base64.b64encode(_png()).decode("ascii")
    markdown = f"data:image/png;base64,{encoded[:76]}\n{encoded[76:152]}\nPayment terms are net 30 days."
    files = FileService()

    with pytest.raises(resolver.AmbiguousInlineImageError, match="cannot determine the end"):
        resolver.resolve_bare_base64_content(markdown, files, 1)

    assert files.saved == []
    assert files.deleted == []


def test_ambiguous_prefix_rolls_back_data_uri_saved_earlier_in_the_pass():
    encoded = base64.b64encode(_png()).decode("ascii")
    markdown = (
        f"data:image/png;base64,{encoded}\n"
        f"base64,{encoded[:76]}\n{encoded[76:152]}\nPayment terms are net 30 days."
    )
    files = FileService()

    with pytest.raises(resolver.AmbiguousInlineImageError):
        resolver.resolve_bare_base64_content(markdown, files, 1)

    assert len(files.saved) == 1
    assert files.deleted == [(files.saved[0][4], 5.0)]


def test_malformed_bare_image_with_punctuation_does_not_consume_prose():
    encoded = base64.b64encode(_png()).decode("ascii")
    damaged = encoded[:128] + "!" + encoded[128:] + "A" * 100
    markdown = f"data:image/png;base64,{damaged}.\nDocumentation\nAnotherParagraph"

    updated, images = resolver.resolve_bare_base64_content(markdown, FileService(), 1)

    assert images == []
    assert updated == f"{resolver._IMAGE_OMITTED}.\nDocumentation\nAnotherParagraph"


def test_bare_image_storage_failure_rolls_back_prior_saves():
    encoded = base64.b64encode(_png()).decode("ascii")
    markdown = f"base64,{encoded}\nbase64,{encoded}"
    files = FileService(fail_at=2)

    with pytest.raises(resolver.ImageStorageError, match="save bare base64 image: storage unavailable"):
        resolver.resolve_bare_base64_content(markdown, files, 7)

    assert len(files.saved) == 1
    assert files.deleted == [(files.saved[0][4], 5.0)]


def test_wrapped_bare_svg_and_crlf_base64_keep_following_prose():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="150">'
        + '<!--' + "diagram " * 100 + '--><rect width="200" height="150"/></svg>'
    ).encode()
    encoded = base64.b64encode(svg).decode("ascii")
    wrapped = "\r\n".join(encoded[index : index + 80] for index in range(0, len(encoded), 80))
    markdown = f"base64,{wrapped}\r\nDocumentation\r\n中文正文"
    files = FileService()

    updated, images = resolver.resolve_bare_base64_content(markdown, files, 6)

    assert len(images) == 1
    assert images[0].mime_type == "image/svg+xml"
    assert files.saved[0][0] == svg
    assert updated == f"![image]({images[0].serving_url})\r\nDocumentation\r\n中文正文"


def test_bare_data_uri_and_base64_prefix_have_separate_ai_budgets():
    encoded = base64.b64encode(_png()).decode("ascii")
    markdown = "\n".join([f"data:image/png;base64,{encoded}"] * 31 + [f"base64,{encoded}"] * 31)
    files = FileService()

    updated, images = resolver.resolve_bare_base64_content(markdown, files, 10)

    data_uri_images = [image for image in images if image.original_ref == "bare-data-uri"]
    prefix_images = [image for image in images if image.original_ref == "bare-base64"]
    assert len(data_uri_images) == len(prefix_images) == 31
    assert [image.skip_multimodal for image in data_uri_images] == [False] * 30 + [True]
    assert [image.skip_multimodal for image in prefix_images] == [False] * 30 + [True]
    assert updated.count("![image](local://10/") == 62


def test_shared_inline_storage_quota_applies_across_resolver_passes():
    uri = _data_uri()
    encoded = base64.b64encode(_png()).decode("ascii")
    files = FileService()
    quota = resolver.InlineImageQuota(count=999)

    html_result, html_images = resolver.resolve_html_data_uri_images(
        f'<img src="{uri}">', files, 11, quota=quota
    )
    bare_result, bare_images = resolver.resolve_bare_base64_content(
        f"base64,{encoded}", files, 11, quota=quota
    )

    assert len(html_images) == 1
    assert bare_images == []
    assert resolver._IMAGE_OMITTED == bare_result
    assert html_images[0].serving_url in html_result
    assert len(files.saved) == 1


def test_resolve_and_store_replaces_parser_refs_and_preserves_markdown_titles():
    data = _png()
    refs = [
        SimpleNamespace(
            filename="test.png",
            original_ref="images/test.png",
            mime_type="image/png",
            image_data=data,
            source_locators=({"type": "pdf", "page": 3},),
            is_original=False,
        )
    ]
    markdown = (
        '![first](images/test.png "caption")\n'
        "![angle](<images/test.png> 'other')"
    )

    updated, images = resolver.KnowledgeImageResolver(
        id_factory=lambda: "parser-image"
    ).resolve_and_store(
        SimpleNamespace(markdown_content=markdown, image_refs=refs),
        FileService(),
        13,
    )

    assert updated == (
        '![first](local://13/parser-image.png "caption")\n'
        "![angle](<local://13/parser-image.png> 'other')"
    )
    assert len(images) == 1
    assert images[0].original_ref == "images/test.png"
    assert images[0].source_locators == ({"type": "pdf", "page": 3},)
    assert images[0].newly_stored and not images[0].inline


def test_resolve_and_store_deduplicates_parser_files_and_keeps_source_locators():
    data = _png()
    refs = [
        SimpleNamespace(
            filename="shared.png",
            original_ref="images/shared.png",
            mime_type="image/png",
            image_data=data,
            source_locators=({"type": "slide", "slide": 1},),
            is_original=False,
        ),
        SimpleNamespace(
            filename="shared.png",
            original_ref="./images/shared.png",
            mime_type="image/png",
            image_data=data,
            source_locators=({"type": "slide", "slide": 2},),
            is_original=False,
        ),
    ]
    markdown = "![](images/shared.png)\n![](./images/shared.png)"
    files = FileService()

    updated, images = resolver.resolve_and_store(
        SimpleNamespace(markdown_content=markdown, image_refs=refs),
        files,
        15,
        id_factory=lambda: "shared-image",
    )

    assert len(files.saved) == 1
    assert updated.count("local://15/shared-image.png") == 2
    assert len(images) == 2
    by_ref = {image.original_ref: image for image in images}
    assert by_ref["images/shared.png"].source_locators == (
        {"type": "slide", "slide": 1},
    )
    assert by_ref["./images/shared.png"].source_locators == (
        {"type": "slide", "slide": 2},
    )
    assert {image.newly_stored for image in images} == {False, True}


def test_resolve_and_store_handles_relative_html_and_leaves_remote_refs_alone():
    data = _png()
    reference = SimpleNamespace(
        filename="chart.png",
        original_ref="assets/chart.png",
        mime_type="image/png",
        image_data=data,
        source_locators=(),
        is_original=False,
    )
    markdown = (
        '<img class="chart" src="assets/chart.png" alt="saved">\n'
        '<img src="https://example.test/chart.png">\n'
        '<img src="local://tenant/already.png">'
    )
    files = FileService()

    updated, images = resolver.resolve_and_store(
        SimpleNamespace(markdown_content=markdown, image_refs=[reference]),
        files,
        16,
        id_factory=lambda: "html-ref",
    )

    assert 'src="local://16/html-ref.png"' in updated
    assert 'src="https://example.test/chart.png"' in updated
    assert 'src="local://tenant/already.png"' in updated
    assert len(images) == len(files.saved) == 1


def test_resolve_and_store_sorts_inline_and_parser_images_by_final_position():
    encoded = base64.b64encode(_png()).decode("ascii")
    ref = SimpleNamespace(
        filename="parser.png",
        original_ref="images/parser.png",
        mime_type="image/png",
        image_data=_png(),
        source_locators=(),
        is_original=False,
    )
    markdown = (
        f"![](data:image/png;base64,{encoded})\n"
        "![](images/parser.png)\n"
        f'<img src="data:image/png;base64,{encoded}">'
    )

    updated, images = resolver.resolve_and_store(
        SimpleNamespace(markdown_content=markdown, image_refs=[ref]),
        FileService(),
        17,
        id_factory=lambda: "ordered",
    )

    positions = [updated.index(image.serving_url) for image in images]
    assert positions == sorted(positions)
    assert len(images) == 3


def test_resolve_and_store_preserves_original_small_image_and_skips_unknown_refs():
    icon = _png(16, 16)
    refs = [
        SimpleNamespace(
            filename="icon.png",
            original_ref="uploads/icon.png",
            mime_type="image/png",
            image_data=icon,
            source_locators=(),
            is_original=True,
        ),
        SimpleNamespace(
            filename="missing.png",
            original_ref="missing.png",
            mime_type="image/png",
            image_data=_png(),
            source_locators=(),
            is_original=False,
        ),
    ]
    markdown = "![](uploads/icon.png)\n![](not-exported.png)"
    files = FileService()

    updated, images = resolver.resolve_and_store(
        SimpleNamespace(markdown_content=markdown, image_refs=refs), files, 18
    )

    assert updated.startswith("![](local://18/")
    assert updated.endswith("![](not-exported.png)")
    assert len(images) == len(files.saved) == 1


def test_resolve_and_store_keeps_parser_images_beyond_inline_ai_budget():
    data = _png()
    references = [
        SimpleNamespace(
            filename=f"image-{index}.png",
            original_ref=f"image-{index}.png",
            mime_type="image/png",
            image_data=data,
            source_locators=(),
            is_original=False,
        )
        for index in range(61)
    ]
    markdown = "".join(f"![]({reference.original_ref})\n" for reference in references)

    updated, images = resolver.resolve_and_store(
        SimpleNamespace(markdown_content=markdown, image_refs=references),
        FileService(),
        20,
        id_factory=lambda: "parser",
    )

    assert len(images) == 61
    assert all(not image.skip_multimodal for image in images)
    assert "data:image/" not in updated
    assert "](image-60.png)" not in updated


def test_resolve_and_store_treats_parser_storage_errors_as_best_effort():
    reference = SimpleNamespace(
        filename="chart.png",
        original_ref="chart.png",
        mime_type="image/png",
        image_data=_png(),
        source_locators=(),
        is_original=False,
    )
    markdown = "![](chart.png)"

    updated, images = resolver.resolve_and_store(
        SimpleNamespace(markdown_content=markdown, image_refs=[reference]),
        FileService(fail_at=1),
        21,
    )

    assert updated == markdown
    assert images == []


def test_resolve_and_store_rolls_back_inline_images_on_ambiguous_bare_payload():
    encoded = base64.b64encode(_png()).decode("ascii")
    markdown = (
        f"![](data:image/png;base64,{encoded})\n"
        f"base64,{encoded[:76]}\n{encoded[76:152]}\nPayment terms are net 30 days."
    )
    files = FileService()

    with pytest.raises(resolver.AmbiguousInlineImageError):
        resolver.resolve_and_store(
            SimpleNamespace(markdown_content=markdown, image_refs=[]), files, 19
        )

    assert len(files.saved) == 1
    assert files.deleted == [(files.saved[0][4], 5.0)]


def test_indented_code_examples_are_preserved_but_list_images_are_resolved():
    uri = _data_uri()
    markdown = (
        f"    {uri}\n"
        f"<pre><code>{uri}</code></pre>\n"
        f"- list item\n    ![]( {uri} )\n"
        f"\n- code example\n\n      ![]({uri})\n"
        f"\t{uri}\n"
        f"![]({uri})"
    )
    files = FileService()

    updated, images = resolver.resolve_markdown_data_uri_images(markdown, files, 4)

    assert len(images) == 2
    assert len(files.saved) == 2
    assert updated.count("data:image/png;base64,") == 4
    assert "local://4/" in updated


def test_blockquoted_fences_and_multiline_inline_code_are_protected():
    uri = _data_uri()
    markdown = (
        f"> ```markdown\n> ![]({uri})\n> ```\n"
        f"Text ``example\n![]({uri})`` remains literal.\n"
        f"![]({uri})"
    )
    files = FileService()

    updated, images = resolver.resolve_markdown_data_uri_images(markdown, files, 6)

    assert len(images) == 1
    assert len(files.saved) == 1
    assert updated.count("data:image/png;base64,") == 2


def test_malformed_icon_and_oversized_images_are_omitted_or_removed(monkeypatch):
    icon = _data_uri(_png(16, 16))
    malformed = "data:image/png;base64,not-valid"
    updated, images = resolver.resolve_markdown_data_uri_images(
        f"![]({icon}) ![]({malformed})", FileService(), 1
    )
    assert images == []
    assert updated == f" {resolver._IMAGE_OMITTED}"
    assert updated.count(resolver._IMAGE_OMITTED) == 1
    assert "data:image" not in updated

    too_large = _data_uri(_png())
    monkeypatch.setattr(resolver, "_MAX_IMAGE_BYTES", 4)
    updated, images = resolver.resolve_markdown_data_uri_images(
        f"![]({too_large})", FileService(), 1
    )

    assert images == []
    assert updated == resolver._IMAGE_OMITTED
    assert "not-valid" not in updated and "base64," not in updated


def test_quota_and_invalid_payload_do_not_write_storage():
    files = FileService()
    quota = resolver.InlineImageQuota(count=1000)
    markdown = f"![]({_data_uri()}) ![](data:image/png;base64,AA==)"

    updated, images = resolver.resolve_markdown_data_uri_images(
        markdown, files, 3, quota=quota
    )

    assert images == []
    assert files.saved == []
    assert updated.count(resolver._IMAGE_OMITTED) == 2


def test_storage_failure_rolls_back_partial_writes_and_keeps_source(monkeypatch):
    uri = _data_uri()
    markdown = f"![]({uri})\n![]({uri})"
    files = FileService(fail_at=2, delete_error=OSError("delete failed"))
    timeouts = []
    original_delete = files.delete_file

    def delete(storage_ref, *, timeout):
        timeouts.append(timeout)
        original_delete(storage_ref, timeout=timeout)

    files.delete_file = delete
    with pytest.raises(resolver.ImageStorageError, match="save data URI image: storage unavailable"):
        resolver.resolve_markdown_data_uri_images(markdown, files, 5)

    assert len(files.saved) == 1
    assert files.deleted == [(files.saved[0][4], 5.0)]
    assert timeouts == [5.0]


def test_multimodal_budget_keeps_stored_images_but_skips_after_thirty():
    uri = _data_uri()
    markdown = "\n".join(f"![]({uri})" for _ in range(32))
    files = FileService()

    updated, images = resolver.resolve_markdown_data_uri_images(markdown, files, 9)

    assert len(images) == 32
    assert len(files.saved) == 32
    assert [image.skip_multimodal for image in images] == [False] * 30 + [True, True]
    assert updated.count("local://9/") == 32


def test_resolve_remote_images_rewrites_markdown_and_html_with_separate_budgets():
    client = RemoteClient()
    files = FileService()
    markdown = (
        "![a](https://images.example/a.png)\n"
        '<img class="chart" src="https://images.example/b.png" alt="chart">'
    )

    updated, images = resolver.resolve_remote_images(
        markdown, files, 16, http_client=client, id_factory=lambda: "remote"
    )

    assert len(images) == 2
    assert len(files.saved) == 2
    assert "https://images.example" not in updated
    assert '<img class="chart"' in updated and 'alt="chart">' in updated
    assert [image.inline for image in images] == [False, False]
    assert [image.newly_stored for image in images] == [False, False]
    assert [entry[2] for entry in files.saved] == ["remote.png", "remote.png"]
    assert all(response.closed for response in client.responses)
    assert [call[1] for call in client.urls] == [
        "https://images.example/a.png",
        "https://images.example/b.png",
    ]


def test_resolve_remote_images_normalizes_html_source_but_not_markdown(monkeypatch):
    client = RemoteClient()
    files = FileService()
    monkeypatch.setenv("SSRF_WHITELIST", "127.0.0.1,localhost")
    monkeypatch.setenv("IMAGE_HOST_KEEP_URL", "localhost")
    markdown = (
        "![x](HTTP://localhost/md.png) "
        '<img src="  HTTP://localhost/html.png?a=1&amp;b=2  ">'
    )

    updated, images = resolver.resolve_remote_images(
        markdown, files, 2, http_client=client
    )

    assert images[0].original_ref == "http://localhost/html.png?a=1&b=2"
    assert images[0].serving_url == images[0].original_ref
    assert images[0].newly_stored is False
    assert len(images) == 1
    assert len(client.urls) == 1
    assert client.urls[0][1] == "http://localhost/html.png?a=1&b=2"
    assert "HTTP://localhost/md.png" in updated
    assert files.saved == []


def test_resolve_remote_images_best_effort_on_policy_and_content_errors():
    markdown = "![blocked](http://127.0.0.1/private.png)"

    updated, images = resolver.resolve_remote_images(
        markdown, FileService(), 4
    )

    assert updated == markdown
    assert images == []

    client = RemoteClient(b"<html>not image</html>", "text/html")
    updated, images = resolver.resolve_remote_images(
        markdown, FileService(), 4, http_client=client
    )
    assert updated == markdown
    assert images == []


def test_resolve_remote_images_sniffs_octet_stream_and_rejects_icons_or_oversize():
    client = RemoteClient(_png(), "application/octet-stream")
    files = FileService()
    updated, images = resolver.resolve_remote_images(
        "![image](https://cdn.example/a)", files, 5,
        http_client=client, id_factory=lambda: "sniffed",
    )
    assert len(images) == 1
    assert images[0].mime_type == "image/png"
    assert files.saved[0][2] == "sniffed.png"
    assert "local://5/sniffed.png" in updated

    icon_client = RemoteClient(_png(16, 16))
    icon_markdown = "![icon](https://cdn.example/icon.png)"
    updated, images = resolver.resolve_remote_images(
        icon_markdown, FileService(), 5, http_client=icon_client
    )
    assert updated == icon_markdown
    assert images == []

    oversized = RemoteClient(b"x" * (resolver._MAX_REMOTE_IMAGE_BYTES + 1))
    large_markdown = "![large](https://cdn.example/large.png)"
    updated, images = resolver.resolve_remote_images(
        large_markdown, FileService(), 5, http_client=oversized
    )
    assert updated == large_markdown
    assert images == []


def test_resolve_remote_images_has_independent_thirty_image_budgets():
    client = RemoteClient()
    files = FileService()
    markdown = "\n".join(
        [f"![] (https://cdn.example/md{i}.png)" for i in range(35)]
        + [f'<img src="https://cdn.example/html{i}.png">' for i in range(3)]
    )
    # Use valid Markdown delimiters for the remote scan.
    markdown = markdown.replace("![] (", "![](")

    updated, images = resolver.resolve_remote_images(markdown, files, 7, http_client=client)

    assert len(images) == 33
    assert len(client.urls) == 33
    assert "https://cdn.example/md34.png" not in updated
    assert "https://cdn.example/md0.png" in updated
    assert "https://cdn.example/md5.png" not in updated
    assert "https://cdn.example/html2.png" not in updated

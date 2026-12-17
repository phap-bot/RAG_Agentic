from __future__ import annotations

import base64
from io import BytesIO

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


def test_parse_data_uri_and_flexible_base64_variants():
    mime, encoded = resolver.parse_image_data_uri("DATA:IMAGE/PNG;BASE64,QUJD")
    assert mime == "image/png"
    assert resolver.decode_base64_flexible(encoded) == b"ABC"
    assert resolver.decode_base64_flexible("-__v") == base64.urlsafe_b64decode("-__v")
    assert resolver.clean_base64_payload("Q U\nJ\tD\r") == "QUJD"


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

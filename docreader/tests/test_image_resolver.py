import base64
from io import BytesIO
import os
from unittest import TestCase, mock

from PIL import Image

from docreader.client.domain_reader import ImageRef, ReadResult
from docreader.image_resolver import (
    ImageResolver,
    decode_base64_flexible,
    ext_from_url_path,
    is_icon_image,
    scan_markdown_image_targets,
    strip_markdown_images,
)


def _png(size=(200, 120), color=(20, 120, 220)):
    output = BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    return output.getvalue()


class _Store:
    def __init__(self):
        self.saved = []
        self.deleted = []
        self.delete_timeouts = []

    def save_bytes(self, data, tenant_id, file_name, temp=False):
        self.saved.append((bytes(data), tenant_id, file_name, temp))
        return f"local://images/{file_name}"

    def delete_file(self, storage_ref, *, timeout=None):
        self.deleted.append(storage_ref)
        self.delete_timeouts.append(timeout)


class _Response:
    def __init__(self, data, content_type="image/png", status_code=200):
        self.status_code = status_code
        self.headers = {"Content-Type": content_type}
        self._data = data
        self.closed = False

    def iter_content(self, chunk_size=0):
        del chunk_size
        yield self._data

    def close(self):
        self.closed = True


class _Session:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


class ImageResolverTest(TestCase):
    def test_icon_filter_uses_dimensions_and_invalid_bytes_size_fallback(self):
        self.assertTrue(is_icon_image(_png((32, 32))))
        self.assertFalse(is_icon_image(_png((64, 64))))
        self.assertTrue(is_icon_image(b"tiny"))
        self.assertFalse(is_icon_image(b"x" * 512))

    def test_compact_metafile_bounds_keep_diagrams_and_filter_icons(self):
        samples = (
            (
                "compact-wmf",
                "d7cdc69a0000000000008016e010a00500000000d1540100090000031c000000000007000000"
                "00000400000003010800050000000c02e0108016070000001b04681008167800780003000000"
                "0000",
                False,
            ),
            (
                "compact-emf",
                "010000006c00000000000000000000001f010000d70000000000000000000000b0270000c41d"
                "000020454d4600000100980000000300000001000000000000000000000000000000e0060000"
                "de030000200200002f010000000000000000000000000000004d0800989f04002b0000001800"
                "000000000000000000001f010000d70000000e00000014000000000000001000000014000000",
                False,
            ),
            (
                "icon-wmf",
                "d7cdc69a000000000000e0016801a0050000000039520100090000031c000000000007000000"
                "00000400000003010800050000000c026801e001070000001b045901d1010f000f0003000000"
                "0000",
                True,
            ),
            (
                "icon-emf",
                "010000006c00000000000000000000001f0000001700000000000000000000004f0300007b02"
                "000020454d4600000100980000000300000001000000000000000000000000000000e0060000"
                "de030000200200002f010000000000000000000000000000004d0800989f04002b0000001800"
                "000000000000000000001f000000170000000e00000014000000000000001000000014000000",
                True,
            ),
        )

        for name, encoded, expected_icon in samples:
            with self.subTest(name=name):
                data = bytes.fromhex(encoded)
                self.assertLess(len(data), 512)
                self.assertEqual(expected_icon, is_icon_image(data))
                if not expected_icon:
                    self.assertTrue(is_icon_image(data[:-6]))

    def test_markdown_scanner_and_strip_handle_titles_and_nested_parens(self):
        markdown = 'before ![a](<nested(foo).png> "title") after ![b](two.png)'
        spans = scan_markdown_image_targets(markdown)
        self.assertEqual(2, len(spans))
        self.assertEqual("before  after ", strip_markdown_images(markdown))

    def test_data_uri_is_stored_and_replaced(self):
        data = _png()
        uri = "data:image/png;base64," + base64.b64encode(data).decode()
        store = _Store()
        markdown, images = ImageResolver().resolve_data_uri_images(
            f"![inline]({uri})", store, 7
        )

        self.assertEqual(1, len(images))
        self.assertIn("local://images/", markdown)
        self.assertEqual(data, store.saved[0][0])
        self.assertEqual(7, store.saved[0][1])
        self.assertTrue(store.saved[0][2].endswith(".png"))

    def test_resolve_and_store_rolls_back_inline_images_after_a_later_save_fails(self):
        class FailingStore(_Store):
            def save_bytes(self, data, tenant_id, file_name, temp=False):
                if len(self.saved) == 2:
                    raise OSError("storage unavailable")
                return super().save_bytes(data, tenant_id, file_name, temp)

        data = _png()
        encoded = base64.b64encode(data).decode()
        markdown = (
            f"![markdown](data:image/png;base64,{encoded})\n"
            f'<img src="data:image/png;base64,{encoded}">\n'
            f'<img src="data:image/png;base64,{encoded}">'
        )
        result = ReadResult(markdown_content=markdown)
        store = FailingStore()

        with self.assertRaisesRegex(RuntimeError, "save HTML data URI image: storage unavailable"):
            ImageResolver().resolve_and_store(result, store, 7)

        self.assertEqual(2, len(store.saved))
        self.assertEqual(
            [f"local://images/{saved[2]}" for saved in store.saved], store.deleted
        )
        self.assertEqual([5.0, 5.0], store.delete_timeouts)
        self.assertEqual(markdown, result.markdown_content)

    def test_data_uri_handles_bracketed_alt_and_unknown_image_subtype(self):
        data = _png()
        encoded = base64.b64encode(data).decode()
        store = _Store()
        markdown, images = ImageResolver().resolve_data_uri_images(
            rf"![C:\Users\Frank\RichOle\YAJ]7D)SW_W6.png](data:image/x-emf;base64,{encoded})",
            store,
            7,
        )
        self.assertEqual(1, len(images))
        self.assertNotIn("base64", markdown)
        self.assertNotIn("data:image", markdown)
        self.assertTrue(store.saved[0][2].endswith(".png"))

    def test_html_data_uri_becomes_markdown_and_icons_are_removed(self):
        data = _png()
        uri = "data:image/png;base64," + base64.b64encode(data).decode()
        store = _Store()
        markdown, images = ImageResolver().resolve_html_data_uri_images(
            f'<p><img class="x" src="{uri}" alt="x"></p>', store, 2
        )
        self.assertEqual(1, len(images))
        self.assertIn("![image](local://images/", markdown)

        tiny_uri = "data:image/png;base64," + base64.b64encode(_png((16, 16))).decode()
        markdown, images = ImageResolver().resolve_html_data_uri_images(
            f'<img src="{tiny_uri}">', store, 2
        )
        self.assertEqual("", markdown)
        self.assertEqual([], images)

    def test_resolve_and_store_deduplicates_inline_refs_and_preserves_title(self):
        data = _png()
        result = ReadResult(
            markdown_content='![one](images/photo.png "caption") and ![two](images/photo.png)',
            image_refs=[
                ImageRef(
                    filename="photo.png",
                    original_ref="images/photo.png",
                    mime_type="image/png",
                    image_data=data,
                )
            ],
        )
        store = _Store()
        markdown, images = ImageResolver().resolve_and_store(result, store, 11)

        self.assertEqual(1, len(store.saved))
        self.assertEqual(1, len(images))
        self.assertEqual(2, markdown.count("local://images/"))
        self.assertIn('"caption"', markdown)

    def test_relative_html_ref_uses_same_inline_storage_cache(self):
        data = _png()
        result = ReadResult(
            markdown_content='<img src="images/photo.png" alt="photo">',
            image_refs=[
                ImageRef(
                    filename="photo.png",
                    original_ref="images/photo.png",
                    mime_type="image/png",
                    image_data=data,
                )
            ],
        )
        store = _Store()
        markdown, images = ImageResolver().resolve_and_store(result, store, 3)
        self.assertIn('src="local://images/', markdown)
        self.assertEqual(1, len(images))

    def test_markdown_reference_variants_preserve_title_and_angle_destination(self):
        data = _png()
        result = ReadResult(
            markdown_content='![one](<images/a (1).png> "stage 1) result")',
            image_refs=[
                ImageRef(
                    filename="a (1).png",
                    original_ref="images/a (1).png",
                    mime_type="image/png",
                    image_data=data,
                )
            ],
        )
        store = _Store()
        markdown, images = ImageResolver().resolve_and_store(result, store, 11)
        self.assertEqual(1, len(images))
        self.assertIn('<local://images/', markdown)
        self.assertIn('> "stage 1) result")', markdown)

    def test_bare_base64_and_wrapped_data_uri_are_resolved(self):
        data = _png()
        encoded = base64.b64encode(data).decode()
        store = _Store()
        markdown, images = ImageResolver().resolve_bare_base64_content(
            f"data:image/png;base64,{encoded} and (data:image/png;base64,{encoded})",
            store,
            4,
        )
        self.assertEqual(2, len(images))
        self.assertEqual(2, markdown.count("local://images/"))

    def test_remote_resolution_respects_ssrf_and_non_image_content_type(self):
        data = _png()
        response = _Response(data)
        session = _Session(response)
        store = _Store()
        with mock.patch.dict(os.environ, {"SSRF_WHITELIST": "127.0.0.1"}, clear=False):
            markdown, images = ImageResolver(session).resolve_remote_images(
                "![remote](http://127.0.0.1/image.png)", store, 5
            )
        self.assertEqual(1, len(images))
        self.assertIn("local://images/", markdown)
        self.assertEqual(1, len(session.calls))
        self.assertTrue(response.closed)

        bad_session = _Session(_Response(b"plain", "text/plain"))
        markdown, images = ImageResolver(bad_session).resolve_remote_images(
            "![remote](http://127.0.0.1/image.png)", store, 5
        )
        self.assertEqual([], images)
        self.assertEqual("![remote](http://127.0.0.1/image.png)", markdown)

    def test_remote_whitelist_keeps_url_without_upload_and_html_decodes_entities(self):
        session = _Session(_Response(_png()))
        store = _Store()
        url = "http://cdn.example.test/image.png?a=1&amp;b=2"
        with mock.patch.dict(
            os.environ,
            {"IMAGE_HOST_KEEP_URL": "cdn.example.test", "SSRF_WHITELIST": ""},
            clear=False,
        ):
            markdown, images = ImageResolver(session).resolve_remote_images(
                f'<img src="{url}">', store, 6
            )
        self.assertEqual([], store.saved)
        self.assertEqual(1, len(images))
        self.assertIn("?a=1&b=2", markdown)

    def test_remote_budget_is_independent_for_markdown_and_html_passes(self):
        session = _Session(_Response(_png()))
        store = _Store()
        markdown = (
            "![md](http://127.0.0.1/md.png) "
            '<img src="http://127.0.0.1/html.png">'
        )
        with mock.patch.dict(os.environ, {"SSRF_WHITELIST": "127.0.0.1"}, clear=False):
            with mock.patch("docreader.image_resolver.MAX_REMOTE_IMAGES", 1):
                updated, images = ImageResolver(session).resolve_remote_images(
                    markdown, store, 5
                )
        self.assertEqual(2, len(images))
        self.assertEqual(2, len(store.saved))
        self.assertNotIn("127.0.0.1", updated)

    def test_remote_cancellation_stops_before_fetch(self):
        import threading

        session = _Session(_Response(_png()))
        event = threading.Event()
        event.set()
        store = _Store()
        markdown, images = ImageResolver(session).resolve_remote_images(
            "![remote](http://127.0.0.1/image.png)",
            store,
            5,
            cancel_event=event,
        )
        self.assertEqual([], images)
        self.assertEqual([], session.calls)
        self.assertIn("http://127.0.0.1/image.png", markdown)

    def test_base64_and_extension_helpers_preserve_compatibility(self):
        payload = base64.urlsafe_b64encode(_png()).decode().rstrip("=")
        self.assertEqual(_png(), decode_base64_flexible(payload))
        self.assertEqual("", ext_from_url_path("https://example.test/a.png?x=1"))
        self.assertEqual(".png", ext_from_url_path("a.png"))


if __name__ == "__main__":
    import unittest

    unittest.main()

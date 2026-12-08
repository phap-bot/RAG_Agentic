import unittest

from docreader.models.document import Document
from docreader.parser.audio_parser import AudioParser, is_audio_format
from docreader.parser.parser import Parser
from docreader.parser.registry import registry


AUDIO_BYTES = b"audio-payload\x00\x01"


class AudioParserTest(unittest.TestCase):
    def test_audio_placeholder_and_raw_bytes_match_go_contract(self):
        document = AudioParser(file_name="voice.wav", file_type="wav").parse_into_text(
            AUDIO_BYTES
        )

        self.assertEqual("[Audio file: voice.wav]", document.content)
        self.assertTrue(document.is_audio)
        self.assertEqual(AUDIO_BYTES, document.audio_data)

    def test_empty_filename_uses_go_default(self):
        document = AudioParser(file_type="mp3").parse_into_text(AUDIO_BYTES)

        self.assertEqual("[Audio file: audio.mp3]", document.content)
        self.assertTrue(document.is_audio)
        self.assertEqual(AUDIO_BYTES, document.audio_data)

    def test_audio_format_normalization_matches_go(self):
        for extension in ("mp3", ".WAV", "m4a", "FLAC", "ogg", "AAC"):
            with self.subTest(extension=extension):
                self.assertTrue(is_audio_format(extension))
        self.assertFalse(is_audio_format("opus"))

    def test_registry_routes_all_supported_audio_extensions(self):
        for extension in ("mp3", "wav", "m4a", "flac", "ogg", "aac"):
            with self.subTest(extension=extension):
                self.assertIs(registry.get_parser_class("", extension), AudioParser)

    def test_parser_facade_preserves_audio_result(self):
        document = Parser().parse_file("voice.ogg", ".OGG", AUDIO_BYTES)

        self.assertIsInstance(document, Document)
        self.assertEqual("[Audio file: voice.ogg]", document.content)
        self.assertTrue(document.is_audio)
        self.assertEqual(AUDIO_BYTES, document.audio_data)


if __name__ == "__main__":
    unittest.main()

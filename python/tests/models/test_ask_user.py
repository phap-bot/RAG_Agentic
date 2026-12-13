import unittest

from rag_agentic.models.ask_user import (
    ASK_USER_MAX_OPTION_LEN,
    ASK_USER_MAX_QUESTION_LEN,
    ASK_USER_MAX_TEXT_LEN,
    AskUserField,
    AskUserPromptRequest,
    AskUserPromptResponse,
    validate_ask_user_response,
)


class AskUserModelTests(unittest.TestCase):
    def test_request_validation_trims_question_and_field_name(self):
        question = AskUserPromptRequest(
            "  choose  ", fields=[AskUserField(" env ", "select", options=["dev", "prod"], required=True)],
        )
        question.validate()
        self.assertEqual("choose", question.question)
        self.assertEqual("env", question.fields[0].name)

    def test_request_rejects_oversized_duplicate_and_encoded_choices(self):
        invalid = (
            (AskUserPromptRequest(" " * 2), "question is required"),
            (AskUserPromptRequest("q" * (ASK_USER_MAX_QUESTION_LEN + 1)), "exceeds"),
            (AskUserPromptRequest("q", options=["same", "same"]), "duplicate"),
            (AskUserPromptRequest("q", options=['["a", "b"]']), "encoded array"),
            (AskUserPromptRequest("q", options=["x" * (ASK_USER_MAX_OPTION_LEN + 1)]), "at most"),
            (AskUserPromptRequest("q", options=["a"], fields=[AskUserField("x", "text")]), "either"),
            (AskUserPromptRequest("q", fields=[AskUserField("x", "date")]), "unsupported"),
            (AskUserPromptRequest("q", fields=[AskUserField("x", "select")]), "needs options"),
        )
        for request, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                request.validate()

    def test_free_text_choice_single_select_and_decline_rules(self):
        free = AskUserPromptRequest("q")
        free.validate_answer(AskUserPromptResponse(text="answer"))
        with self.assertRaisesRegex(ValueError, "required"):
            free.validate_answer(AskUserPromptResponse())

        choice = AskUserPromptRequest("q", options=["a", "b"])
        choice.validate_answer(AskUserPromptResponse(selected=["b"]))
        for answer, message in (
            (AskUserPromptResponse(selected=["unknown"]), "not an option"),
            (AskUserPromptResponse(selected=["a", "b"]), "only one"),
            (AskUserPromptResponse(text="other"), "free text"),
            (AskUserPromptResponse(declined=True, selected=["a"]), "no content"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                choice.validate_answer(answer)

    def test_form_values_enforce_required_types_choices_and_text_limit(self):
        form = AskUserPromptRequest("q", fields=[
            AskUserField("env", "select", options=["dev", "prod"], required=True),
            AskUserField("replicas", "number"),
            AskUserField("tags", "multiselect", options=["a", "b"]),
            AskUserField("note", "text"),
        ])
        form.validate_answer(AskUserPromptResponse(values={
            "env": "prod", "replicas": 3.0, "tags": ["a"], "note": "ok",
        }))
        bad_values = (
            ({"replicas": 3}, 'field "env" is required'),
            ({"env": "staging"}, "not an option"),
            ({"env": "prod", "replicas": "3"}, "expects a number"),
            ({"env": "prod", "extra": True}, "unknown field"),
            ({"env": "prod", "note": "x" * (ASK_USER_MAX_TEXT_LEN + 1)}, "exceeds"),
        )
        for values, message in bad_values:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                form.validate_answer(AskUserPromptResponse(values=values))

    def test_response_decoder_rejects_unknown_fields(self):
        request = {"question": "q", "options": ["a", "b"]}
        validate_ask_user_response(request, {"selected": ["a"]})
        with self.assertRaisesRegex(ValueError, "unknown field"):
            validate_ask_user_response(request, {"selected": ["a"], "extra": 1})


if __name__ == "__main__":
    unittest.main()

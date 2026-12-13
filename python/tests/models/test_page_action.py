import unittest

from rag_agentic.models.page_action import (
    PAGE_ACTION_FILL,
    PAGE_ACTION_NAVIGATE,
    PAGE_ACTION_READ,
    PAGE_ACTION_SELECT,
    PAGE_EDIT_REPLACE,
    PageActionPromptRequest,
    PageActionPromptResponse,
    PageFillApplied,
    PageFillChange,
    PageNavigateTarget,
    PageTextEdit,
    validate_page_action_response,
)


class PageActionModelTests(unittest.TestCase):
    def test_request_validation_and_round_trip(self):
        request = PageActionPromptRequest(
            PAGE_ACTION_FILL,
            changes=[PageFillChange(" e1 ", edits=[PageTextEdit(PAGE_EDIT_REPLACE, "new", old_text="old")])],
        )
        request.validate()
        self.assertEqual("e1", request.changes[0].ref)
        self.assertEqual(request.to_wire(), PageActionPromptRequest.from_wire(request.to_wire()).to_wire())
        with self.assertRaisesRegex(ValueError, "changed twice"):
            PageActionPromptRequest(PAGE_ACTION_FILL, changes=[PageFillChange("e1", "a"), PageFillChange("e1", "b")]).validate()
        with self.assertRaisesRegex(ValueError, "start_line and line_count need a ref"):
            PageActionPromptRequest(PAGE_ACTION_READ, start_line=1).validate()
        with self.assertRaisesRegex(ValueError, "append needs text"):
            PageActionPromptRequest(PAGE_ACTION_FILL, changes=[PageFillChange("e1", edits=[PageTextEdit("append", "")])]).validate()

    def test_response_contract_rejects_unknown_and_unsafe_paths(self):
        nav = {"action": PAGE_ACTION_NAVIGATE, "target": {"page": "settings"}}
        validate_page_action_response(nav, {"location": "Settings", "return_path": "/settings?tab=users"})
        for response in (
            {"return_path": "https://example.com"},
            {"return_path": "//example.com"},
            {"extra": True},
        ):
            with self.assertRaises(ValueError):
                validate_page_action_response(nav, response)

    def test_fill_response_matches_requested_operation(self):
        fill = {"action": PAGE_ACTION_FILL, "changes": [{"ref": "e1", "value": "yes"}]}
        validate_page_action_response(fill, {"applied": [{"ref": "e1", "label": "Enabled"}]})
        for response in ({"snapshot": "unexpected"}, {"error": "failed", "applied": [{"ref": "e1"}]}, {"applied": [{"ref": "e1"}, {"ref": "e2"}]}):
            with self.assertRaises(ValueError):
                validate_page_action_response(fill, response)
        read = PageActionPromptRequest(PAGE_ACTION_READ)
        with self.assertRaisesRegex(ValueError, "carries no result"):
            read.validate_answer(PageActionPromptResponse(declined=True, snapshot="secret"))
        with self.assertRaisesRegex(ValueError, "applies nothing"):
            PageActionPromptRequest(PAGE_ACTION_SELECT, ref="e3").validate_answer(
                PageActionPromptResponse(applied=[PageFillApplied("e3")]),
            )

    def test_navigate_stayed_response_has_no_result(self):
        question = PageActionPromptRequest(PAGE_ACTION_NAVIGATE, target=PageNavigateTarget("settings"))
        question.validate_answer(PageActionPromptResponse(stayed=True))
        with self.assertRaisesRegex(ValueError, "carries no result"):
            question.validate_answer(PageActionPromptResponse(stayed=True, snapshot="page"))


if __name__ == "__main__":
    unittest.main()

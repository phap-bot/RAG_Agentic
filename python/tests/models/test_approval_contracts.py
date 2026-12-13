import unittest

from rag_agentic.models.approval import (
    MCPOAuthPromptRequest,
    MCPOAuthPromptResponse,
    ToolApprovalPromptRequest,
    ToolApprovalPromptResponse,
    validate_mcp_oauth_response,
    validate_tool_approval_response,
)


class ApprovalContractTests(unittest.TestCase):
    def test_tool_approval_request_keeps_go_wire_names_and_omits_empty_options(self):
        request = ToolApprovalPromptRequest(
            service_id="svc", service_name="Service", mcp_tool_name="write",
            registered_tool_name="mcp_write", args={"path": "a"}, grant="fs.write",
            grant_scope="folder /tmp",
        )
        self.assertEqual({
            "service_id": "svc", "service_name": "Service",
            "mcp_tool_name": "write", "registered_tool_name": "mcp_write",
            "args": {"path": "a"}, "grant": "fs.write", "grant_scope": "folder /tmp",
        }, request.to_wire())
        self.assertEqual(request, ToolApprovalPromptRequest.from_wire(request.to_wire()))

    def test_approval_response_wire_omits_false_optional_fields(self):
        self.assertEqual({"approved": True}, ToolApprovalPromptResponse(approved=True).to_wire())
        response = ToolApprovalPromptResponse(
            approved=True, modified_args={"path": "b"}, allow_in_session=True,
            scope="session", access="read",
        )
        self.assertEqual({
            "approved": True, "modified_args": {"path": "b"},
            "allow_in_session": True, "scope": "session", "access": "read",
        }, response.to_wire())

    def test_approval_response_validation_requires_approval_boolean(self):
        for response in ({}, {"approved": "yes"}, [], None):
            with self.subTest(response=response), self.assertRaises(ValueError):
                validate_tool_approval_response({}, response)

    def test_modified_args_must_be_an_approved_json_object(self):
        validate_tool_approval_response({}, {"approved": True, "modified_args": {"path": "b"}})
        for response in (
            {"approved": False, "modified_args": {"path": "b"}},
            {"approved": True, "modified_args": None},
            {"approved": True, "modified_args": []},
            {"approved": True, "unknown": 1},
        ):
            with self.subTest(response=response), self.assertRaises(ValueError):
                validate_tool_approval_response({}, response)

    def test_allow_in_session_requires_approved_request_with_grant(self):
        request = ToolApprovalPromptRequest(grant="fs.write", grant_scope="/tmp").to_wire()
        validate_tool_approval_response(request, {"approved": True, "allow_in_session": True})
        for bad_request, response in (
            ({}, {"approved": True, "allow_in_session": True}),
            (request, {"approved": False, "allow_in_session": True}),
        ):
            with self.subTest(request=bad_request, response=response), self.assertRaises(ValueError):
                validate_tool_approval_response(bad_request, response)

    def test_oauth_contract_uses_its_own_authorization_field(self):
        request = MCPOAuthPromptRequest("svc", "Service", "write")
        self.assertEqual({"service_id": "svc", "service_name": "Service", "mcp_tool_name": "write"}, request.to_wire())
        self.assertEqual({"authorized": True}, MCPOAuthPromptResponse(authorized=True).to_wire())
        validate_mcp_oauth_response({}, {"authorized": True, "future_field": "ignored"})
        with self.assertRaises(ValueError):
            validate_mcp_oauth_response({}, {"authorized": "yes"})


if __name__ == "__main__":
    unittest.main()

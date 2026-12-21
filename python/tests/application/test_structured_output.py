from rag_agentic.application.structured_output import response_format_unsupported
from rag_agentic.models.http_transport import HTTPError


def test_response_format_fallback_matches_explicit_capability_errors_only():
    supported_error = HTTPError(
        422,
        '{"error":{"param":"response_format",'
        '"message":"This endpoint does not support response_format"}}',
        {},
    )
    unrelated_parameter = HTTPError(
        400,
        '{"error":{"param":"temperature",'
        '"message":"unsupported parameter temperature"}}',
        {},
    )
    server_error = HTTPError(
        500,
        '{"error":{"message":"response_format is unsupported"}}',
        {},
    )
    ambiguous_array_error = HTTPError(
        400,
        '{"error":{"message":"invalid response_format array"}}',
        {},
    )

    assert response_format_unsupported(supported_error)
    assert not response_format_unsupported(unrelated_parameter)
    assert not response_format_unsupported(server_error)
    assert not response_format_unsupported(ambiguous_array_error)

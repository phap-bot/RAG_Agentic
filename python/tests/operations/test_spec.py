import json
from pathlib import Path

import pytest

from rag_agentic.operations import Catalog, SpecError, from_spec


def fixture_spec() -> dict:
    document_schema = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "x-agent": "knowledge_id"},
            "title": {"type": "string", "x-agent": True},
            "status": {"allOf": [{"$ref": "#/definitions/Status"}], "x-agent": True},
            "strategy": {"allOf": [{"$ref": "#/definitions/Strategy"}], "x-agent": True},
            "details": {"type": "object", "x-agent": True, "x-agent-keys": "via|trigger"},
            "tags": {"type": "array", "items": {"type": "string"}, "x-agent": True},
            "secret": {"type": "string"},
        },
    }
    return {
        "basePath": "/api/v1",
        "definitions": {
            "Envelope": {"type": "object", "properties": {"success": {"type": "boolean"}, "data": {}}},
            "Status": {"type": "string", "enum": ["ok", "failed"]},
            "Strategy": {"type": "object", "properties": {"vector_enabled": {"type": "boolean", "x-agent": True}, "secret_mode": {"type": "string"}}},
            "Document": document_schema,
            "CreateBody": {
                "type": "object", "required": ["name"],
                "properties": {
                    "name": {"type": "string", "description": "Name", "x-agent": True},
                    "id": {"type": "string", "description": "ID", "x-agent": "knowledge_base_id", "x-agent-response": True},
                    "indexing_strategy": {
                        "type": "object", "description": "Strategy", "x-agent": True, "x-agent-response": True,
                        "properties": {"vector": {"type": "boolean", "description": "Vector", "x-agent": True}},
                    },
                },
            },
        },
        "paths": {
            "/knowledge-bases/{id}/docs": {
                "get": {
                    "summary": " List documents ",
                    "description": "Human description",
                    "x-agent": {"id": "doc.list", "risk": "read"},
                    "x-agent-hint": " Model hint ",
                    "parameters": [
                        {"name": "id", "in": "path", "type": "string", "required": True, "description": "KB", "x-agent": "knowledge_base_id"},
                        {"name": "status", "in": "query", "type": "string", "enum": ["ok", "failed"], "description": "Status", "x-agent": True},
                        {"name": "page_size", "in": "query", "type": "integer", "minimum": 1, "maximum": 1000, "description": "Page size", "x-agent": True, "x-agent-maximum": "50"},
                        {"name": "tenant_id", "in": "query", "type": "string", "description": "Hidden"},
                    ],
                    "responses": {"200": {"schema": {"allOf": [
                        {"$ref": "#/definitions/Envelope"},
                        {"type": "object", "properties": {"data": {"type": "array", "items": {"$ref": "#/definitions/Document"}}, "total": {"type": "integer", "x-agent": True}}},
                    ]}}},
                }
            },
            "/knowledge/{id}": {
                "get": {
                    "summary": "Get document", "x-agent": {"id": "doc.get", "risk": "read"},
                    "parameters": [{"name": "id", "in": "path", "type": "string", "required": True, "description": "ID", "x-agent": "knowledge_id"}],
                    "responses": {"200": {"schema": {"allOf": [
                        {"$ref": "#/definitions/Envelope"},
                        {"type": "object", "properties": {"data": {"$ref": "#/definitions/Document"}}},
                    ]}}},
                },
                "delete": {
                    "summary": "Delete document", "x-agent": {"id": "doc.delete", "risk": "destructive", "target": "doc.get", "label": "title"},
                    "parameters": [{"name": "id", "in": "path", "type": "string", "required": True, "description": "ID", "x-agent": "knowledge_id"}],
                    "responses": {"200": {"schema": {"type": "object", "properties": {"message": {"type": "string", "x-agent": True}}}}},
                },
            },
            "/knowledge-bases": {
                "post": {
                    "summary": "Create knowledge base", "x-agent": {"id": "knowledge_base.create", "risk": "write", "label_param": "name"},
                    "parameters": [{"name": "body", "in": "body", "required": True, "schema": {"$ref": "#/definitions/CreateBody"}}],
                    "responses": {"201": {"schema": {"type": "object", "properties": {"name": {"type": "string", "x-agent": True}}}}},
                }
            },
        },
    }


def test_compiles_allowlisted_operations_routes_params_and_projections() -> None:
    operations = from_spec(fixture_spec())
    catalog = Catalog(operations)
    assert [operation.id for operation in catalog.all()] == ["doc.delete", "doc.get", "doc.list", "knowledge_base.create"]

    listing = catalog.get("doc.list")
    assert listing is not None
    assert listing.route == "/api/v1/knowledge-bases/:id/docs"
    assert listing.summary == "List documents"
    assert listing.description == "Model hint"
    assert [param.name for param in listing.params] == ["knowledge_base_id", "status", "page_size"]
    assert listing.param("status").enum == ["ok", "failed"]
    assert (listing.param("page_size").minimum, listing.param("page_size").maximum) == (1, 50)
    assert listing.result.list_result is True
    assert {field.output_key for field in listing.result.fields} == {
        "knowledge_id", "title", "status", "vector_enabled", "via", "trigger", "tags"
    }
    assert [(field.source, field.output_key) for field in listing.result.meta] == [("total", "total")]

    delete = catalog.get("doc.delete")
    assert delete is not None and delete.target.operation == "doc.get" and delete.target.label == "title"
    assert delete.result.root == ""


def test_compiles_repository_swagger_into_the_live_safe_catalog() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    document = json.loads((repository_root / "docs" / "swagger.json").read_text(encoding="utf-8"))
    catalog = Catalog(from_spec(document))
    assert len(catalog.all()) > 100
    assert catalog.get("knowledge_base.search") is not None
    assert catalog.get("system_admin.list_users") is not None


def test_flattens_nested_body_and_keeps_response_only_fields_out_of_request() -> None:
    create = Catalog(from_spec(fixture_spec())).get("knowledge_base.create")
    assert create is not None
    assert {param.name: (param.key, param.required) for param in create.params} == {
        "name": ("name", True), "vector": ("indexing_strategy.vector", False)
    }


def test_method_selector_catch_all_and_explicit_null_root() -> None:
    document = {
        "basePath": "/api/v1",
        "paths": {"/wiki/{slug}": {
            "get": {
                "summary": "Wiki page", "x-agent": {"id": "wiki.get", "risk": "read", "method": "post", "catch_all": "slug", "root": None},
                "responses": {"200": {"schema": {"type": "object", "properties": {"title": {"type": "string", "x-agent": True}}}}},
            },
            "post": {
                "summary": "Wiki page", "x-agent": {"id": "wiki.get", "risk": "read", "method": "post", "catch_all": "slug", "root": None},
                "parameters": [{"name": "slug", "in": "path", "type": "string", "required": True, "description": "Slug", "x-agent": True}],
                "responses": {"200": {"schema": {"type": "object", "properties": {"title": {"type": "string", "x-agent": True}}}}},
            },
        }},
    }
    operations = from_spec(document)
    assert len(operations) == 1
    assert operations[0].route == "/api/v1/wiki/*slug"
    assert operations[0].result.root == ""


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda spec: spec["paths"]["/knowledge/{id}"]["get"]["x-agent"].update(rsik="read"), "unknown field"),
        (lambda spec: spec["paths"]["/knowledge/{id}"]["get"]["responses"].clear(), "no success response schema"),
        (lambda spec: spec["definitions"].pop("Document"), "undefined schema"),
        (lambda spec: spec["paths"]["/knowledge-bases/{id}/docs"]["get"]["parameters"][0].pop("x-agent"), "not exposed"),
    ],
)
def test_rejects_malformed_specs(mutate, message: str) -> None:
    spec = fixture_spec()
    if mutate.__code__.co_argcount == 1:
        mutate(spec)
    with pytest.raises(SpecError, match=message):
        from_spec(spec)


def test_rejects_invalid_agent_extension_types_and_method_names() -> None:
    spec = fixture_spec()
    spec["paths"]["/knowledge-bases/{id}/docs"]["get"]["parameters"][2]["x-agent-maximum"] = 50
    with pytest.raises(SpecError, match="must be a string"):
        from_spec(spec)

    spec = fixture_spec()
    spec["paths"]["/knowledge-bases/{id}/docs"]["get"]["x-agent"]["method"] = "fetch"
    with pytest.raises(SpecError, match="unknown method"):
        from_spec(spec)

from rag_agentic.application import parser_engine_catalog_service as catalog
from rag_agentic.application.parser_engine_catalog_service import (
    ParserEngineCatalogService,
    ParserEngineReaderConnection,
    ParserEngineTenantSettings,
    redact_docreader_address,
)
from rag_agentic.models.parser_engine import ParserEngineConfig, ParserEngineInfo


class Settings:
    def __init__(self, value):
        self.value = value
        self.tenant_ids = []

    def get_parser_engine_settings(self, tenant_id):
        self.tenant_ids.append(tenant_id)
        return self.value


class Reader:
    def __init__(self, response=None, error=None):
        self.response = response or []
        self.error = error
        self.overrides = []

    def list_engines(self, overrides):
        self.overrides.append(dict(overrides))
        if self.error:
            raise self.error
        return self.response


class Resolver:
    def __init__(self, connection):
        self.connection = connection
        self.calls = []

    def resolve(self, tenant_id, overrides):
        self.calls.append((tenant_id, dict(overrides)))
        return self.connection


def test_list_is_tenant_scoped_injects_trusted_app_id_and_redacts_address(monkeypatch):
    monkeypatch.setattr(
        catalog,
        "local_parser_engine_catalog",
        lambda connected, overrides, **kwargs: [
            ParserEngineInfo("simple", "local", ("txt",), True)
        ],
    )
    settings = Settings(
        ParserEngineTenantSettings(
            parser_engine_config=ParserEngineConfig(mineru_endpoint="http://mineru"),
            weknoracloud_app_id="trusted-app",
        )
    )
    reader = Reader([{"Name": "remote", "Description": "discovered", "FileTypes": ["pdf"], "Available": True}])
    resolver = Resolver(
        ParserEngineReaderConnection(reader, True, "https://user:password@reader.test/path?token=x")
    )
    service = ParserEngineCatalogService(settings, resolver)

    result = service.list_parser_engines(23)

    assert settings.tenant_ids == [23]
    assert resolver.calls == [(23, {"mineru_endpoint": "http://mineru", "weknoracloud_app_id": "trusted-app"})]
    assert reader.overrides == [resolver.calls[0][1]]
    assert result["docreader_addr"] == "https://reader.test"
    assert "password" not in str(result)
    assert result["docreader_transport"] == "https"
    assert result["connected"] is True
    assert result["data"] == [
        {"Name": "simple", "Description": "local", "FileTypes": ["txt"], "Available": True, "UnavailableReason": ""},
        {"Name": "remote", "Description": "discovered", "FileTypes": ["pdf"], "Available": True, "UnavailableReason": ""},
    ]


def test_remote_catalog_failure_is_best_effort(monkeypatch):
    monkeypatch.setattr(
        catalog,
        "local_parser_engine_catalog",
        lambda connected, overrides, **kwargs: [
            ParserEngineInfo("builtin", "local", ("pdf",), True)
        ],
    )
    reader = Reader(error=RuntimeError("down"))
    service = ParserEngineCatalogService(
        Settings(ParserEngineTenantSettings()),
        Resolver(ParserEngineReaderConnection(reader, True, "reader:9000")),
    )
    assert service.list_parser_engines(7)["data"][0]["Name"] == "builtin"


def test_docreader_address_redaction_removes_userinfo_and_suffixes():
    assert redact_docreader_address("http://alice:secret@reader:9000/a?q=1#f") == "http://reader:9000"
    assert redact_docreader_address("alice:secret@reader:9000/a") == "reader:9000"

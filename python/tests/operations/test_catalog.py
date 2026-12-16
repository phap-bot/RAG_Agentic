import pytest

from rag_agentic.operations import (
    Access,
    Catalog,
    CatalogError,
    Field,
    ItemTarget,
    Operation,
    Param,
    Result,
    Target,
    Withholding,
)


def param(name: str, location: str = "path", kind: str = "string", **kwargs: object) -> Param:
    return Param(name, location, kind, description="identifier", **kwargs)  # type: ignore[arg-type]


def read_op(
    op_id: str = "knowledge.get",
    route: str = "/api/v1/knowledge/:id",
    params: list[Param] | None = None,
    *,
    fields: list[Field] | None = None,
    role: str = "",
) -> Operation:
    return Operation(
        op_id,
        "GET",
        route,
        [param("knowledge_id", key="id", required=True)] if params is None else params,
        summary="Read knowledge",
        result=Result(root="data", fields=fields or [Field("title")]),
        role=role,
    )


def test_catalog_sorts_validates_and_finds_by_terms_and_domain() -> None:
    catalog = Catalog([
        read_op("knowledge.list", "/api/v1/knowledge", [], fields=[Field("title")]),
        read_op(),
    ])
    assert [op.id for op in catalog.all()] == ["knowledge.get", "knowledge.list"]
    assert catalog.get("knowledge.get") is not None
    assert [op.id for op in catalog.find("READ KNOWLEDGE", " KNOWLEDGE ")] == ["knowledge.get", "knowledge.list"]
    assert catalog.domains() == ["knowledge"]


@pytest.mark.parametrize(
    "operation",
    [
        read_op("auth.get", "/api/v1/auth/me", []),
        read_op("x.get", "/api/v1/knowledge-bases/:id/credentials", [param("id", key="id", required=True)]),
        read_op("x.get", "/api/v1/sandbox-configs/:id", [param("id", key="id", required=True)]),
        read_op("x.get", "/api/v1/knowledge/:id/shares", [param("id", key="id", required=True)]),
        read_op("x.get", "/api/v1/knowledge/:id/Foo", [param("id", key="id", required=True)]),
    ],
)
def test_catalog_rejects_outside_forbidden_and_malformed_routes(operation: Operation) -> None:
    with pytest.raises(CatalogError):
        Catalog([operation])


def test_catalog_checks_methods_path_parameters_and_duplicate_wire_names() -> None:
    no_route = read_op(params=[param("id", key="missing", required=True)])
    missing = read_op(params=[])
    write_get = Operation("knowledge.update", "GET", "/api/v1/knowledge", summary="Update", risk="write")
    duplicate = read_op(params=[
        param("knowledge_id", key="id", required=True),
        param("filter", "query", "string", key="q", required=False),
        param("search", "query", "string", key="q", required=False),
    ])
    for operation in (no_route, missing, write_get, duplicate):
        with pytest.raises(CatalogError):
            Catalog([operation])


def test_catalog_requires_target_for_mutations_and_validates_approval_label() -> None:
    missing_target = Operation(
        "knowledge.delete", "DELETE", "/api/v1/knowledge/:id",
        [param("knowledge_id", key="id", required=True)], summary="Delete", risk="destructive",
    )
    with pytest.raises(CatalogError, match="must declare a target"):
        Catalog([missing_target])

    get = read_op()
    delete = Operation(
        "knowledge.delete", "DELETE", "/api/v1/knowledge/:id",
        [param("knowledge_id", key="id", required=True)], summary="Delete", risk="destructive",
        target=Target("knowledge.get", "title"),
    )
    assert Catalog([delete, get]).get("knowledge.delete") is delete
    bad_label = Operation(
        "knowledge.delete", "DELETE", "/api/v1/knowledge/:id",
        [param("knowledge_id", key="id", required=True)], summary="Delete", risk="destructive",
        target=Target("knowledge.get", "secret"),
    )
    with pytest.raises(CatalogError, match="target label"):
        Catalog([bad_label, get])


def test_batch_target_requires_capped_required_list_and_compatible_item_read() -> None:
    get_kb = read_op("knowledge_base.get", "/api/v1/knowledge-bases/:id", [param("knowledge_base_id", key="id", required=True)])
    get_doc = read_op("knowledge.get", params=[param("knowledge_id", key="id", required=True)])
    batch = Operation(
        "knowledge.batch_delete", "POST", "/api/v1/knowledge/batch-delete",
        [
            param("knowledge_base_id", "body", "string", key="kb_id", required=True),
            param("knowledge_ids", "body", "string_list", key="ids", required=True, max_items=20),
        ],
        summary="Delete knowledge", risk="destructive",
        target=Target("knowledge_base.get", "title", ItemTarget("knowledge_ids", "knowledge.get", "knowledge_id", "title")),
    )
    assert Catalog([get_kb, get_doc, batch]).get(batch.id) is batch
    batch.params[1].max_items = 21
    with pytest.raises(CatalogError, match="capped"):
        Catalog([get_kb, get_doc, batch])


def test_catalog_withholds_by_access_and_requires_approval_by_risk() -> None:
    viewer_read = read_op()
    admin_read = read_op("system_admin.list_users", "/api/v1/system/admin/users", [], role="admin")
    admin_read.system_admin = True
    write = Operation(
        "knowledge.rename", "PATCH", "/api/v1/knowledge/:id",
        [param("knowledge_id", key="id", required=True)], summary="Rename", risk="write",
        target=Target("knowledge.get", "title"), role="viewer",
    )
    catalog = Catalog([viewer_read, admin_read, write])

    viewer = Access("confirm", role="viewer", enforce_role=True)
    assert catalog.withheld(viewer, viewer_read) is None
    assert catalog.withheld(viewer, admin_read) == Withholding(system_admin=True)
    assert catalog.withheld(viewer, write) is None
    assert [op.id for op in catalog.for_access(viewer).all()] == ["knowledge.get", "knowledge.rename"]
    assert viewer.needs_approval(write)
    assert not Access("auto_write").needs_approval(write)
    assert Access("read_only").needs_approval(write)


def test_mutation_is_withheld_when_its_approval_read_is_unavailable() -> None:
    target = read_op(role="admin")
    mutation = Operation(
        "knowledge.delete", "DELETE", "/api/v1/knowledge/:id",
        [param("knowledge_id", key="id", required=True)], summary="Delete", risk="destructive",
        target=Target("knowledge.get", "title"), role="viewer",
    )
    catalog = Catalog([target, mutation])
    reason = catalog.withheld(Access("confirm", role="viewer", enforce_role=True), mutation)
    assert reason is not None and reason.role == "admin"

\n
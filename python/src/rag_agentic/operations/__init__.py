"""Allow-listed API operation contracts used by agent tool runtimes."""

from rag_agentic.operations.contracts import (
    Field,
    ItemTarget,
    Operation,
    Param,
    Projected,
    Result,
    RISK_DESTRUCTIVE,
    RISK_PROBE,
    RISK_READ,
    RISK_WRITE,
    Target,
)
from rag_agentic.operations.catalog import Access, Catalog, CatalogError, Withholding
from rag_agentic.operations.projection import project_response
from rag_agentic.operations.request import Call, ParamError, build_call
from rag_agentic.operations.dispatcher import DispatchResponse, OperationDispatcher, OperationIdentity
from rag_agentic.operations.spec import SpecError, from_spec

__all__ = [
    "Call",
    "Access",
    "Catalog",
    "CatalogError",
    "DispatchResponse",
    "Field",
    "ItemTarget",
    "Operation",
    "OperationDispatcher",
    "OperationIdentity",
    "Param",
    "ParamError",
    "Projected",
    "Result",
    "RISK_DESTRUCTIVE",
    "RISK_PROBE",
    "RISK_READ",
    "RISK_WRITE",
    "SpecError",
    "Target",
    "Withholding",
    "build_call",
    "from_spec",
    "project_response",
]

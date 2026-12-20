from __future__ import annotations

import zipfile
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from rag_agentic.agent.data_analysis_session import (
    DataAnalysisSession,
    _detect_excel_header_row,
)
from rag_agentic.agent.data_analysis_tools import (
    TOOL_DATA_ANALYSIS,
    DataAnalysisToolSet,
)
from rag_agentic.agent.round_runner import ToolCallContext


class _Knowledge:
    def __init__(self, path: str, file_type: str = "xlsx") -> None:
        self.path = path
        self.file_type = file_type

    def get_knowledge_by_id_only(self, knowledge_id: str):
        if knowledge_id != "doc-1":
            return None
        return {
            "id": knowledge_id,
            "knowledge_base_id": "kb-1",
            "file_path": self.path,
            "file_type": self.file_type,
        }


class _Files:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    def get_file(self, reference: str):
        return BytesIO(self.files[reference])


def _write_xlsx(
    path: Path,
    sheets: dict[str, list[list[object | None]]],
    merges: dict[str, list[str]] | None = None,
    extra_cells: dict[str, dict[str, object]] | None = None,
) -> None:
    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg_rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    content_ns = "http://schemas.openxmlformats.org/package/2006/content-types"
    ET.register_namespace("", main_ns)
    ET.register_namespace("r", rel_ns)

    workbook = ET.Element(f"{{{main_ns}}}workbook")
    sheet_group = ET.SubElement(workbook, f"{{{main_ns}}}sheets")
    relationships = ET.Element(f"{{{pkg_rel_ns}}}Relationships")
    content_types = ET.Element(f"{{{content_ns}}}Types")
    ET.SubElement(
        content_types,
        f"{{{content_ns}}}Default",
        {
            "Extension": "rels",
            "ContentType": "application/vnd.openxmlformats-package.relationships+xml",
        },
    )
    ET.SubElement(
        content_types,
        f"{{{content_ns}}}Default",
        {"Extension": "xml", "ContentType": "application/xml"},
    )
    ET.SubElement(
        content_types,
        f"{{{content_ns}}}Override",
        {
            "PartName": "/xl/workbook.xml",
            "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
        },
    )

    sheet_xml: dict[str, bytes] = {}
    for index, (name, rows) in enumerate(sheets.items(), start=1):
        relation_id = f"rId{index}"
        ET.SubElement(
            sheet_group,
            f"{{{main_ns}}}sheet",
            {"name": name, "sheetId": str(index), f"{{{rel_ns}}}id": relation_id},
        )
        ET.SubElement(
            relationships,
            f"{{{pkg_rel_ns}}}Relationship",
            {
                "Id": relation_id,
                "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
                "Target": f"worksheets/sheet{index}.xml",
            },
        )
        root = ET.Element(f"{{{main_ns}}}worksheet")
        data = ET.SubElement(root, f"{{{main_ns}}}sheetData")
        for row_number, row_values in enumerate(rows, start=1):
            row_node = ET.SubElement(data, f"{{{main_ns}}}row", {"r": str(row_number)})
            for column_number, value in enumerate(row_values, start=1):
                if value is None:
                    continue
                cell = ET.SubElement(
                    row_node,
                    f"{{{main_ns}}}c",
                    {"r": _cell_name(column_number, row_number)},
                )
                if isinstance(value, str):
                    cell.set("t", "inlineStr")
                    inline = ET.SubElement(cell, f"{{{main_ns}}}is")
                    text = ET.SubElement(inline, f"{{{main_ns}}}t")
                    text.text = value
                else:
                    raw_value = ET.SubElement(cell, f"{{{main_ns}}}v")
                    raw_value.text = (
                        str(value).lower() if isinstance(value, bool) else str(value)
                    )
        sheet_merges = (merges or {}).get(name, [])
        if sheet_merges:
            merge_cells = ET.SubElement(
                root, f"{{{main_ns}}}mergeCells", {"count": str(len(sheet_merges))}
            )
            for merge_ref in sheet_merges:
                ET.SubElement(
                    merge_cells,
                    f"{{{main_ns}}}mergeCell",
                    {"ref": merge_ref},
                )
        for cell_ref, value in (extra_cells or {}).get(name, {}).items():
            row_number = int("".join(char for char in cell_ref if char.isdigit()))
            row_node = data.find(f"{{{main_ns}}}row[@r='{row_number}']")
            if row_node is None:
                row_node = ET.SubElement(
                    data, f"{{{main_ns}}}row", {"r": str(row_number)}
                )
            cell = ET.SubElement(row_node, f"{{{main_ns}}}c", {"r": cell_ref})
            if isinstance(value, str):
                cell.set("t", "inlineStr")
                inline = ET.SubElement(cell, f"{{{main_ns}}}is")
                ET.SubElement(inline, f"{{{main_ns}}}t").text = value
            else:
                ET.SubElement(cell, f"{{{main_ns}}}v").text = str(value)
        sheet_xml[f"xl/worksheets/sheet{index}.xml"] = ET.tostring(
            root, encoding="utf-8", xml_declaration=True
        )
        ET.SubElement(
            content_types,
            f"{{{content_ns}}}Override",
            {
                "PartName": f"/xl/worksheets/sheet{index}.xml",
                "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml",
            },
        )

    package_rels = ET.Element(f"{{{pkg_rel_ns}}}Relationships")
    ET.SubElement(
        package_rels,
        f"{{{pkg_rel_ns}}}Relationship",
        {
            "Id": "rId1",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
            "Target": "xl/workbook.xml",
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml", ET.tostring(content_types, encoding="utf-8")
        )
        archive.writestr("_rels/.rels", ET.tostring(package_rels, encoding="utf-8"))
        archive.writestr("xl/workbook.xml", ET.tostring(workbook, encoding="utf-8"))
        archive.writestr(
            "xl/_rels/workbook.xml.rels", ET.tostring(relationships, encoding="utf-8")
        )
        for name, content in sheet_xml.items():
            archive.writestr(name, content)


def _cell_name(column: int, row: int) -> str:
    letters = ""
    while column:
        column, remainder = divmod(column - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return f"{letters}{row}"


def _session(content: bytes, file_type: str = "xlsx") -> DataAnalysisSession:
    knowledge = _Knowledge("upload://workbook", file_type)
    files = _Files({"upload://workbook": content})
    return DataAnalysisSession(knowledge, lambda _: files, session_id="excel-turn")


def test_multisheet_xlsx_unions_by_name_and_adds_sheet_column(tmp_path: Path) -> None:
    workbook_path = tmp_path / "report.xlsx"
    _write_xlsx(
        workbook_path,
        {
            "Sales": [["region", "amount"], ["East", 100]],
            "Jo's Data": [["region", "qty"], ["West", 2]],
            "StyleOnly": [],
        },
    )
    session = _session(workbook_path.read_bytes())
    try:
        schema = session.load_document("doc-1")
        assert schema.row_count == 2
        assert [column.name for column in schema.columns] == [
            "region",
            "amount",
            "qty",
            "__sheet_name",
        ]
        rows = session.query("doc-1", "SELECT * FROM dataset ORDER BY __sheet_name")
        assert rows == [
            {
                "region": "West",
                "amount": "",
                "qty": "2",
                "__sheet_name": "Jo's Data",
            },
            {"region": "East", "amount": "100", "qty": "", "__sheet_name": "Sales"},
        ]
    finally:
        session.cleanup()


def test_xlsx_skips_title_rows_and_keeps_blank_leading_header_column(
    tmp_path: Path,
) -> None:
    workbook_path = tmp_path / "preamble.xlsx"
    _write_xlsx(
        workbook_path,
        {
            "Sheet1": [
                ["Annual sales"],
                [None, "Region", "Share"],
                ["Jan", "East", 0.5],
                ["Feb", "West", 0.5],
                [],
                ["Footer note"],
            ]
        },
    )
    session = _session(workbook_path.read_bytes())
    try:
        schema = session.load_document("doc-1")
        assert schema.row_count == 2
        assert [column.name for column in schema.columns] == [
            "C0",
            "Region",
            "Share",
            "__sheet_name",
        ]
        assert session.query("doc-1", 'SELECT "C0", Region FROM dataset') == [
            {"C0": "Jan", "Region": "East"},
            {"C0": "Feb", "Region": "West"},
        ]
    finally:
        session.cleanup()


def test_xlsx_uses_merged_banner_to_find_header(tmp_path: Path) -> None:
    workbook_path = tmp_path / "merged-banner.xlsx"
    _write_xlsx(
        workbook_path,
        {
            "Sheet1": [
                ["Quarterly report"],
                ["Region", "Product", "Units", "Revenue"],
                ["West", "Gadget", 3, 45],
            ]
        },
        {"Sheet1": ["A1:D1"]},
    )
    session = _session(workbook_path.read_bytes())
    try:
        schema = session.load_document("doc-1")
        assert schema.row_count == 1
        assert [column.name for column in schema.columns] == [
            "Region",
            "Product",
            "Units",
            "Revenue",
            "__sheet_name",
        ]
    finally:
        session.cleanup()


def test_xlsx_skips_sparse_metadata_above_wide_header(tmp_path: Path) -> None:
    workbook_path = tmp_path / "sparse-metadata.xlsx"
    _write_xlsx(
        workbook_path,
        {
            "Sheet1": [
                ["Department: Sales", None, None, "Currency: USD"],
                ["Region", "Product", "Units", "Revenue"],
                ["West", "Gadget", 3, 45],
            ]
        },
    )
    session = _session(workbook_path.read_bytes())
    try:
        schema = session.load_document("doc-1")
        assert schema.row_count == 1
        assert [column.name for column in schema.columns][:4] == [
            "Region",
            "Product",
            "Units",
            "Revenue",
        ]
    finally:
        session.cleanup()


def test_xlsx_ignores_stray_column_beyond_safe_range(tmp_path: Path) -> None:
    workbook_path = tmp_path / "stray-column.xlsx"
    _write_xlsx(
        workbook_path,
        {
            "Sheet1": [
                ["Annual report"],
                ["Region", "Product", "Revenue"],
                ["West", "Gadget", 45],
            ]
        },
        {"Sheet1": ["A1:C1"]},
        {"Sheet1": {"XFD3": "stray"}},
    )
    session = _session(workbook_path.read_bytes())
    try:
        schema = session.load_document("doc-1")
        assert schema.row_count == 1
        assert [column.name for column in schema.columns] == [
            "Region",
            "Product",
            "Revenue",
            "__sheet_name",
        ]
    finally:
        session.cleanup()


def test_header_range_keeps_late_columns_past_the_detection_sample() -> None:
    rows: list[list[object | None]] = [
        ["Annual report", None, None],
        ["Region", "Product", "Revenue"],
    ]
    rows.extend([["West", "Gadget", 45] for _ in range(34)])
    rows[34].append("late-note")

    header_index, trim_at_blank, selected_columns = _detect_excel_header_row(
        rows, ((1, 1, 3, 1),)
    )

    assert (header_index, trim_at_blank, selected_columns) == (1, True, (1, 4))


def test_header_range_falls_back_to_header_width_for_stray_xfd_cell() -> None:
    rows: list[list[object | None]] = [
        ["Annual report", None, None],
        ["Region", "Product", "Revenue"],
        ["West", "Gadget", 45] + [None] * (16_384 - 3),
    ]
    rows[2][-1] = "stray"

    header_index, trim_at_blank, selected_columns = _detect_excel_header_row(
        rows, ((1, 1, 3, 1),)
    )

    assert (header_index, trim_at_blank, selected_columns) == (1, True, (1, 3))


def test_legacy_binary_xls_fixture_is_readable() -> None:
    path = (
        Path(__file__).parents[3]
        / "internal"
        / "agent"
        / "tools"
        / "testdata"
        / "legacy.xls"
    )
    session = _session(path.read_bytes(), "xls")
    try:
        schema = session.load_document("doc-1")
        assert schema.row_count == 3
        rows = session.query(
            "doc-1",
            'SELECT "名称", "数量", "__sheet_name" FROM dataset '
            'ORDER BY "__sheet_name", "名称" NULLS FIRST',
        )
        assert rows == [
            {"名称": "", "数量": "", "__sheet_name": "库存"},
            {"名称": "梨", "数量": "12.5", "__sheet_name": "销售"},
            {"名称": "苹果", "数量": "3", "__sheet_name": "销售"},
        ]
    finally:
        session.cleanup()


def test_excel_is_exposed_through_the_model_facing_tool(tmp_path: Path) -> None:
    workbook_path = tmp_path / "tool.xlsx"
    _write_xlsx(workbook_path, {"Sheet1": [["metric", "value"], ["sales", 4]]})
    tools = DataAnalysisToolSet(_session(workbook_path.read_bytes()))
    try:
        result = tools.handlers[TOOL_DATA_ANALYSIS].execute_with_context(
            {"knowledge_id": "doc-1", "sql": "SELECT * FROM dataset"},
            ToolCallContext("call-excel", 0),
        )
        assert result.success
        assert result.data is not None
        assert result.data["rows"] == [
            {"metric": "sales", "value": "4", "__sheet_name": "Sheet1"}
        ]
    finally:
        tools.cleanup()


def test_malformed_legacy_xls_has_actionable_error() -> None:
    session = _session(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1broken", "xls")
    try:
        with pytest.raises(ValueError, match="re-save the workbook as .xlsx"):
            session.load_document("doc-1")
    finally:
        session.cleanup()


def test_rejects_workbook_with_no_data_sheets(tmp_path: Path) -> None:
    workbook_path = tmp_path / "empty.xlsx"
    _write_xlsx(workbook_path, {"Empty": []})
    session = _session(workbook_path.read_bytes())
    try:
        with pytest.raises(ValueError, match="no non-empty worksheets"):
            session.load_document("doc-1")
    finally:
        session.cleanup()

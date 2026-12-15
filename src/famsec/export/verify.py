"""Cell-by-cell Excel workbook verifier for auditing generated FAMSEC spreadsheets.

Built directly to Prof. Cukrowski's debugging specification: compares every sheet
and cell between a generated ``.xlsx`` workbook and a standard reference ``.xlsx``,
reporting exact cell coordinates (e.g. ``D29``), value discrepancies, missing
formulas, and optionally writing an annotated diff workbook highlighting mismatches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import PatternFill
from openpyxl.utils import get_column_letter
from pydantic import BaseModel, ConfigDict


class CellDiscrepancy(BaseModel):
    """Single cell mismatch between candidate and reference workbooks."""

    model_config = ConfigDict(frozen=True)

    sheet: str
    cell: str
    kind: str  # "value_mismatch", "type_mismatch", "missing_formula"
    candidate: str
    reference: str
    abs_diff: float | None = None


class WorkbookVerificationReport(BaseModel):
    """Summary of a full cell-by-cell workbook comparison."""

    model_config = ConfigDict(frozen=True)

    candidate_path: str
    reference_path: str
    tolerance: float
    missing_sheets: list[str]
    extra_sheets: list[str]
    cells_checked: int
    discrepancies: list[CellDiscrepancy]

    @property
    def passed(self) -> bool:
        return not self.missing_sheets and not self.extra_sheets and not self.discrepancies


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def verify_excel_workbooks(
    candidate_path: Path | str,
    reference_path: Path | str,
    *,
    tolerance: float = 1e-4,
    check_formulas: bool = False,
    diff_out_path: Path | str | None = None,
    max_discrepancies: int = 500,
) -> WorkbookVerificationReport:
    """Compare two Excel workbooks cell by cell across all shared sheets.

    Args:
        candidate_path: Generated ``.xlsx`` workbook to audit.
        reference_path: Standard reference ``.xlsx`` workbook (e.g. Cukrowski's sample).
        tolerance: Absolute numeric tolerance for float/int cell comparisons.
        check_formulas: If True, also flag any cell where the reference contains an
            Excel formula (``=...``) but the candidate contains a hardcoded value.
        diff_out_path: Optional output ``.xlsx`` path writing an annotated diff workbook
            highlighting mismatched cells with ``*MISMATCH*`` notes and red fill.
        max_discrepancies: Cap on recorded discrepancy rows to keep reports readable.
    """
    cand_p = Path(candidate_path)
    ref_p = Path(reference_path)

    wb_cand_val = openpyxl.load_workbook(cand_p, data_only=True)
    wb_ref_val = openpyxl.load_workbook(ref_p, data_only=True)
    wb_cand_fml = openpyxl.load_workbook(cand_p, data_only=False) if check_formulas else None
    wb_ref_fml = openpyxl.load_workbook(ref_p, data_only=False) if check_formulas else None

    try:
        ref_sheets = set(wb_ref_val.sheetnames)
        cand_sheets = set(wb_cand_val.sheetnames)
        missing_sheets = sorted(ref_sheets - cand_sheets)
        extra_sheets = sorted(cand_sheets - ref_sheets)
        shared_sheets = [s for s in wb_ref_val.sheetnames if s in cand_sheets]

        discrepancies: list[CellDiscrepancy] = []
        cells_checked = 0

        for sheet_name in shared_sheets:
            ws_ref = wb_ref_val[sheet_name]
            ws_cand = wb_cand_val[sheet_name]
            ws_ref_f = wb_ref_fml[sheet_name] if wb_ref_fml is not None else None
            ws_cand_f = wb_cand_fml[sheet_name] if wb_cand_fml is not None else None

            max_r = max(ws_ref.max_row or 0, ws_cand.max_row or 0)
            max_c = max(ws_ref.max_column or 0, ws_cand.max_column or 0)

            for r in range(1, max_r + 1):
                for c in range(1, max_c + 1):
                    v_ref = ws_ref.cell(r, c).value
                    v_cand = ws_cand.cell(r, c).value
                    f_ref = ws_ref_f.cell(r, c).value if ws_ref_f is not None else None
                    f_cand = ws_cand_f.cell(r, c).value if ws_cand_f is not None else None
                    has_formula = (isinstance(f_ref, str) and f_ref.startswith("=")) or (
                        isinstance(f_cand, str) and f_cand.startswith("=")
                    )
                    if v_ref is None and v_cand is None and not has_formula:
                        continue
                    cells_checked += 1
                    coord = f"{get_column_letter(c)}{r}"

                    if check_formulas and has_formula:
                        ref_is_fml = isinstance(f_ref, str) and f_ref.startswith("=")
                        cand_is_fml = isinstance(f_cand, str) and f_cand.startswith("=")
                        if ref_is_fml and not cand_is_fml:
                            if len(discrepancies) < max_discrepancies:
                                discrepancies.append(
                                    CellDiscrepancy(
                                        sheet=sheet_name,
                                        cell=coord,
                                        kind="missing_formula",
                                        candidate=repr(f_cand),
                                        reference=str(f_ref),
                                    )
                                )
                        elif (
                            ref_is_fml
                            and cand_is_fml
                            and str(f_cand).strip() != str(f_ref).strip()
                            and len(discrepancies) < max_discrepancies
                        ):
                            discrepancies.append(
                                CellDiscrepancy(
                                    sheet=sheet_name,
                                    cell=coord,
                                    kind="formula_mismatch",
                                    candidate=str(f_cand),
                                    reference=str(f_ref),
                                )
                            )

                    if v_ref is None and v_cand is None:
                        continue

                    if _is_number(v_ref) and _is_number(v_cand):
                        diff = abs(float(v_cand) - float(v_ref))
                        if diff > tolerance and len(discrepancies) < max_discrepancies:
                            discrepancies.append(
                                CellDiscrepancy(
                                    sheet=sheet_name,
                                    cell=coord,
                                    kind="value_mismatch",
                                    candidate=f"{float(v_cand):.6f}",
                                    reference=f"{float(v_ref):.6f}",
                                    abs_diff=diff,
                                )
                            )
                    elif isinstance(v_ref, str) and isinstance(v_cand, str):
                        if (
                            v_ref.strip() != v_cand.strip()
                            and len(discrepancies) < max_discrepancies
                        ):
                            discrepancies.append(
                                CellDiscrepancy(
                                    sheet=sheet_name,
                                    cell=coord,
                                    kind="value_mismatch",
                                    candidate=v_cand.strip(),
                                    reference=v_ref.strip(),
                                )
                            )
                    elif v_ref != v_cand and len(discrepancies) < max_discrepancies:
                        discrepancies.append(
                            CellDiscrepancy(
                                sheet=sheet_name,
                                cell=coord,
                                kind="type_mismatch",
                                candidate=repr(v_cand),
                                reference=repr(v_ref),
                            )
                        )

        if diff_out_path is not None:
            _write_diff_workbook(cand_p, discrepancies, Path(diff_out_path))

        return WorkbookVerificationReport(
            candidate_path=str(cand_p),
            reference_path=str(ref_p),
            tolerance=tolerance,
            missing_sheets=missing_sheets,
            extra_sheets=extra_sheets,
            cells_checked=cells_checked,
            discrepancies=discrepancies,
        )
    finally:
        wb_cand_val.close()
        wb_ref_val.close()
        if wb_cand_fml is not None:
            wb_cand_fml.close()
        if wb_ref_fml is not None:
            wb_ref_fml.close()


def _write_diff_workbook(
    candidate_path: Path,
    discrepancies: list[CellDiscrepancy],
    out_path: Path,
) -> None:
    """Save a copy of candidate with mismatched cells highlighted in red + summary sheet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.load_workbook(candidate_path)
    red_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    try:
        for disc in discrepancies:
            if disc.sheet in wb.sheetnames:
                ws = wb[disc.sheet]
                cell = ws[disc.cell]
                cell.fill = red_fill
        ws_sum = wb.create_sheet(title="DIFF_REPORT", index=0)
        ws_sum.append(["Sheet", "Cell", "Kind", "Candidate", "Reference", "AbsDiff"])
        for disc in discrepancies:
            ws_sum.append(
                [
                    disc.sheet,
                    disc.cell,
                    disc.kind,
                    disc.candidate,
                    disc.reference,
                    disc.abs_diff,
                ]
            )
        wb.save(out_path)
    finally:
        wb.close()

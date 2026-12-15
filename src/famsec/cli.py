"""Command-line interface for FAMSEC (``famsec analyze``, ``scan``, ``validate``)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import click
import matplotlib

from famsec.core.engine import FAMSECEngine, RequestedMode
from famsec.core.scanner import FAMSECScanner
from famsec.export.formula_workbook import (
    WorkbookMode,
    generate_formula_workbook,
    generate_higher_order_fragment_workbook,
)
from famsec.export.tables import (
    export_fragment_result,
    export_scan_result,
    format_fragment_markdown,
    format_scan_markdown,
)
from famsec.export.verify import verify_excel_workbooks
from famsec.export.workbook import export_famsec_workbook
from famsec.io.base import load_molecule
from famsec.models import FAMSECError
from famsec.units import EnergyUnit

# Ensure headless plotting works cleanly in CLI invocations
matplotlib.use("Agg")


def _parse_fragment_arg(raw: str) -> list[int | str]:
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise click.BadParameter("Fragment specification cannot be empty.")
    out: list[int | str] = []
    for tok in tokens:
        if tok.isdigit():
            out.append(int(tok))
        else:
            out.append(tok)
    return out


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="famsec")
def main() -> None:
    """FAMSEC: Fragment Attributed Molecular System Energy Change (IQA/QCT)."""


@main.command()
@click.argument("ref_path", type=click.Path(exists=True, path_type=Path))
@click.argument("fin_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-f",
    "--fragment",
    required=True,
    help="Comma-separated atom labels or 0-based indices defining fragment G (e.g. N7,H11).",
)
@click.option(
    "--mode",
    type=click.Choice(["auto", "full", "fast_eq11", "fast_eq12"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Calculation mode.",
)
@click.option(
    "--unit",
    type=click.Choice(["kcal/mol", "kJ/mol", "hartree"], case_sensitive=False),
    default="kcal/mol",
    show_default=True,
    help="Reporting energy unit.",
)
@click.option(
    "--swap",
    is_flag=True,
    default=False,
    help="Analyze the reverse transition (fin -> ref) for bi-directional checking.",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional output table path (.csv, .json, .md, .xlsx).",
)
@click.option(
    "--plot",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional output figure path for loc- vs mol-FAMSEC bar chart.",
)
def analyze(
    ref_path: Path,
    fin_path: Path,
    fragment: str,
    mode: str,
    unit: str,
    swap: bool,
    output: Path | None,
    plot: Path | None,
) -> None:
    """Analyze a specific n-atom fragment G for the transition REF_PATH -> FIN_PATH."""
    try:
        ref_mol = load_molecule(ref_path)
        fin_mol = load_molecule(fin_path)
        engine = FAMSECEngine(ref_mol, fin_mol)
        if swap:
            engine = engine.swap()

        frag_spec = _parse_fragment_arg(fragment)
        req_mode: RequestedMode = mode.lower()  # type: ignore[assignment]
        res = engine.analyze_fragment(frag_spec, mode=req_mode, unit=EnergyUnit.parse(unit))

        click.echo(format_fragment_markdown(res))
        if output is not None:
            saved = export_fragment_result(res, output)
            click.echo(f"Saved table to {saved}")
        if plot is not None:
            import matplotlib.pyplot as plt

            from famsec.viz.plots import plot_famsec_bars

            fig = plot_famsec_bars([res], save_path=plot)
            plt.close(fig)
            click.echo(f"Saved plot to {plot}")
    except (FAMSECError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command()
@click.argument("ref_path", type=click.Path(exists=True, path_type=Path))
@click.argument("fin_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--size",
    type=int,
    default=2,
    show_default=True,
    help="Number of atoms per fragment (2 = all pairs, 3 = all triples, etc.).",
)
@click.option(
    "--top",
    type=int,
    default=10,
    show_default=True,
    help="Number of top stabilizing/destabilizing fragments to display.",
)
@click.option(
    "--by",
    type=click.Choice(["mol_famsec", "loc_famsec", "delta_e_int_intra"], case_sensitive=False),
    default="mol_famsec",
    show_default=True,
    help="Ranking metric.",
)
@click.option(
    "--unit",
    type=click.Choice(["kcal/mol", "kJ/mol", "hartree"], case_sensitive=False),
    default="kcal/mol",
    show_default=True,
    help="Reporting energy unit.",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional output table path (.csv, .json, .md, .xlsx).",
)
@click.option(
    "--plot",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional bar chart output path.",
)
@click.option(
    "--heatmap",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional pairwise ΔE_int heatmap output path.",
)
def scan(
    ref_path: Path,
    fin_path: Path,
    size: int,
    top: int,
    by: str,
    unit: str,
    output: Path | None,
    plot: Path | None,
    heatmap: Path | None,
) -> None:
    """Run an exhaustive combinatorial FAMSEC scan over all unique n-atom fragments."""
    try:
        ref_mol = load_molecule(ref_path)
        fin_mol = load_molecule(fin_path)
        engine = FAMSECEngine(ref_mol, fin_mol)
        scanner = FAMSECScanner(engine)

        target_unit = EnergyUnit.parse(unit)
        result = scanner.scan_combinations(size, unit=target_unit)
        click.echo(format_scan_markdown(result, top_k=top, by=by.lower()))  # type: ignore[arg-type]

        if output is not None:
            saved = export_scan_result(result, output)
            click.echo(f"Saved scan table to {saved}")
        if plot is not None or heatmap is not None:
            import matplotlib.pyplot as plt

            from famsec.viz.plots import plot_delta_e_int_heatmap, plot_famsec_bars

            if plot is not None:
                fig = plot_famsec_bars(result, top_k=top, save_path=plot)
                plt.close(fig)
                click.echo(f"Saved bar chart to {plot}")
            if heatmap is not None:
                fig = plot_delta_e_int_heatmap(engine, unit=target_unit, save_path=heatmap)
                plt.close(fig)
                click.echo(f"Saved heatmap to {heatmap}")
    except (FAMSECError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command()
@click.argument("ref_path", type=click.Path(exists=True, path_type=Path))
@click.argument("fin_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--strict-labels/--no-strict-labels",
    default=True,
    show_default=True,
    help="Require identical atom labels (not just elements) at every index.",
)
@click.option(
    "--unit",
    type=click.Choice(["kcal/mol", "kJ/mol", "hartree"], case_sensitive=False),
    default="kcal/mol",
    show_default=True,
    help="Reporting energy unit.",
)
def validate(
    ref_path: Path,
    fin_path: Path,
    strict_labels: bool,
    unit: str,
) -> None:
    """Validate alignment, matrix completeness, and IQA energy conservation for two states."""
    try:
        ref_mol = load_molecule(ref_path)
        fin_mol = load_molecule(fin_path)
        engine = FAMSECEngine(ref_mol, fin_mol, strict_labels=strict_labels)
        target_unit = EnergyUnit.parse(unit)

        click.echo(f"Alignment: OK ({engine.n_atoms} atoms)")
        full_status = "YES" if engine.has_full_matrices else "NO (Fast Mode)"
        click.echo(f"Full E_int matrices: {full_status}")
        click.echo(f"Full V_cl/V_xc matrices: {'YES' if engine.has_full_components else 'NO'}")
        try:
            d_iqa = engine.delta_e_iqa(unit=target_unit)
            click.echo(f"ΔE_IQA (total molecule): {d_iqa:+.4f} {target_unit.value}")
        except FAMSECError as exc:
            click.echo(f"ΔE_IQA: unavailable ({exc})")

        if engine.alignment_warnings:
            click.echo("Warnings:")
            for w in engine.alignment_warnings:
                click.echo(f"  - {w}")
    except (FAMSECError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command()
@click.argument("ref", type=click.Path(exists=True, path_type=Path))
@click.argument("fin", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(path_type=Path),
    help="Output Excel workbook path (.xlsx).",
)
@click.option(
    "--unit",
    default="kcal/mol",
    show_default=True,
    help="Reporting unit: kcal/mol, kJ/mol, or hartree.",
)
@click.option(
    "--xc-cutoff",
    default=80.0,
    show_default=True,
    type=float,
    help="|V_xc| threshold (kcal/mol) separating covalent vs. non-covalent pairs.",
)
@click.option(
    "--triples/--no-triples",
    default=None,
    help="Include 3-atom fragments sheet (default: auto for N <= 25).",
)
def report(
    ref: Path,
    fin: Path,
    output: Path,
    unit: str,
    xc_cutoff: float,
    triples: bool | None,
) -> None:
    """Export a full multi-sheet FAMSEC Excel report (Summary, Atoms, Pairs, Triples, XC)."""
    try:
        ref_mol = load_molecule(ref)
        fin_mol = load_molecule(fin)
        engine = FAMSECEngine(ref_mol, fin_mol)
        saved = export_famsec_workbook(
            engine,
            output,
            unit=EnergyUnit.parse(unit),
            xc_threshold_kcal=xc_cutoff,
            include_triples=triples,
        )
        click.echo(f"Saved multi-sheet FAMSEC workbook to {saved}")
    except (FAMSECError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("verify-xlsx")
@click.argument("candidate", type=click.Path(exists=True, path_type=Path))
@click.argument("reference", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--tol",
    default=1e-4,
    show_default=True,
    type=float,
    help="Absolute numeric tolerance for cell value comparison.",
)
@click.option(
    "--check-formulas",
    is_flag=True,
    help="Also flag cells where reference has an Excel formula but candidate is hardcoded.",
)
@click.option(
    "--diff-out",
    type=click.Path(path_type=Path),
    help="Optional path to save an annotated diff .xlsx highlighting mismatched cells.",
)
def verify_xlsx(
    candidate: Path,
    reference: Path,
    tol: float,
    check_formulas: bool,
    diff_out: Path | None,
) -> None:
    """Compare a generated FAMSEC Excel workbook cell by cell against a reference."""
    rep = verify_excel_workbooks(
        candidate,
        reference,
        tolerance=tol,
        check_formulas=check_formulas,
        diff_out_path=diff_out,
    )
    click.echo(
        f"Checked {rep.cells_checked} cells | Discrepancies: {len(rep.discrepancies)} "
        f"| Missing sheets: {rep.missing_sheets}"
    )
    for disc in rep.discrepancies[:25]:
        click.echo(
            f"  * {disc.sheet}!{disc.cell} [{disc.kind}]: "
            f"got {disc.candidate} vs expected {disc.reference}"
        )
    if not rep.passed:
        raise click.ClickException(
            f"Workbook verification failed with {len(rep.discrepancies)} discrepancy(ies)."
        )
    click.echo("PASS: Workbooks match within tolerance.")


@main.command("excel")
@click.argument("mms", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--ref",
    "refs",
    multiple=True,
    required=True,
    help="Reference .sum/.json path, optionally with repeat count like 'H2O.sum:6'.",
)
@click.option(
    "--mode",
    type=click.Choice(["classic", "rep", "full"], case_sensitive=False),
    default="full",
    show_default=True,
    help="Workbook mode: classic, rep, or full (both).",
)
@click.option(
    "--xc-cutoff",
    default=80.0,
    show_default=True,
    type=float,
    help="|V_xc| covalent bond cutoff in kcal/mol.",
)
@click.option(
    "--custom-fragment",
    "custom_fragments",
    multiple=True,
    help="Optional custom fragment(s) like 'O1,H2,C6' to include on a Custom Fragments sheet.",
)
@click.option(
    "--extra-k",
    type=int,
    default=None,
    help="Optional higher-order fragment size (4, 5, or 6) saved as a separate .xlsx file.",
)
@click.option(
    "--ref-image",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional molecular graph PNG/JPG for RMS embedded at C3.",
)
@click.option(
    "--mms-image",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional molecular graph PNG/JPG for MMS embedded at G3.",
)
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(path_type=Path),
    help="Output .xlsx path.",
)
def excel_cmd(
    mms: Path,
    refs: tuple[str, ...],
    mode: str,
    xc_cutoff: float,
    custom_fragments: tuple[str, ...],
    extra_k: int | None,
    ref_image: Path | None,
    mms_image: Path | None,
    output: Path,
) -> None:
    """Generate a live-formula FAMSEC Excel workbook (Classic, REP, or Full)."""
    try:
        mms_mol = load_molecule(mms)
        ref_entries = []
        for spec in refs:
            if ":" in spec and spec.rsplit(":", 1)[1].isdigit():
                p_str, cnt_str = spec.rsplit(":", 1)
                ref_entries.append((load_molecule(Path(p_str)), int(cnt_str)))
            else:
                ref_entries.append((load_molecule(Path(spec)), 1))

        parsed_custom = [
            [tok.strip() for tok in f_str.split(",") if tok.strip()]
            for f_str in custom_fragments
        ] or None

        saved = generate_formula_workbook(
            ref_entries,
            mms_mol,
            output,
            mode=cast(WorkbookMode, mode.lower()),
            xc_threshold_kcal=xc_cutoff,
            rms_image=ref_image,
            mms_image=mms_image,
            custom_fragments=parsed_custom,
        )
        click.echo(f"Generated live-formula {mode.upper()} workbook at {saved}")

        if extra_k is not None:
            k_out = output.with_name(f"{output.stem}_{extra_k}-atom{output.suffix}")
            saved_k = generate_higher_order_fragment_workbook(
                ref_entries,
                mms_mol,
                extra_k,
                k_out,
                xc_threshold_kcal=xc_cutoff,
            )
            click.echo(f"Generated separate {extra_k}-atom workbook at {saved_k}")
    except (FAMSECError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

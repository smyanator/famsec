"""Publication-ready Matplotlib figures for FAMSEC analysis.

Journal-figure conventions (applied consistently across all plots):
- Fixed color mapping:
    * Stabilizing (``Δ < 0``): ``#1F5A99`` (deep steel blue)
    * Destabilizing (``Δ > 0``): ``#D95F02`` (ColorBrewer Dark2 burnt orange)
    * Local vs. molecular-wide: lighter tint / hatched vs. solid fill
- Clean boxed axes with inward ticks, no background gridlines, and legends placed
  above the axes so they never overlap data.
- Automatic tick thinning on large ``N x N`` heatmaps (e.g. N = 60 or N = 100) so
  axis labels remain legible at any molecular size.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from famsec.core.engine import FAMSECEngine
from famsec.core.interactions import InteractionClassificationReport
from famsec.core.profile import ProfileResult
from famsec.models import FragmentResult, MissingInteractionDataError, ScanResult
from famsec.units import EnergyUnit, from_hartree

# Project-wide fixed color mapping
STABILIZING_BLUE = "#1F5A99"
STABILIZING_BLUE_LIGHT = "#7FB0D9"
DESTABILIZING_ORANGE = "#D95F02"
DESTABILIZING_ORANGE_LIGHT = "#F2A96E"
NEUTRAL_GREY = "#4D4D4D"

# Pathway component palette (ColorBrewer Dark2 subset)
_PATHWAY_COLORS = {
    "mol": STABILIZING_BLUE,
    "loc": DESTABILIZING_ORANGE,
    "self": "#7570B3",
    "intra": "#1B9E77",
    "inter": "#666666",
}

_DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "famsec_diverging",
    [STABILIZING_BLUE, "#FFFFFF", DESTABILIZING_ORANGE],
)


def _apply_journal_axes(ax: plt.Axes) -> None:
    """Apply clean journal-style boxed axes with inward ticks and no gridlines."""
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.9)
    ax.tick_params(
        direction="in",
        top=True,
        right=True,
        length=4.0,
        width=0.8,
        colors="#222222",
        labelsize=10.5,
    )


def _plot_single_fragment_decomposition(
    res: FragmentResult,
    *,
    title: str | None = None,
) -> Figure:
    """Render a clean 5-term FAMSEC decomposition chart for a single fragment G."""
    frag_str = ", ".join(res.fragment_labels)
    u = res.unit.value

    term_labels = [
        r"$\Delta E_{\mathrm{self}}(G)$",
        r"$\Delta E_{\mathrm{int}}(G)$",
        r"$\mathrm{loc\text{-}FAMSEC}(G)$",
        r"$\Delta E_{\mathrm{int}}(G,H)$",
        r"$\mathrm{mol\text{-}FAMSEC}(G)$",
    ]
    values = [
        res.delta_e_self,
        res.delta_e_int_intra,
        res.loc_famsec,
        res.delta_e_int_inter,
        res.mol_famsec,
    ]
    is_summary = [False, False, True, False, True]

    y = np.arange(len(term_labels), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7.6, 3.9), constrained_layout=True)

    colors = []
    edges = []
    linewidths = []
    for val, summary in zip(values, is_summary, strict=True):
        if summary:
            colors.append(STABILIZING_BLUE if val < 0 else DESTABILIZING_ORANGE)
            edges.append("#1A1A1A")
            linewidths.append(1.0)
        else:
            colors.append(STABILIZING_BLUE_LIGHT if val < 0 else DESTABILIZING_ORANGE_LIGHT)
            edges.append("#444444")
            linewidths.append(0.75)

    for yi, val, col, ec, lw in zip(y, values, colors, edges, linewidths, strict=True):
        ax.barh(yi, val, height=0.58, color=col, edgecolor=ec, linewidth=lw, zorder=2)

    ax.axvline(0.0, color="#555555", linewidth=0.9, linestyle="--", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(term_labels, fontsize=10.5)
    ax.invert_yaxis()

    max_abs = max((abs(v) for v in values), default=1.0)
    pad = max_abs * 0.14 if max_abs > 0.0 else 1.0
    lo = min(0.0, min(values)) - pad
    hi = max(0.0, max(values)) + pad
    ax.set_xlim(lo, hi)

    ax.set_xlabel(f"Energy change ({u})", fontsize=11)
    fig.suptitle(
        title or f"FAMSEC decomposition: G = {{{frag_str}}} ({res.ref_name} → {res.fin_name})",
        fontsize=11.5,
    )
    _apply_journal_axes(ax)

    handles = [
        Patch(facecolor=STABILIZING_BLUE, edgecolor="#1A1A1A", label="Stabilizing (Δ < 0)"),
        Patch(facecolor=DESTABILIZING_ORANGE, edgecolor="#1A1A1A", label="Destabilizing (Δ > 0)"),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=9.5,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )
    return fig


def plot_famsec_bars(
    data: Sequence[FragmentResult] | ScanResult,
    *,
    top_k: int = 10,
    save_path: Path | str | None = None,
    title: str | None = None,
    dpi: int = 300,
) -> Figure:
    """Create a publication-ready diverging bar chart for FAMSEC results.

    When passed a single ``FragmentResult``, plots its full 5-term decomposition
    (``ΔE_self``, ``ΔE_int(G)``, ``loc-FAMSEC``, ``ΔE_int(G,H)``, ``mol-FAMSEC``).
    When passed multiple ``FragmentResult`` objects or a ``ScanResult``, compares
    ``loc-FAMSEC`` and ``mol-FAMSEC`` across the selected fragments.
    """
    if not isinstance(data, ScanResult) and len(data) == 1:
        fig = _plot_single_fragment_decomposition(data[0], title=title)
        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=dpi, bbox_inches="tight")
        return fig

    labels: list[str] = []
    loc_vals: list[float] = []
    mol_vals: list[float] = []
    unit_str = EnergyUnit.KCAL_MOL.value
    default_title = "FAMSEC decomposition"

    if isinstance(data, ScanResult):
        unit_str = data.unit.value
        default_title = (
            f"Top {min(top_k, data.n_fragments)} fragments (k = {data.fragment_size}): "
            f"{data.ref_name} → {data.fin_name}"
        )
        half = max(1, top_k // 2)
        chosen = list(data.top_stabilizing(half, by="mol_famsec"))
        seen = {r.fragment_indices for r in chosen}
        for rec in data.top_destabilizing(top_k - len(chosen), by="mol_famsec"):
            if rec.fragment_indices not in seen:
                chosen.append(rec)
                seen.add(rec.fragment_indices)
        chosen.sort(key=lambda r: r.mol_famsec)
        for rec in chosen:
            labels.append("-".join(rec.fragment_labels))
            loc_vals.append(rec.loc_famsec)
            mol_vals.append(rec.mol_famsec)
    else:
        if not data:
            raise ValueError("Cannot plot empty sequence of FragmentResult objects.")
        unit_str = data[0].unit.value
        default_title = f"FAMSEC comparison: {data[0].ref_name} → {data[0].fin_name}"
        for res in data:
            labels.append("-".join(res.fragment_labels))
            loc_vals.append(res.loc_famsec)
            mol_vals.append(res.mol_famsec)

    n = len(labels)
    y = np.arange(n, dtype=np.float64)
    bar_h = 0.36

    fig_height = max(3.8, min(11.0, 0.48 * n + 1.8))
    fig, ax = plt.subplots(figsize=(8.0, fig_height), constrained_layout=True)

    loc_colors = [
        STABILIZING_BLUE_LIGHT if v < 0 else DESTABILIZING_ORANGE_LIGHT for v in loc_vals
    ]
    mol_colors = [STABILIZING_BLUE if v < 0 else DESTABILIZING_ORANGE for v in mol_vals]

    ax.barh(
        y + bar_h / 2,
        loc_vals,
        height=bar_h,
        color=loc_colors,
        edgecolor="#444444",
        linewidth=0.6,
        zorder=2,
    )
    ax.barh(
        y - bar_h / 2,
        mol_vals,
        height=bar_h,
        color=mol_colors,
        edgecolor="#1A1A1A",
        linewidth=0.8,
        zorder=2,
    )

    ax.axvline(0.0, color="#555555", linewidth=0.9, linestyle="--", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5 if n <= 20 else 8.0)
    ax.invert_yaxis()
    ax.set_xlabel(f"Energy change ({unit_str})", fontsize=11)
    ax.set_title(title or default_title, fontsize=11.5, pad=28)
    _apply_journal_axes(ax)

    legend_handles = [
        Patch(facecolor=STABILIZING_BLUE, edgecolor="#1A1A1A", label="mol-FAMSEC (< 0)"),
        Patch(facecolor=DESTABILIZING_ORANGE, edgecolor="#1A1A1A", label="mol-FAMSEC (> 0)"),
        Patch(facecolor=STABILIZING_BLUE_LIGHT, edgecolor="#444444", label="loc-FAMSEC (< 0)"),
        Patch(facecolor=DESTABILIZING_ORANGE_LIGHT, edgecolor="#444444", label="loc-FAMSEC (> 0)"),
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        fontsize=9.0,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def plot_delta_e_int_heatmap(
    engine: FAMSECEngine,
    *,
    unit: EnergyUnit | str = EnergyUnit.KCAL_MOL,
    save_path: Path | str | None = None,
    title: str | None = None,
    annotate: bool | None = None,
    clip_percentile: float | None = None,
    dpi: int = 300,
) -> Figure:
    """Create a symmetric diverging heatmap of pairwise ``ΔE_int(A, B)``.

    Automatically adapts tick density and font sizes for large molecules (N = 60–100+)
    so labels remain clean and legible.

    Args:
        engine: ``FAMSECEngine`` with full pairwise ``E_int`` matrices.
        unit: Reporting energy unit (default ``"kcal/mol"``).
        save_path: Optional file path to save the figure.
        title: Optional custom title.
        annotate: Whether to annotate cells (defaults to True only when ``N <= 14``).
        clip_percentile: Optional upper percentile (e.g. ``98.0``) for robust color
            scaling on large systems dominated by a single strong contact.
        dpi: Output DPI when saving raster formats.
    """
    if not engine.has_full_matrices or engine.delta_e_int_matrix is None:
        raise MissingInteractionDataError(
            "Pairwise ΔE_int heatmap requires full (N, N) E_int matrices."
        )

    target_unit = EnergyUnit.parse(unit)
    mat = from_hartree(engine.delta_e_int_matrix, target_unit)
    labels = engine.ref.labels
    n = len(labels)

    off_diag = np.abs(mat[~np.eye(n, dtype=bool)])
    if clip_percentile is not None and off_diag.size > 0:
        vmax = float(np.percentile(off_diag, clip_percentile))
    else:
        vmax = float(np.max(np.abs(mat)))
    if vmax <= 0.0:
        vmax = 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    side = max(5.2, min(9.0, 0.35 * n + 2.5))
    fig, ax = plt.subplots(figsize=(side + 1.0, side), layout="compressed")

    im = ax.imshow(mat, cmap=_DIVERGING_CMAP, norm=norm, aspect="equal", interpolation="nearest")
    is_clipped = clip_percentile is not None and off_diag.size > 0
    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.044,
        pad=0.03,
        extend="both" if is_clipped else "neither",
    )
    clip_suffix = f" [clipped {clip_percentile:g}%]" if is_clipped else ""
    cbar.set_label(
        f"$\\Delta E_{{\\mathrm{{int}}}}(A, B)$ ({target_unit.value}){clip_suffix}",
        fontsize=10.5,
    )
    cbar.ax.tick_params(direction="in", labelsize=9.5)

    # Adaptive tick stride so 60-atom and 100-atom heatmaps never overlap labels
    if n <= 25:
        stride, tick_fs = 1, 9.0
    elif n <= 50:
        stride, tick_fs = 2, 8.0
    else:
        stride, tick_fs = max(3, n // 20), 8.0

    tick_pos = np.arange(0, n, stride)
    tick_lbls = [labels[i] for i in tick_pos]
    ax.set_xticks(tick_pos)
    ax.set_yticks(tick_pos)
    ax.set_xticklabels(tick_lbls, rotation=45, ha="right", fontsize=tick_fs)
    ax.set_yticklabels(tick_lbls, fontsize=tick_fs)

    default_hm_title = (
        f"Pairwise $\\Delta E_{{\\mathrm{{int}}}}(A,B)$: {engine.ref.name} → {engine.fin.name}"
    )
    ax.set_title(title or default_hm_title, fontsize=11.5, pad=10)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.9)
    ax.tick_params(direction="out", length=3.0, width=0.7, colors="#222222")

    show_ann = (n <= 14) if annotate is None else annotate
    ann_fmt = ".3f" if target_unit == EnergyUnit.HARTREE else ".1f"
    if show_ann:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                val = mat[i, j]
                txt_color = "white" if abs(val) > 0.55 * vmax else "#1A1A1A"
                ax.text(
                    j,
                    i,
                    f"{val:{ann_fmt}}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=7.5,
                )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def plot_pathway_profile(
    profile: ProfileResult,
    *,
    cumulative: bool = True,
    save_path: Path | str | None = None,
    title: str | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot a multi-state FAMSEC energy profile (foundation for REP-FAMSEC)."""
    frag_str = "-".join(profile.fragment_labels)
    unit_str = profile.unit.value

    if cumulative:
        x_labels = list(profile.state_names)
        mol_y = [0.0] + [pt.cumulative_result.mol_famsec for pt in profile.steps]
        loc_y = [0.0] + [pt.cumulative_result.loc_famsec for pt in profile.steps]
        self_y = [0.0] + [pt.cumulative_result.delta_e_self for pt in profile.steps]
        intra_y = [0.0] + [pt.cumulative_result.delta_e_int_intra for pt in profile.steps]
        inter_y = [0.0] + [pt.cumulative_result.delta_e_int_inter for pt in profile.steps]
        default_title = f"Cumulative FAMSEC pathway: G = {{{frag_str}}}"
    else:
        x_labels = [f"{pt.ref_name} → {pt.fin_name}" for pt in profile.steps]
        mol_y = [pt.step_result.mol_famsec for pt in profile.steps]
        loc_y = [pt.step_result.loc_famsec for pt in profile.steps]
        self_y = [pt.step_result.delta_e_self for pt in profile.steps]
        intra_y = [pt.step_result.delta_e_int_intra for pt in profile.steps]
        inter_y = [pt.step_result.delta_e_int_inter for pt in profile.steps]
        default_title = f"Stepwise FAMSEC pathway: G = {{{frag_str}}}"

    x = np.arange(len(x_labels), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7.8, 4.4), constrained_layout=True)

    ax.axhline(0.0, color="#666666", linewidth=0.85, linestyle="--", zorder=1)
    ax.plot(
        x, mol_y, marker="o", linewidth=2.2, color=_PATHWAY_COLORS["mol"], label="mol-FAMSEC(G)"
    )
    ax.plot(
        x, loc_y, marker="s", linewidth=1.8, color=_PATHWAY_COLORS["loc"], label="loc-FAMSEC(G)"
    )
    ax.plot(
        x,
        self_y,
        marker="^",
        linewidth=1.3,
        linestyle="--",
        color=_PATHWAY_COLORS["self"],
        label=r"$\Delta E_{\mathrm{self}}(G)$",
    )
    ax.plot(
        x,
        intra_y,
        marker="v",
        linewidth=1.3,
        linestyle="--",
        color=_PATHWAY_COLORS["intra"],
        label=r"$\Delta E_{\mathrm{int}}(G)$",
    )
    ax.plot(
        x,
        inter_y,
        marker="D",
        linewidth=1.3,
        linestyle=":",
        color=_PATHWAY_COLORS["inter"],
        label=r"$\Delta E_{\mathrm{int}}(G,H)$",
    )

    ax.set_xticks(x)
    if cumulative:
        ax.set_xticklabels(x_labels, fontsize=10.0)
        ax.set_xlabel("Reaction coordinate state", fontsize=10.5)
    else:
        ax.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=9.5)
        ax.set_xlabel("Transition step", fontsize=10.5)
    ax.set_ylabel(f"Energy change ({unit_str})", fontsize=11)
    fig.suptitle(title or default_title, fontsize=11.5)
    _apply_journal_axes(ax)
    ax.legend(
        frameon=False,
        fontsize=9.0,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def plot_xc_classification_summary(
    report: InteractionClassificationReport,
    *,
    save_path: Path | str | None = None,
    title: str | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot combined ΔE_int, ΔV_cl, and ΔV_xc for covalent vs. non-covalent pairs.

    Follows the project journal-figure style: boxed axes, inward ticks, no gridlines,
    and a top-mounted legend.
    """
    u = report.unit.value
    cov = report.covalent_totals
    nc = report.non_covalent_totals

    categories = [
        f"Covalent\n(n = {cov.count})",
        f"Non-covalent\n(n = {nc.count})",
    ]
    de_vals = [cov.delta_e_int, nc.delta_e_int]
    vcl_vals = [cov.delta_v_cl, nc.delta_v_cl]
    vxc_vals = [cov.delta_v_xc, nc.delta_v_xc]

    x = np.arange(len(categories), dtype=np.float64)
    w = 0.24

    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    ax.axhline(0.0, color="#555555", linewidth=0.9, linestyle="--", zorder=1)

    ax.bar(
        x - w,
        de_vals,
        width=w,
        color="#2B2B2B",
        edgecolor="#1A1A1A",
        linewidth=0.8,
        label=r"$\Delta E_{\mathrm{int}}$",
        zorder=2,
    )
    ax.bar(
        x,
        vcl_vals,
        width=w,
        color="#56B4E9",
        edgecolor="#1A1A1A",
        linewidth=0.8,
        label=r"$\Delta V_{\mathrm{cl}}$",
        zorder=2,
    )
    ax.bar(
        x + w,
        vxc_vals,
        width=w,
        color="#009E73",
        edgecolor="#1A1A1A",
        linewidth=0.8,
        label=r"$\Delta V_{\mathrm{xc}}$",
        zorder=2,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10.5)
    ax.set_ylabel(f"Combined energy change ({u})", fontsize=11)
    default_t = (
        f"Covalent vs. non-covalent ($|V_{{\\mathrm{{xc}}}}| \\geq$ "
        f"{report.xc_threshold_kcal:.0f} kcal/mol): "
        f"{report.ref_name} → {report.fin_name}"
    )
    fig.suptitle(title or default_t, fontsize=11.0)
    _apply_journal_axes(ax)
    ax.legend(
        frameon=False,
        fontsize=9.5,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def plot_atom_friendliness(
    engine: FAMSECEngine,
    *,
    unit: EnergyUnit | str = EnergyUnit.KCAL_MOL,
    max_atoms: int = 24,
    save_path: Path | str | None = None,
    title: str | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot single-atom environment friendliness ``ΔE_int(A, R)`` across the molecule.

    For large molecules (``N > max_atoms``), displays the ``max_atoms // 2`` most
    stabilized and ``max_atoms // 2`` most destabilized atoms so labels stay readable.
    """
    target_unit = EnergyUnit.parse(unit)
    friend_map = engine.single_atom_friendliness(unit=target_unit)
    items = sorted(friend_map.items(), key=lambda kv: kv[1])

    total_atoms = len(items)
    truncated = total_atoms > max_atoms
    if truncated:
        half = max(1, max_atoms // 2)
        items = items[:half] + items[-(max_atoms - half) :]

    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    y = np.arange(len(labels), dtype=np.float64)

    fig_h = max(3.8, min(10.5, 0.36 * len(labels) + 1.8))
    fig, ax = plt.subplots(figsize=(7.8, fig_h), constrained_layout=True)

    colors = [STABILIZING_BLUE if v < 0 else DESTABILIZING_ORANGE for v in vals]
    ax.barh(y, vals, height=0.62, color=colors, edgecolor="#1A1A1A", linewidth=0.7, zorder=2)
    ax.axvline(0.0, color="#555555", linewidth=0.9, linestyle="--", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5 if len(labels) <= 20 else 8.5)
    ax.invert_yaxis()
    ax.set_xlabel(f"$\\Delta E_{{\\mathrm{{int}}}}(A, R)$ ({target_unit.value})", fontsize=11)
    trunc_note = f" ({len(labels)} of {total_atoms} atoms shown)" if truncated else ""
    default_t = (
        f"Single-atom environment friendliness: {engine.ref.name} → {engine.fin.name}{trunc_note}"
    )
    fig.suptitle(title or default_t, fontsize=11.0)
    _apply_journal_axes(ax)

    handles = [
        Patch(facecolor=STABILIZING_BLUE, edgecolor="#1A1A1A", label="Friendlier (Δ < 0)"),
        Patch(facecolor=DESTABILIZING_ORANGE, edgecolor="#1A1A1A", label="Less friendly (Δ > 0)"),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=9.5,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig

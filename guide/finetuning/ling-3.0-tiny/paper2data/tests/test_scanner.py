"""Unit tests for Paper2Data standalone LaTeX numeric candidate scanner."""

import pytest

from paper2data.scanner import (
    annotate_table_with_candidates,
    group_candidates,
    scan_latex_numeric_candidates,
)


def test_excludes_layout_params_and_keeps_cell_values():
    tex = r"""
\begin{table}[t]
\centering
\caption{Results on 10 benchmarks with 5 seeds.}
\begin{tabular}{@{}lcc@{}}
\toprule
Model & \multicolumn{2}{c}{Accuracy (\%)} \\
\cmidrule(lr){2-3}
 & Top-1 & Top-5 \\
\midrule
ResNet-50 & \textbf{76.5\%} & 93.2\% \\
CIFAR-100 Baseline & -0.32 & 1.2e-3 \\
\multirow{2}{*}{Ours} & 41.0 \textcolor[RGB]{34,139,34}{(+1.5)} & 21.84 $\pm$ 0.81 \\
 & 41.0 & 22.10 \\
\bottomrule
\end{tabular}
\label{tab:res1}
\end{table}
"""
    cands = scan_latex_numeric_candidates(tex)
    vals = [c.value_raw for c in cands]

    # Must NOT include layout/metadata/model-name numbers
    for banned in ("10", "5", "2", "3", "50", "100", "34", "139", "1"):
        assert banned not in vals, f"Unexpected layout/identifier number leaked: {banned} in {vals}"

    # Must include all true numeric cell values (including negative, sci notation, duplicate 41.0, mean & std)
    assert vals == ["76.5", "93.2", "-0.32", "1.2e-3", "41.0", "+1.5", "21.84", "0.81", "41.0", "22.10"]

    # Every span must slice unmodified original tex
    for c in cands:
        a, b = c.char_span
        assert tex[a:b] == c.value_raw

    # Duplicate values must have distinct spans and distinct evidence IDs
    dup_41 = [c for c in cands if c.value_raw == "41.0"]
    assert len(dup_41) == 2
    assert dup_41[0].char_span != dup_41[1].char_span
    assert dup_41[0].evidence_id != dup_41[1].evidence_id


def test_comments_and_escaped_percent():
    tex = r"""
\begin{tabular}{lc}
% Comment with 99.9 and 12345 should be ignored
Method A & 85.4\% \\ % trailing comment 42
\end{tabular}
"""
    cands = scan_latex_numeric_candidates(tex)
    assert [c.value_raw for c in cands] == ["85.4"]
    a, b = cands[0].char_span
    assert tex[a:b] == "85.4"


def test_subscripts_and_model_identifiers():
    tex = r"""
\begin{tabular}{lccc}
Model & AP$_{50}$ & AP$_{75}$ & R@10 \\
ViT-B/16 & 52.3 & 38.1 & 0.88 \\
GPT-3 & 61.0 & 44.2 & 0.88 \\
\end{tabular}
"""
    cands = scan_latex_numeric_candidates(tex)
    assert [c.value_raw for c in cands] == ["52.3", "38.1", "0.88", "61.0", "44.2", "0.88"]


def test_annotation_and_grouping_preserve_original():
    tex = "BERT & 0.88 & 0.91 \\\\ GPT & 0.87 & 0.88 \\\\ T5 & 0.95"
    cands = scan_latex_numeric_candidates(tex)
    groups = group_candidates(cands, group_size=4)
    assert len(groups) == 2
    assert [c.evidence_id for c in groups[0]] == ["N001", "N002", "N003", "N004"]
    assert [c.evidence_id for c in groups[1]] == ["N005"]

    ann = annotate_table_with_candidates(tex, groups[0])
    assert "0.88 [[N001]]" in ann
    assert "0.88 [[N004]]" in ann
    assert "N005" not in ann
    # Original untouched
    assert "[[N001]]" not in tex

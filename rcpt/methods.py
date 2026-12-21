"""Single source of truth for experiment method names and composition."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MethodSpec:
    slug: str
    display_name: str
    proposal_engine: str
    risk_controller: str
    correction_policy: str
    color: str
    marker: str


METHOD_REGISTRY: dict[str, MethodSpec] = {
    "anchor_smc": MethodSpec("anchor_smc", "Anchor-SMC", "anchor", "none", "full_smc", "#555555", "o"),
    "vcg_smc": MethodSpec("vcg_smc", "VCG-SMC", "vcg", "none", "full_smc", "#E17C05", "s"),
    "rcpt_smc": MethodSpec("rcpt_smc", "RCPT", "vcg", "rcpt", "full_smc", "#1769AA", "D"),
    "rcpt_sandwich_smc": MethodSpec(
        "rcpt_sandwich_smc", "RCPT (LOO sandwich)", "vcg", "rcpt_sandwich", "full_smc", "#009E73", "P"
    ),
    "split_cal_smc": MethodSpec(
        "split_cal_smc", "Split-Cal", "vcg", "split_calibration", "full_smc", "#A23DB6", "P"
    ),
    "vcg_smc_gate": MethodSpec(
        "vcg_smc_gate", "VCG-SMC + Gate", "vcg", "none", "pilot_residual_gate", "#D95F02", "^"
    ),
    "rcpt_smc_gate": MethodSpec(
        "rcpt_smc_gate", "RCPT + Gate", "vcg", "rcpt", "pilot_residual_gate", "#009E73", "P"
    ),
    "anchor_proposal": MethodSpec(
        "anchor_proposal", "Anchor Proposal", "anchor", "none", "none", "#555555", "o"
    ),
    "vcg_proposal": MethodSpec("vcg_proposal", "VCG Proposal", "vcg", "none", "none", "#E17C05", "s"),
    "rcpt_proposal": MethodSpec("rcpt_proposal", "RCPT Proposal", "vcg", "rcpt", "none", "#1769AA", "D"),
    "rcpt_sandwich_proposal": MethodSpec(
        "rcpt_sandwich_proposal", "RCPT Sandwich Proposal", "vcg", "rcpt_sandwich", "none", "#009E73", "P"
    ),
    "split_cal_proposal": MethodSpec(
        "split_cal_proposal", "Split-Cal Proposal", "vcg", "split_calibration", "none", "#A23DB6", "P"
    ),
    "fixed_alpha_025": MethodSpec("fixed_alpha_025", r"Fixed $\alpha=0.25$", "vcg", "fixed_025", "full_smc", "#B3CDE3", "v"),
    "fixed_alpha_050": MethodSpec("fixed_alpha_050", r"Fixed $\alpha=0.50$", "vcg", "fixed_050", "full_smc", "#6497B1", "v"),
    "fixed_alpha_075": MethodSpec("fixed_alpha_075", r"Fixed $\alpha=0.75$", "vcg", "fixed_075", "full_smc", "#005B96", "v"),
    "hard_selector": MethodSpec("hard_selector", "Hard Selector", "vcg", "hard_selector", "full_smc", "#7B3294", "X"),
}

METHOD_ORDER = (
    "anchor_smc", "vcg_smc", "rcpt_smc", "vcg_smc_gate", "rcpt_smc_gate",
    "anchor_proposal", "vcg_proposal", "rcpt_proposal", "split_cal_proposal",
    "split_cal_smc",
)

# Presentation aliases only. Raw historical metadata is never rewritten.
LEGACY_DISPLAY_ALIASES = {
    "ACE": "Anchor-SMC",
    "FKC": "Anchor-SMC",
    "G-SMC": "Anchor-SMC",
    "ACE+": "VCG-SMC",
    "FKC+": "VCG-SMC",
    "PIVOT": "VCG-SMC",
    "PIVOT-RC": "RCPT",
    "VCG-RC": "RCPT",
    "RCPT-SMC": "RCPT",
}


def get_method(slug: str) -> MethodSpec:
    try:
        return METHOD_REGISTRY[slug]
    except KeyError as exc:
        raise ValueError(f"Unknown method slug {slug!r}; choose from {list(METHOD_REGISTRY)}") from exc


def canonical_display_name(value: str) -> str:
    """Map a slug or legacy display value without mutating its source record."""
    if value in METHOD_REGISTRY:
        return METHOD_REGISTRY[value].display_name
    return LEGACY_DISPLAY_ALIASES.get(value, value)

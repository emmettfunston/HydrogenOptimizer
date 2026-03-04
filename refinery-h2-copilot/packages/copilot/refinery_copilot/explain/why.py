from __future__ import annotations


def explain_drivers(cur: dict, h2_risk: float, quality_risk: float, drift: float) -> list[str]:
    why: list[str] = []
    if h2_risk > 0.2:
        why.append("Hydrogen header risk elevated; recommendation protects H_safe.")
    if quality_risk > 0.2:
        why.append("Quality offspec risk elevated; recommendation preserves sulfur margin.")
    if cur.get("f_hx", 0.0) > 0.2:
        why.append("Fouling trend increases energy and reduces effective H2 production.")
    if min(cur.get("a_cr", 1.0), cur.get("a_ht", 1.0)) < 0.8:
        why.append("Catalyst activity drift detected; demand per feed is increasing.")
    if drift > 0.45:
        why.append("Model drift signal high; confidence reduced and envelope tightened.")
    if not why:
        why.append("System in stable operating mode; recommendation optimizes profit proxy conservatively.")
    return why

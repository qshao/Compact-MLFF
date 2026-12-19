"""Self-contained evidence report for a development study."""

from html import escape

from .models import eligible
from .storage import inventory, read, verify, write


def table(headers, rows):
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows
    )
    return f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def publish(out, result):
    contract = read(out / "contract.json", result["contract"])
    policy = contract["policy"]
    level = result["method"]
    winner = result["winner"]
    message = (
        f"{winner['name']} · iteration {winner['iteration']} · {winner['bytes']:,} bytes"
        if winner
        else "No tested model met every limit. No model was exported."
    )
    search = policy.get("search", {})
    objective = "Fastest" if search.get("objective") == "latency" else "Smallest"
    extra = []
    if "model" in contract.get("plugins", {}):
        objective = "Plugin-selected"
    if contract.get("plugins"):
        extra.append(
            table(
                ["Stage", "Policy", "Distribution", "Version"],
                [
                    (stage, p["name"], p["distribution"], p["version"])
                    for stage, p in contract["plugins"].items()
                ],
            )
        )
    if any("coverage" in h for h in result["history"]):
        extra.append(
            table(
                [
                    "Fit",
                    "Labels",
                    "Relative cost",
                    "System",
                    "Validation coverage",
                    "Gain per cost",
                ],
                [
                    [
                        h["iteration"],
                        h["calls"],
                        f"{h['cost']:.3g}",
                        s,
                        f"{value:.1%}",
                        f"{h['gain_per_cost']:.3g}" if "gain_per_cost" in h else "—",
                    ]
                    for h in result["history"]
                    for s, value in h["coverage"].items()
                ],
            )
        )
    if "fidelity" in policy:
        extra.append(
            "<p>The reference anchors train a correction. The table tracks low-level use, audits and escalation. A failed audit excludes corrected points from subsequent fits.</p>"
        )
        extra.append(
            table(
                ["After fit", "ID", "Method", "Reason", "Reserved cost"],
                [
                    [
                        h["iteration"],
                        r["id"],
                        r["route"]["method"],
                        r["route"]["reason"],
                        f"{r['reserved_cost']:.4g}",
                    ]
                    for h in result["history"]
                    for r in h["acquired"]
                ],
            )
        )
    if search:
        extra.append(
            table(
                [
                    "Fit",
                    "Model",
                    "ms/frame",
                    "Peak traced bytes",
                    "MD drift meV/atom",
                    "Resource failures",
                ],
                [
                    [
                        h["iteration"],
                        m["name"],
                        f"{p['ms']:.4g}",
                        p["workspace_bytes"] or "—",
                        f"{p['max_drift_meV_atom']:.3g}" if p["md_steps"] else "—",
                        ", ".join(p["rejected"]) or "None",
                    ]
                    for h in result["history"]
                    for m in h["models"]
                    for p in [m["profile"]]
                ],
            )
        )
    if policy.get("convergence", {}).get("coverage"):
        extra.append(
            f"<p>Every system must reach {policy['convergence']['coverage']:.1%} coverage for export. Fit checks below show error and resource limits separately.</p>"
        )
    text = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Compact-MLFF study</title>
<style>
body{max-width:1050px;margin:auto;padding:4%;font:16px/1.55 system-ui;color:#112c3c;background:#f4f8fc}
header{border-top:5px solid #067867;padding:18px 0}small{font-weight:700;color:#067867}
div{overflow:auto}h1{font-size:clamp(24px,4vw,38px);margin:8px 0}h2{margin:32px 0 6px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white}
td,th{text-align:left;padding:10px;border-bottom:1px solid #d4e0ea}th{background:#183c53;color:white}
tr:nth-child(even){background:#ebf2f6}a{color:#065a77}strong{color:#086858}
</style><header><small>COMPACT-MLFF / RESEARCH STUDY</small>""",
        f"<h1>{escape(message)}</h1><b>{result['scope']} · {result['stop']}</b>",
        f"<p>{result['calls']} label calls · {result['label_seconds']:.2f} s in label evaluation · "
        f"{result['warnings']} logged warning lines. Validation results are for development only.</p></header>",
        "<h2>1 &amp; 2 · Systems and configurations</h2>",
        "<p>Initial pool anchors were selected by geometry. Each new batch used the preceding model’s errors and the remaining coverage gaps.</p>",
        *(
            [
                table(
                    ["After fit", "Attempts", "Admissible", "Shortlisted", "Generator label calls"],
                    [
                        [
                            h["iteration"],
                            h["generation"]["attempted"],
                            h["generation"]["admissible"],
                            len(h["generation"]["selected"]),
                            h["generation"]["label_calls"],
                        ]
                        for h in result["history"]
                        if "generation" in h
                    ],
                )
            ]
            if "generation" in policy
            else []
        ),
        table(["Initial anchors"], [[v] for v in level["anchor_ids"]]),
        *(
            [
                table(
                    ["Simulate after fit", "System", "Start", "Generated"],
                    [
                        [
                            h["iteration"],
                            h["sampling"]["system"],
                            h["sampling"]["parent"],
                            h["sampling"]["generated"],
                        ]
                        for h in result["history"]
                        if "sampling" in h
                    ],
                )
            ]
            if "sampling" in policy
            else []
        ),
        table(
            [
                "After fit",
                "System",
                "Configuration",
                "Uncovered",
                "Log determinant gain",
                "Relative cost",
            ],
            [
                [
                    step["iteration"],
                    r["system"],
                    r["id"],
                    f"{r['novel_fraction']:.1%}",
                    f"{r['logdet_gain']:.3f}",
                    f"{r['cost']:.2f}",
                ]
                for step in result["history"]
                for r in step["acquired"]
            ],
        ),
        *(
            [
                table(
                    ["After fit", "Probe environments", "Missing before", "Missing with proposals"],
                    [
                        [
                            h["iteration"],
                            t["probe_environments"],
                            t["uncovered_before"],
                            t["uncovered_with_shortlist"],
                        ]
                        for h in result["history"]
                        if "targeting" in h.get("generation", {})
                        for t in [h["generation"]["targeting"]]
                    ],
                )
            ]
            if policy.get("generation", {}).get("adaptive")
            else []
        ),
        "<h2>3 · Reference level</h2>",
        f"<p>Base training level <strong>{escape(level['selected'])}</strong>. Validation uses {escape(level['target'])}. "
        "The table shows maximum calibration errors after aligning one training energy.</p>",
        table(
            ["Method", "Engine", "Cost factor", "meV/atom", "Force meV/Å", "Failed limits"],
            [
                [
                    name,
                    policy["methods"][name]["engine"],
                    row["cost"],
                    f"{row['checks']['energy_meV_atom']:.4g}",
                    f"{row['checks']['force_meV_A']:.4g}",
                    ", ".join(row["failed"]) or "None",
                ]
                for name, row in level["methods"].items()
            ],
        ),
        *extra,
        f"<h2>4 · {objective} eligible candidate</h2>",
        "<p>Size is serialized potential bytes. Lower error ratios are better. A ratio above one exceeds a limit. The median force derivative discrepancy must be at most 5 meV/Å across three displacements.</p>",
        table(
            ["Energy RMSE (meV/atom)", "Force RMSE (meV/Å)", "Worst component (meV/Å)"],
            [[policy["accuracy"][k] for k in ("energy_meV_atom", "force_meV_A", "worst_meV_A")]],
        ),
        table(
            [
                "Fit",
                "Train",
                "Candidate",
                "Bytes",
                "System",
                "Energy",
                "Force",
                "Worst",
                "Max ratio",
                "FD meV/Å",
                "Fit checks",
            ],
            [
                [
                    step["iteration"],
                    step["training"],
                    m["name"],
                    m["bytes"],
                    system,
                    *[
                        f"{stats[k]:.4g}"
                        for k in ("energy_meV_atom", "force_meV_A", "worst_meV_A", "ratio")
                    ],
                    f"{1000 * m['fd_error_eV_A']:.4g}",
                    "Yes" if m["passed"] else "No",
                ]
                for step in result["history"]
                for m in step["models"]
                for system, stats in m["systems"].items()
            ],
        ),
        '<p><a href="report.json">Results JSON</a> · <a href="contract.json">Configuration and versions</a></p></html>',
    ]
    (out / "report.html").write_text("\n".join(text), encoding="utf-8")
    write(out / "CONTENTS.json", inventory(out))


def audit(out):
    if read(out / "CONTENTS.json") != inventory(out):
        raise ValueError("Study evidence changed, missing or extra file")
    result = read(out / "report.json")
    contract = read(out / "contract.json", result["contract"])
    if (
        result["winner"] != eligible(result["history"], contract["policy"])
        or result["application_validated"] is not False
    ):
        raise ValueError("Invalid selection")
    cfg = contract["policy"]
    expected_status = "NO_MATCH"
    if result["winner"]:
        expected_status = (
            "SYNTHETIC_MATCH" if cfg["scope"] == "SYNTHETIC_TEST_ONLY" else "DEVELOPMENT_MATCH"
        )
    if result["scope"] != cfg["scope"] or result["status"] != expected_status:
        raise ValueError("Study status differs from selection")
    if not result["winner"] and (out / "model").exists():
        raise ValueError("Unexpected export for failed study")
    if result["winner"]:
        passport = verify(out / "model")
        if (
            passport["winner"] != result["winner"]
            or passport["contract"] != result["contract"]
            or passport["scope"] != cfg["scope"]
            or passport["domain"] != contract["plan"]["domain"]
            or passport["method"] != result["method"]
            or passport["reference"] != cfg["methods"]
            or passport["accuracy"] != cfg["accuracy"]
            or passport.get("plugins", {}) != contract.get("plugins", {})
        ):
            raise ValueError("Export differs from winner")
    return dict(
        verified=True,
        scope=result["scope"],
        status=result["status"],
        calls=result["calls"],
        winner=result["winner"],
    )

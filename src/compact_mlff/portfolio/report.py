"""Offline, self-contained campaign dashboard with no network requests."""

import json
import os
from html import escape

from ..study.storage import read


def charts(out):
    blocks = []
    if (out / "coverage.json").is_file():
        r = read(out / "coverage.json")
        rows = r["clusters"]
        count = sum(row["population"] for row in rows)
        bars = []
        for row in rows:
            label = escape(f"{row['element']} · {row['parent']} · atom {row['atom']}")
            bars.append(
                f'<div><span>{label}</span><progress max="{count}" value="{row["population"]}"></progress> {row["population"]}</div>'
            )
        blocks.append(
            "<details open><summary>Training environments</summary><p>Atoms represented by each cluster center</p>"
            + "".join(bars)
            + "</details>"
        )
    if (out / "auto/finalists.json").is_file():
        rows = read(out / "auto/finalists.json")["result"]["rows"]
        table = []
        for r in rows:
            tag = escape(", ".join(r["rejected"]) or "eligible")
            table.append(
                f'<tr class="{"excluded" if r["rejected"] else "eligible"}"><td>{escape(r["name"])}</td><td>{r["ratio"]:.3g}</td><td>{r["p95_ms"]:.3g}</td><td>{tag}</td></tr>'
            )
        blocks.append(
            """<details open><summary>Architecture comparison</summary>
        <label><input type="checkbox" onchange="document.querySelectorAll('.excluded').forEach(r=>r.hidden=this.checked)"> Show eligible models only</label>
        <table><thead><tr><th>Model</th><th>Tuning ratio</th><th>p95 ms</th><th>Decision</th></tr></thead><tbody>"""
            + "".join(table)
            + "</tbody></table></details>"
        )
    return "".join(blocks)


def dashboard(out, stage):
    sections = []
    for name in (
        "project",
        "coverage",
        "alternatives",
        "auto/finalists",
        "md/campaign",
        "statistics",
        "request",
    ):
        path = out / (name + ".json")
        if path.exists():
            data = read(path)
            body = escape(json.dumps(data, indent=2, sort_keys=True))
            sections.append(
                f"<details {'open' if name == 'project' else ''}><summary>{name}</summary><pre>{body}</pre></details>"
            )
    html = (
        """<!doctype html><meta charset="utf-8"><title>Compact-MLFF</title>
<style>body{max-width:62rem;margin:3rem auto;font:17px system-ui;background:#f6f9fa;color:#102936}
details,input{padding:1rem;margin:.65rem 0;background:white;border:1px solid #bfd6dd;border-radius:.5rem}
summary{cursor:pointer;color:#007565;font-weight:bold}pre{overflow:auto;max-height:32rem;font-size:14px}
input[aria-label]{width:90%}table{width:100%;text-align:left}th,td{padding:.5rem;border-bottom:1px solid #eee}.eligible,progress{color:#007565;accent-color:#007565}span{display:inline-block;min-width:17rem}progress{width:35%}</style><small>COMPACT-MLFF · DEVELOPMENT</small>
<h1>"""
        + escape(stage)
        + """</h1><p>Independent application acceptance remains separate. Reload to see new checkpoints.</p>
<input aria-label="Find records" placeholder="Filter by name, model or metric" oninput="document.querySelectorAll('details').forEach(d=>d.hidden=!d.textContent.toLowerCase().includes(this.value.toLowerCase()))">
"""
        + charts(out)
        + "".join(sections)
    )
    tmp = out / "index.tmp"
    tmp.write_text(html)
    os.replace(tmp, out / "index.html")


def summary(out, result):
    lines = [
        "# Compact-MLFF development report",
        "",
        f"Decision **{result['status']}**",
        "",
        f"Retained {result['retained']} of {result['original']} training frames.",
        f"Flagged {result['review']} training labels for review.",
        f"Found {result['missing']} uncovered atomic environments in unused pool frames.",
        "",
        "## Recommended actions",
        "",
    ]
    lines.extend("- " + v for v in result["actions"])
    if (out / "auto/auto.json").exists():
        r = read(out / "auto/auto.json")
        lines += [
            "",
            "## Neural search",
            "",
            f"Selected model {r['selected']}. Accepted teacher labels {r['accepted_teacher_labels']}.",
            "",
            "| Finalist | Worst tuning ratio | p95 ms | LAMMPS steps/s | Rejections |",
            "|---|---:|---:|---:|---|",
        ]
        for row in read(out / "auto/finalists.json")["result"]["rows"]:
            rate = row["timing"].get("lammps", {}).get("median", "unmeasured")
            lines.append(
                f"| {row['name']} | {row['ratio']:.4g} | {row['p95_ms']:.4g} | {rate} | {', '.join(row['rejected'])} |"
            )
        scores = r["metrics"]
    else:
        scores = read(out / "validation.json")["systems"]
    lines += [
        "",
        "## Development validation",
        "",
        "| System | Energy meV/atom | Force meV/Å |",
        "|---|---:|---:|",
    ]
    for key, row in scores.items():
        lines.append(
            f"| {key} | {row['energy_meV_atom']:.4g} | {row['force_meV_A']:.4g} |"
        )
    if (out / "statistics.json").exists():
        stats = read(out / "statistics.json")
        lines += ["", "## Sampling", "", stats["status"], ""]
        for key, row in stats.get("checks", {}).items():
            lines.append(
                f"- {key} mean {row['mean']:.5g} over {row['n']} samples, {row['reason']}."
            )
    lines += [
        "",
        "The exact input hashes, source hashes and numerical policy are in [request.json](request.json).",
    ]
    lines += [
        "",
        "## Interpretation",
        "",
        "All metrics are development results. No production acceptance is granted. Group overlap, coverage, label quality and convergence require separate checks. See [dashboard](index.html) and [decision](project.json).",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")

# OWNER: Kiran
# Visual PDF diagnostic report generator

import os
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF
from dga import GASES, LIMITS, NAMES


def _action_steps(status, fault, verdict, ai_label, zone, rising, weeks):
    """Return clear, numbered, actionable engineering steps."""
    steps = []
    if status == "Critical":
        steps.append("IMMEDIATE: Resample oil immediately to confirm gas levels and have a senior engineer assess taking the unit out of service.")
    elif status == "Poor":
        steps.append("URGENT (<= 1 month): Schedule oil resampling within 1 month, plan an internal/external inspection, and reduce transformer load if possible.")
    elif status == "Fair" or (status == "Good" and rising):
        steps.append("MONITOR (<= 3 months): Resample dissolved gases within 3 months and track the rate of gas generation.")
    else:
        steps.append("ROUTINE (12 months): Continue standard annual DGA sampling; all gases are within IEEE C57.104 Condition 1 limits.")

    if verdict == "REVIEW":
        steps.append(f"RESOLVE DISAGREEMENT: AI indicates '{ai_label}' while Duval Triangle indicates '{NAMES[zone]}'. Perform offline electrical tests to confirm the active fault mode.")
    elif fault:
        fault_actions = {
            "PD": "INSPECT INSULATION: Check oil moisture content, power factor/tan-delta, and schedule an acoustic/electrical Partial Discharge (PD) test.",
            "D1": "CHECK CONNECTIONS & TAP CHANGER: Inspect on-load tap changer (OLTC), bushings, and look for loose internal connections.",
            "D2": "URGENT ARCING CHECK: Treat as high-energy arcing; perform winding resistance, turns ratio (TTR), sweep frequency response (SFRA), and insulation resistance tests.",
            "T1/T2": "CHECK COOLING & LOAD: Inspect cooling fans/pumps, oil circulation, radiator valves, and review recent peak load history.",
            "T3": "THERMAL HOTSPOT CHECK: Perform winding resistance measurements and infrared thermography on bushings, joints, and contacts.",
        }
        if fault in fault_actions:
            steps.append(fault_actions[fault])

    for g, slope in rising:
        if weeks.get(g, 0) == 0:
            steps.append(f"GAS ALERT ({g}): Rising at ~{slope} ppm/month and ALREADY above the IEEE critical limit ({LIMITS[g][2]} ppm). Shorten sampling interval.")
        else:
            steps.append(f"GAS TREND ({g}): Rising at ~{slope} ppm/month (~{weeks[g]} weeks to critical limit of {LIMITS[g][2]} ppm at current rate).")

    return steps


def _save_gas_chart(latest, levels, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=160)
    colors = ["#10B981", "#F59E0B", "#F97316", "#EF4444"]
    labels = [r"$\mathrm{H_2}$", r"$\mathrm{CH_4}$", r"$\mathrm{C_2H_6}$", r"$\mathrm{C_2H_4}$", r"$\mathrm{C_2H_2}$"]
    pcts = [min(latest[g] / LIMITS[g][2] * 100, 140) for g in GASES]
    bar_colors = [colors[levels[g]] for g in GASES]
    y = np.arange(len(GASES))

    bars = ax.barh(y, pcts, color=bar_colors, height=0.58, edgecolor="none")
    ax.axvline(100, color="#DC2626", linestyle="--", linewidth=1.2, label="Critical Limit (100%)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10, fontweight="bold", color="#0F172A")
    ax.invert_yaxis()
    ax.set_xlim(0, 160)
    ax.set_xlabel("% of IEEE C57.104 Critical Limit", fontsize=9, color="#334155")
    ax.set_title("Gas Levels vs. Critical Limits", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, g in zip(bars, GASES):
        ax.text(bar.get_width() + 2.5, bar.get_y() + bar.get_height() / 2,
                f"{latest[g]:g}/{LIMITS[g][2]} ppm", va="center", fontsize=8, color="#1E293B", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    plt.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_duval_chart(latest, zone, path):
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=160)
    ax.set_aspect("equal")
    ax.axis("off")

    def xy(m, a, e):
        # Match Plotly ternary: top=CH4(100%), bottom-left=C2H2(100%), bottom-right=C2H4(100%)
        x = (e + 0.5 * m) / 100.0
        y = (np.sqrt(3) / 2.0) * (m / 100.0)
        return x, y

    zones = [
        ("PD", "#BAE6FD", [(98, 2, 0), (100, 0, 0), (98, 0, 2)], None),
        ("T1/T2", "#FDE68A", [(98, 0, 2), (98, 2, 0), (96, 4, 0), (46, 4, 50), (50, 0, 50)], (72, 2, 26)),
        ("T3", "#FECACA", [(50, 0, 50), (35, 15, 50), (0, 15, 85), (0, 0, 100)], (22, 7, 71)),
        ("D1", "#A7F3D0", [(87, 13, 0), (0, 100, 0), (0, 77, 23), (64, 13, 23)], (32, 56, 12)),
        ("D2", "#DDD6FE", [(64, 13, 23), (0, 77, 23), (0, 29, 71), (31, 29, 40), (47, 13, 40)], (26, 36, 38)),
        ("DT", "#E2E8F0", [(96, 4, 0), (87, 13, 0), (47, 13, 40), (31, 29, 40), (0, 29, 71), (0, 15, 85), (35, 15, 50), (46, 4, 50)], (42, 13, 45)),
    ]

    for name, color, pts, lbl in zones:
        xs, ys = zip(*(xy(m, a, e) for m, a, e in pts))
        ax.fill(xs, ys, facecolor=color, edgecolor="#64748B", linewidth=0.8, alpha=0.85)
        if lbl:
            lx, ly = xy(*lbl)
            ax.text(lx, ly, name, ha="center", va="center", fontsize=8, fontweight="bold", color="#1E293B")

    ax.text(0.5, np.sqrt(3) / 2 + 0.04, r"% $\mathrm{CH_4}$", ha="center", fontsize=9, fontweight="bold", color="#0F172A")
    ax.text(-0.04, -0.04, r"% $\mathrm{C_2H_2}$", ha="right", fontsize=9, fontweight="bold", color="#0F172A")
    ax.text(1.04, -0.04, r"% $\mathrm{C_2H_4}$", ha="left", fontsize=9, fontweight="bold", color="#0F172A")

    total = latest["CH4"] + latest["C2H4"] + latest["C2H2"]
    if total > 0:
        px, py = xy(100 * latest["CH4"] / total, 100 * latest["C2H2"] / total, 100 * latest["C2H4"] / total)
        ax.scatter([px], [py], s=95, color="#0F766E", marker="D", edgecolors="#FFFFFF", linewidths=1.5, zorder=5, label=f"Sample ({zone})")
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.10, np.sqrt(3) / 2 + 0.12)
    ax.set_title("Duval Triangle 1", fontsize=10.5, fontweight="bold", color="#0F172A", pad=4)
    plt.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_pdf_report(tid, sample_date, latest, score, status, levels, rising, weeks,
                     ai_label, ai_conf, zone, ratio, verdict):
    """Generate a visual, actionable PDF report and return bytes."""
    with tempfile.TemporaryDirectory() as tmp:
        gas_png = os.path.join(tmp, "gas.png")
        duval_png = os.path.join(tmp, "duval.png")
        _save_gas_chart(latest, levels, gas_png)
        _save_duval_chart(latest, zone, duval_png)

        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=False)
        pdf.add_page()

        # Header banner
        pdf.set_fill_color(15, 118, 110)
        pdf.rect(0, 0, 210, 22, style="F")
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 15)
        pdf.set_xy(12, 4.5)
        pdf.cell(120, 6.5, "TransfoCare AI - DGA Diagnostic Report")
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_xy(12, 12)
        pdf.cell(120, 5.5, f"Transformer: {tid}   |   Sample Date: {sample_date}")
        pdf.set_xy(140, 8.5)
        pdf.cell(58, 5.5, "Decision Support Only", align="R")

        # Executive Summary Cards
        status_rgb = {"Good": (22, 101, 52), "Fair": (146, 64, 14), "Poor": (154, 52, 18), "Critical": (159, 18, 57)}[status]
        diag_title = "No fault indicated" if verdict is None else (NAMES.get(ai_label, ai_label) if verdict == "AGREE" else "Engineer review")
        gate_txt = "Within Normal Limits" if verdict is None else ("AI & Duval Agree" if verdict == "AGREE" else "Trust Gate: Review Needed")

        cards = [
            ("HEALTH INDEX", f"{score} / 100", f"Condition: {status}", status_rgb),
            ("DIAGNOSIS", diag_title[:24], gate_txt, (15, 118, 110) if verdict != "REVIEW" else (146, 64, 14)),
            ("CROSS-CHECK", f"AI Conf: {ai_conf}", f"Duval: {zone}  |  IEC: {ratio}", (30, 41, 59)),
        ]
        x0 = 12
        for title, main_val, sub_val, rgb in cards:
            pdf.set_fill_color(248, 250, 252)
            pdf.set_draw_color(203, 213, 225)
            pdf.rect(x0, 26, 60, 21, style="DF")
            pdf.set_xy(x0 + 3, 27.5)
            pdf.set_font("Helvetica", "B", 7.5)
            pdf.set_text_color(100, 116, 139)
            pdf.cell(54, 3.5, title)
            pdf.set_xy(x0 + 3, 32.5)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.set_text_color(*rgb)
            pdf.cell(54, 5.5, main_val)
            pdf.set_xy(x0 + 3, 39.5)
            pdf.set_font("Helvetica", "", 8.5)
            pdf.set_text_color(51, 65, 85)
            pdf.cell(54, 4.5, sub_val)
            x0 += 63

        # Actionable Steps Section
        pdf.set_y(51)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 6, "Actionable Recommendations", ln=1)
        pdf.set_draw_color(15, 118, 110)
        pdf.line(12, pdf.get_y(), 198, pdf.get_y())
        pdf.ln(1.5)

        fault_code = ai_label if verdict == "AGREE" else None
        steps = _action_steps(status, fault_code, verdict, NAMES.get(ai_label, ai_label), zone, rising, weeks)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(30, 41, 59)
        for idx, step in enumerate(steps[:4], 1):
            pdf.set_x(12)
            pdf.multi_cell(186, 4.6, f"{idx}. {step}")
            pdf.ln(0.6)

        # Visual Charts Row
        chart_y = max(pdf.get_y() + 1.5, 96)
        pdf.image(gas_png, x=11, y=chart_y, w=95)
        pdf.image(duval_png, x=110, y=chart_y, w=87)
        pdf.set_y(chart_y + 58)

        # Gas & Ratios Table
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 6, "Dissolved Gas Measurements & Key Ratios", ln=1)

        pdf.set_fill_color(239, 244, 248)
        pdf.set_draw_color(203, 213, 225)
        pdf.set_font("Helvetica", "B", 8.5)
        headers = [("Gas", 28), ("Measured (ppm)", 42), ("Condition (1-4)", 38), ("Critical Limit (ppm)", 44), ("Status", 34)]
        pdf.set_x(12)
        for h, w in headers:
            pdf.cell(w, 6, h, border=1, fill=True, align="C")
        pdf.ln()

        cond_names = ["Good", "Fair", "Poor", "Critical"]
        pdf.set_font("Helvetica", "", 8.5)
        for g in GASES:
            lvl = levels[g]
            pdf.set_x(12)
            pdf.cell(28, 5.6, g, border=1, align="C")
            pdf.cell(42, 5.6, f"{latest[g]:g}", border=1, align="C")
            pdf.cell(38, 5.6, str(lvl + 1), border=1, align="C")
            pdf.cell(44, 5.6, str(LIMITS[g][2]), border=1, align="C")
            pdf.cell(34, 5.6, cond_names[lvl], border=1, align="C")
            pdf.ln()

        pdf.ln(2)
        r1 = f"{latest['C2H2'] / latest['C2H4']:.2f}" if latest["C2H4"] > 0 else "n/a"
        r2 = f"{latest['CH4'] / latest['H2']:.2f}" if latest["H2"] > 0 else "n/a"
        r3 = f"{latest['C2H4'] / latest['C2H6']:.2f}" if latest["C2H6"] > 0 else "n/a"
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_x(12)
        pdf.cell(0, 5, f"Key Ratios:   C2H2/C2H4 = {r1}     |     CH4/H2 = {r2}     |     C2H4/C2H6 = {r3}", ln=1)

        # Footer (pinned to bottom of page 1)
        pdf.set_y(283)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 5, "Generated by TransfoCare AI. Decision support only - a qualified engineer must verify and make the final call.", align="C")

        return pdf.output(dest="S").encode("latin-1")

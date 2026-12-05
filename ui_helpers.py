import html
import streamlit as st


def esc(val):
    return html.escape(str(val))


def inject_saas_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Completely remove Streamlit's top black header bar so it never blocks clicks */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    #MainMenu,
    footer {
        display: none !important;
        height: 0 !important;
        visibility: hidden !important;
    }
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1380px !important;
    }
    /* Light SaaS canvas */
    .stApp {
        background: linear-gradient(135deg, #F0FDF4 0%, #F8FAFC 45%, #EEF2FF 100%);
        color: #0F172A;
    }

    /* Fix invisible/white-on-white input text & ensure crisp contrast */
    input, textarea, select,
    [data-baseweb="input"] input,
    [data-baseweb="base-input"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        background-color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: #CBD5E1 !important;
    }

    label, [data-testid="stWidgetLabel"] p {
        color: #1E293B !important;
        font-weight: 600 !important;
    }

    /* Guarantee all buttons sit above custom cards and accept clicks immediately */
    button,
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-secondary"],
    [data-testid="stFormSubmitButton"] button {
        position: relative !important;
        z-index: 50 !important;
        pointer-events: auto !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        cursor: pointer !important;
    }

    [data-testid="stBaseButton-primary"],
    [data-testid="stFormSubmitButton"] button[kind="primary"] {
        background: linear-gradient(135deg, #16A34A 0%, #15803D 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 4px 12px rgba(21, 128, 61, 0.25) !important;
    }

    [data-testid="stBaseButton-secondary"] {
        background: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
    }

    /* Cards & Panels */
    .sp-panel {
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 16px;
        box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
    }
    .sp-panel-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 12px;
        margin-bottom: 14px;
    }
    .sp-title {
        font-size: 15.5px;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.01em;
    }
    .sp-sub {
        font-size: 12.5px;
        color: #64748B;
        margin-top: 2px;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 16px 18px;
        margin-bottom: 16px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .kpi-label {
        font-size: 12px;
        font-weight: 700;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-icon {
        width: 32px;
        height: 32px;
        border-radius: 9px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 15px;
        font-weight: 800;
    }
    .kpi-number {
        font-size: 27px;
        font-weight: 800;
        color: #0F172A;
        margin: 8px 0 6px;
        letter-spacing: -0.02em;
    }
    .kpi-unit {
        font-size: 13px;
        font-weight: 600;
        color: #64748B;
    }
    .kpi-foot {
        font-size: 12px;
        color: #475569;
    }

    /* Pills */
    .pill-green { background: #DCFCE7; color: #166534; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
    .pill-emerald { background: #D1FAE5; color: #065F46; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
    .pill-indigo { background: #E0E7FF; color: #3730A3; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
    .pill-coral { background: #FFEDD5; color: #9A3412; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
    .pill-red { background: #FEE2E2; color: #991B1B; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
    .pill-slate { background: #F1F5F9; color: #334155; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }

    /* Tables */
    .sp-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
    }
    .sp-table th {
        text-align: left;
        padding: 10px 12px;
        background: #F8FAFC;
        color: #475569;
        font-size: 11.5px;
        font-weight: 700;
        text-transform: uppercase;
        border-bottom: 1px solid #E2E8F0;
    }
    .sp-table td {
        padding: 10px 12px;
        border-bottom: 1px solid #F1F5F9;
        color: #0F172A;
    }

    /* Closed-Loop Strip */
    .loop-strip {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 10px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 16px;
        font-size: 12.5px;
        font-weight: 600;
        color: #475569;
    }
    .loop-step {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 5px 11px;
        border-radius: 8px;
        color: #334155;
    }
    .loop-step.active {
        background: #DCFCE7;
        border-color: #86EFAC;
        color: #14532D;
        font-weight: 700;
    }

    /* Insights */
    .insight-row {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        padding: 9px 0;
        border-bottom: 1px solid #F1F5F9;
        color: #1E293B;
    }
    .insight-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        margin-top: 5px;
        flex-shrink: 0;
    }

    /* Streamlit Form Container Polish */
    [data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 16px 18px;
        margin-bottom: 16px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    }
    </style>
    """, unsafe_allow_html=True)


def render_demand_chart_svg(rows):
    w, h, pad_l, pad_r, pad_t, pad_b = 740, 295, 62, 22, 24, 42
    vals = [r["ActualMeals"] for r in rows] + [r["KNN_Prediction"] for r in rows] + [r["RF_Prediction"] for r in rows]
    raw_max = max(vals) if vals else 800
    step_unit = 250 if raw_max > 600 else 100
    max_v = ((int(raw_max) // step_unit) + 1) * step_unit
    min_v = 0
    n = len(rows)

    def coords(key):
        return [
            (
                pad_l + (i / max(1, n - 1)) * (w - pad_l - pad_r),
                h - pad_b - ((r[key] - min_v) / max(1, max_v - min_v)) * (h - pad_t - pad_b),
            )
            for i, r in enumerate(rows)
        ]

    act_c = coords("ActualMeals")
    knn_c = coords("KNN_Prediction")
    rf_c = coords("RF_Prediction")

    act_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in act_c)
    knn_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in knn_c)
    rf_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in rf_c)
    area_pts = f"{act_c[0][0]:.1f},{h-pad_b} " + act_pts + f" {act_c[-1][0]:.1f},{h-pad_b}"

    grid = f'<text x="16" y="{(h - pad_b + pad_t)/2:.1f}" transform="rotate(-90 16 {(h - pad_b + pad_t)/2:.1f})" text-anchor="middle" fill="#64748B" font-size="11" font-weight="700" letter-spacing="0.06em">MEALS / DAY</text>'
    for step in range(5):
        gy = pad_t + (step / 4.0) * (h - pad_t - pad_b)
        gval = int(round(max_v - (step / 4.0) * (max_v - min_v)))
        grid += f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w-pad_r}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="4,4"/>'
        grid += f'<text x="{pad_l-10}" y="{gy+4:.1f}" text-anchor="end" fill="#334155" font-size="12" font-weight="700">{gval}</text>'

    xlbls = ""
    for idx in [0, n // 4, n // 2, (3 * n) // 4, n - 1]:
        lx = pad_l + (idx / max(1, n - 1)) * (w - pad_l - pad_r)
        xlbls += f'<text x="{lx:.1f}" y="{h-12}" text-anchor="middle" fill="#334155" font-size="12" font-weight="700">{esc(rows[idx]["Date"][5:])}</text>'

    hover_pts = ""
    for i, r in enumerate(rows):
        kx, ky = knn_c[i]
        ax, ay = act_c[i]
        tip = f"{r['Date']} ({r['Day']}) • {r['MenuType']} | Actual: {r['ActualMeals']} | Selected Winner: {r['KNN_Prediction']} | RF: {r['RF_Prediction']}"
        hover_pts += (
            f'<g>'
            f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="3.2" fill="#0F172A"/>'
            f'<circle cx="{kx:.1f}" cy="{ky:.1f}" r="4.2" fill="#4F46E5" stroke="#FFFFFF" stroke-width="1.5"/>'
            f'<circle cx="{kx:.1f}" cy="{ky:.1f}" r="11" fill="transparent" style="cursor:pointer;"><title>{esc(tip)}</title></circle>'
            f'</g>'
        )

    avg_act = int(round(sum(r["ActualMeals"] for r in rows) / max(1, n)))
    return f"""
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;font-size:12.5px;font-weight:600;">
      <div style="display:flex;flex-wrap:wrap;gap:16px;">
        <span style="color:#0F172A;"><span style="display:inline-block;width:14px;height:3.5px;background:#0F172A;border-radius:2px;vertical-align:middle;margin-right:6px;"></span>Actual Consumed</span>
        <span style="color:#4F46E5;"><span style="display:inline-block;width:14px;height:3.5px;background:#4F46E5;border-radius:2px;vertical-align:middle;margin-right:6px;"></span>Selected Winner</span>
        <span style="color:#0284C7;"><span style="display:inline-block;width:14px;height:3px;background:#0284C7;vertical-align:middle;margin-right:6px;"></span>Random Forest</span>
      </div>
      <span style="font-size:11.5px;color:#475569;background:#F8FAFC;border:1px solid #E2E8F0;padding:3px 9px;border-radius:8px;">Avg: <b>{avg_act} meals/day</b> • Hover dots for details</span>
    </div>
    <svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block;">
      <defs>
        <linearGradient id="demandGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#4F46E5" stop-opacity="0.18"/>
          <stop offset="100%" stop-color="#4F46E5" stop-opacity="0.01"/>
        </linearGradient>
      </defs>
      {grid}
      <line x1="{pad_l}" y1="{h-pad_b}" x2="{w-pad_r}" y2="{h-pad_b}" stroke="#94A3B8" stroke-width="1.5"/>
      <polygon fill="url(#demandGrad)" points="{area_pts}"/>
      <polyline fill="none" stroke="#0F172A" stroke-width="2.6" stroke-linejoin="round" points="{act_pts}"/>
      <polyline fill="none" stroke="#4F46E5" stroke-width="2.6" stroke-linejoin="round" points="{knn_pts}"/>
      <polyline fill="none" stroke="#0284C7" stroke-width="2.0" stroke-dasharray="5,4" points="{rf_pts}"/>
      {hover_pts}
      {xlbls}
    </svg>"""


def render_waste_chart_svg(rows):
    w, h, pad_l, pad_r, pad_t, pad_b = 740, 295, 62, 22, 24, 42
    raw_max = max([r["WasteMeals"] for r in rows] + [r.get("OptimizedWaste", 0) for r in rows] + [40])
    step_unit = 50 if raw_max > 120 else 25
    max_v = ((int(raw_max) // step_unit) + 1) * step_unit
    n = len(rows)

    grid = f'<text x="16" y="{(h - pad_b + pad_t)/2:.1f}" transform="rotate(-90 16 {(h - pad_b + pad_t)/2:.1f})" text-anchor="middle" fill="#64748B" font-size="11" font-weight="700" letter-spacing="0.06em">LEFTOVER MEALS</text>'
    for step in range(5):
        gy = pad_t + (step / 4.0) * (h - pad_t - pad_b)
        gval = int(round(max_v - (step / 4.0) * max_v))
        grid += f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w-pad_r}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="4,4"/>'
        grid += f'<text x="{pad_l-10}" y="{gy+4:.1f}" text-anchor="end" fill="#334155" font-size="12" font-weight="700">{gval}</text>'

    bar_w = max(7, ((w - pad_l - pad_r) / max(1, n)) * 0.64)
    bars = ""
    for i, r in enumerate(rows):
        bx = pad_l + (i / max(1, n - 1)) * (w - pad_l - pad_r) - bar_w / 2
        bh = (r["WasteMeals"] / max(1, max_v)) * (h - pad_t - pad_b)
        by = h - pad_b - bh
        fill = "#EA580C" if r["WasteMeals"] > 85 else "#FDBA74"
        opt_w = r.get("OptimizedWaste", 0)
        tip = f"{r['Date']} ({r['Day']}) • {r['MenuType']} | Old Surplus: {r['WasteMeals']} meals → Quantile Backtest: {opt_w} meals"
        bars += f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{fill}" style="cursor:pointer;"><title>{esc(tip)}</title></rect>'

    opt_coords = [
        (
            pad_l + (i / max(1, n - 1)) * (w - pad_l - pad_r),
            h - pad_b - (r.get("OptimizedWaste", 0) / max(1, max_v)) * (h - pad_t - pad_b),
        )
        for i, r in enumerate(rows)
    ]
    opt_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in opt_coords)
    opt_dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="#15803D" stroke="#FFFFFF" stroke-width="1.5"/>'
        for x, y in opt_coords
    )

    xlbls = ""
    for idx in [0, n // 4, n // 2, (3 * n) // 4, n - 1]:
        lx = pad_l + (idx / max(1, n - 1)) * (w - pad_l - pad_r)
        xlbls += f'<text x="{lx:.1f}" y="{h-12}" text-anchor="middle" fill="#334155" font-size="12" font-weight="700">{esc(rows[idx]["Date"][5:])}</text>'

    tot_old = sum(r["WasteMeals"] for r in rows)
    tot_new = sum(r.get("OptimizedWaste", 0) for r in rows)
    cut_pct = int(round(((tot_old - tot_new) / max(1, tot_old)) * 100))

    return f"""
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;font-size:12.5px;font-weight:600;">
      <div style="display:flex;flex-wrap:wrap;gap:16px;">
        <span style="color:#EA580C;"><span style="display:inline-block;width:12px;height:12px;background:#EA580C;border-radius:3px;vertical-align:middle;margin-right:6px;"></span>Legacy Surplus (Dark = Spike &gt;85)</span>
        <span style="color:#15803D;"><span style="display:inline-block;width:14px;height:3.5px;background:#15803D;border-radius:2px;vertical-align:middle;margin-right:6px;"></span>Quantile Policy Backtest</span>
      </div>
      <span style="font-size:11.5px;color:#166534;background:#F0FDF4;border:1px solid #BBF7D0;padding:3px 9px;border-radius:8px;"><b>Backtest: {tot_old:,} → {tot_new:,} meals</b> ({cut_pct}% delta)</span>
    </div>
    <svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block;">
      {grid}
      <line x1="{pad_l}" y1="{h-pad_b}" x2="{w-pad_r}" y2="{h-pad_b}" stroke="#94A3B8" stroke-width="1.5"/>
      {bars}
      <polyline fill="none" stroke="#15803D" stroke-width="2.8" stroke-linejoin="round" points="{opt_pts}"/>
      {opt_dots}
      {xlbls}
    </svg>"""


def render_menu_bars(menu_stats, key, unit, colors):
    max_v = max([m[key] for m in menu_stats] + [1])
    rows_html = ""
    for i, m in enumerate(menu_stats):
        pct = min(100, int(round((m[key] / max_v) * 100)))
        col = colors[i % len(colors)]
        rows_html += f"""
        <div style="margin-bottom:12px;">
            <div style="display:flex;justify-content:space-between;font-size:13px;font-weight:700;color:#1E293B;margin-bottom:4px;">
                <span>{esc(m['Menu'])}</span>
                <span style="color:{col};">{m[key]} {esc(unit)}</span>
            </div>
            <div style="width:100%;height:9px;background:#F1F5F9;border-radius:999px;overflow:hidden;">
                <div style="width:{pct}%;height:100%;background:{col};border-radius:999px;"></div>
            </div>
        </div>"""
    return rows_html


def render_feature_importance_bars(importances):
    colors = ["#4F46E5", "#0EA5E9", "#16A34A", "#F59E0B", "#64748B"]
    rows_html = ""
    for i, item in enumerate(importances):
        pct = min(100, int(round(item["ImportancePct"])))
        col = colors[i % len(colors)]
        rows_html += f"""
        <div style="margin-bottom:12px;">
            <div style="display:flex;justify-content:space-between;font-size:13px;font-weight:700;color:#1E293B;margin-bottom:4px;">
                <span>{esc(item['Factor'])}</span>
                <span style="color:{col};">{item['ImportancePct']}%</span>
            </div>
            <div style="width:100%;height:9px;background:#F1F5F9;border-radius:999px;overflow:hidden;">
                <div style="width:{pct}%;height:100%;background:{col};border-radius:999px;"></div>
            </div>
        </div>"""
    return rows_html

import hashlib
import os
import streamlit as st
from datetime import datetime, date
from model import (
    check_db_health,
    load_logs_from_db,
    insert_validated_logs,
    reset_db_to_default,
    issue_forecast_record,
    load_recent_forecasts,
    record_closing_with_linkage,
    load_closing_logs,
    load_model_registry,
    train_and_evaluate,
    predict_and_optimize,
    parse_uploaded_csv,
    compute_closed_loop_stats,
)
from training import CHAMPION_BUNDLE_PATH
from ui_helpers import (
    esc,
    inject_saas_css,
    render_demand_chart_svg,
    render_waste_chart_svg,
    render_menu_bars,
    render_feature_importance_bars,
)

st.set_page_config(
    page_title="SmartPlate | Adaptive Kitchen Decision Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_saas_css()

db_ok, db_status_msg = check_db_health()
dataset = load_logs_from_db()


@st.cache_data(show_spinner=False)
def cached_training(records_tuple):
    return train_and_evaluate([dict(item) for item in records_tuple])


records_key = tuple(tuple(sorted(r.items())) for r in dataset)
bundle, raw_val_rows, menu_stats = cached_training(records_key)

test_df = [
    {
        "Date": r["Date"],
        "Day": r["Day"],
        "MenuType": r["MenuType"],
        "ActualMeals": r["ActualMeals"],
        "WasteMeals": r["WasteMeals"],
        "OptimizedWaste": r["OptimizedWaste"],
        "KNN_Prediction": r["WinnerPred"],
        "RF_Prediction": r["RFPred"],
    }
    for r in raw_val_rows
]

if "imported_hashes" not in st.session_state:
    st.session_state.imported_hashes = set()

_default_state = {
    "nav_page": "Overview",
    "active_role": "Canteen Manager",
    "sim_day": "Monday",
    "sim_att": 1000,
    "sim_weather": "Sunny",
    "sim_event": "Normal Day",
    "sim_menu": "Hyderabadi Veg Biryani",
    "wif_day": "Monday",
    "wif_att": 700,
    "wif_weather": "Rainy",
    "wif_event": "Normal Day",
    "wif_menu": "Hyderabadi Veg Biryani",
    "prep_cost": 42,
    "selling_price": 75,
    "auto_opt": True,
    "buffer_pct": 4,
}
for _k, _v in _default_state.items():
    st.session_state.setdefault(_k, _v)

day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
full_day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
menus_list = [
    "Hyderabadi Veg Biryani",
    "Masala Dosa & Idli Combo",
    "Fried Rice & Manchurian",
    "North Indian Roti & Paneer",
    "South Indian Meals (Thali)",
]

# ==============================================================================
# 1. GLOSSY ICON-DOCK TOP NAVIGATION BAR
# ==============================================================================
nav_items = [
    ("Overview", "📊", "Executive Overview & Impact"),
    ("What-If & Explain", "🔀", "What-If Kitchen Simulator & SmartPlate Explain"),
    ("Waste", "♻️", "Waste Analytics & Anomaly Detection"),
    ("Optimizer", "⚖️", "Quantile Newsvendor Optimizer & Forecast Ticket"),
    ("Menu & Benchmark", "🍽️", "Menu Waste Intelligence & Model Benchmark"),
    ("Closed-Loop Data", "🔄", "Closed-Loop Closing Log & Champion-Challenger"),
]

nav_brand, nav_links, nav_user = st.columns([1.45, 2.55, 1.85], vertical_alignment="center")

with nav_brand:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;">
        <div style="width:42px;height:42px;background:linear-gradient(145deg,#22C55E 0%,#15803D 55%,#14532D 100%);border-radius:12px;display:flex;align-items:center;justify-content:center;color:#FFFFFF !important;font-weight:800;font-size:20px;box-shadow:0 6px 14px rgba(21,128,61,0.32),inset 0 1px 0 rgba(255,255,255,0.45);flex-shrink:0;">🌿</div>
        <div>
            <div style="font-size:17px;font-weight:800;color:#0F172A;letter-spacing:-0.02em;line-height:1.1;">SMARTPLATE</div>
            <div style="font-size:9.5px;font-weight:700;color:#15803D;letter-spacing:0.06em;margin-top:3px;">ADAPTIVE KITCHEN AI</div>
        </div>
    </div>""", unsafe_allow_html=True)

with nav_links:
    pill_cols = st.columns(len(nav_items))
    for col, (page_key, icon_glyph, tooltip_txt) in zip(pill_cols, nav_items):
        is_active = st.session_state.nav_page == page_key
        if col.button(
            icon_glyph,
            key=f"nav_btn_{page_key}",
            help=tooltip_txt,
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.nav_page = page_key
            st.rerun()

nav_page = st.session_state.nav_page
active_meta = next((item for item in nav_items if item[0] == nav_page), nav_items[0])

with nav_user:
    u1, u2 = st.columns([2.05, 1], vertical_alignment="center")
    with u1:
        active_role = st.selectbox(
            "Role",
            ["Canteen Manager", "Kitchen Staff", "Administrator"],
            key="active_role",
            label_visibility="collapsed",
        )
    with u2:
        dot = "#16A34A" if db_ok else "#DC2626"
        db_short = "MySQL" if "MySQL" in db_status_msg else "SQLite"
        st.markdown(f"""
        <div style="display:flex;align-items:center;justify-content:center;gap:6px;background:linear-gradient(180deg,#FFFFFF 0%,#F8FAFC 100%);border:1px solid #CBD5E1;padding:10px 10px;border-radius:12px;box-shadow:0 2px 6px rgba(15,23,42,0.04);white-space:nowrap;">
            <span style="width:8px;height:8px;background:{dot};border-radius:50%;display:inline-block;box-shadow:0 0 6px {dot};"></span>
            <span style="font-size:12px;font-weight:700;color:#0F172A;">{db_short}</span>
        </div>""", unsafe_allow_html=True)

# Stage 1–3 Live Execution for Scenario A (Baseline) & Scenario B (What-If)
res = predict_and_optimize(
    bundle,
    day_map[st.session_state.sim_day],
    st.session_state.sim_att,
    st.session_state.sim_weather,
    st.session_state.sim_event,
    st.session_state.sim_menu,
    st.session_state.buffer_pct,
    st.session_state.auto_opt,
    st.session_state.prep_cost,
    st.session_state.selling_price,
)

wif_res = predict_and_optimize(
    bundle,
    day_map[st.session_state.wif_day],
    st.session_state.wif_att,
    st.session_state.wif_weather,
    st.session_state.wif_event,
    st.session_state.wif_menu,
    st.session_state.buffer_pct,
    st.session_state.auto_opt,
    st.session_state.prep_cost,
    st.session_state.selling_price,
)

salvage_unit = 5
closing_history = load_closing_logs(limit=50)
loop_stats = compute_closed_loop_stats(closing_history, st.session_state.prep_cost, salvage_unit)

exp_leftover = res["outcomes"]["exp_leftover_meals"]
legacy_leftover = res["legacy_outcomes"]["exp_leftover_meals"]
meals_saved = round(max(0.0, legacy_leftover - exp_leftover), 1)
kg_saved = round(meals_saved * 0.42, 1)
est_cost_saved = max(0, res["legacy_outcomes"]["exp_surplus_cost"] - res["outcomes"]["exp_surplus_cost"])
est_co2_saved = round(kg_saved * 2.5, 1)
est_sold = min(res["pred_meals"], res["rec_prep"])
est_margin = (
    int(est_sold * st.session_state.selling_price)
    - int(res["rec_prep"] * st.session_state.prep_cost)
    + int(round(res["outcomes"]["exp_leftover_meals"] * salvage_unit))
)

# ==============================================================================
# WELCOME HEADLINE & PROVENANCE CONTEXT BAR
# ==============================================================================
prov = bundle["provenance"]
cal = bundle["benchmark"]["calibration"]
role_subtitles = {
    "Canteen Manager": "Full decision intelligence: Quantile Newsvendor optimization, What-If simulations & forecast issuance.",
    "Kitchen Staff": f"Shift Execution View: Prepare {res['rec_prep']} meals of {st.session_state.sim_menu} and log post-service closing.",
    "Administrator": f"Governance View: {db_status_msg} • Provenance: {prov['SIMULATED']} Sim | {prov['CSV_IMPORT']} CSV | {prov['ACTUAL_KITCHEN_LOG']} Actual.",
}

greet_l, greet_r = st.columns([2.15, 1.35], vertical_alignment="center")
with greet_l:
    st.markdown(f"""
    <div style="margin-bottom:16px;">
        <div style="font-size:23px;font-weight:800;color:#0F172A;letter-spacing:-0.02em;line-height:1.2;">
            Don't just predict food demand. Make every meal count.
        </div>
        <div style="font-size:13px;color:#475569;margin-top:5px;">
            Welcome back, <b>{esc(active_role)}</b> • {esc(role_subtitles[active_role])}
        </div>
        <div style="font-size:12.5px;color:#64748B;margin-top:3px;">
            Active Plan: <b>{esc(st.session_state.sim_day)}</b> • <b>{esc(st.session_state.sim_menu)}</b> ({esc(st.session_state.sim_event)}, {esc(st.session_state.sim_weather)}, {st.session_state.sim_att:,} students)
        </div>
    </div>""", unsafe_allow_html=True)

with greet_r:
    st.markdown(f"""
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-bottom:16px;flex-wrap:wrap;">
        <span class="pill-green">{active_meta[1]} {esc(active_meta[0])}</span>
        <span class="pill-indigo">Active Champion: {esc(bundle['version_id'])}</span>
        <span class="pill-slate">Actual Closings: {loop_stats['recorded_count']}</span>
    </div>""", unsafe_allow_html=True)

if active_role == "Kitchen Staff":
    ks_l, ks_r = st.columns([2.6, 1], vertical_alignment="center")
    ks_l.markdown(f"""
    <div class="loop-strip" style="margin-bottom:18px;border-left:4px solid #16A34A;">
        <div>
            <span class="pill-green">ACTIVE KITCHEN SHIFT BRIEF</span>
            <span style="font-size:13.5px;font-weight:700;margin-left:10px;">Prepare {res['rec_prep']} meals of {esc(st.session_state.sim_menu)}</span>
            <span style="font-size:12.5px;color:#475569;margin-left:8px;">(q50 Demand: {res['pred_meals']} • 80% Range: {res['quantiles']['q10']}–{res['quantiles']['q90']} meals)</span>
        </div>
    </div>""", unsafe_allow_html=True)
    if ks_r.button("Log Closing Surplus →", type="primary", use_container_width=True):
        st.session_state.nav_page = "Closed-Loop Data"
        st.rerun()

elif active_role == "Administrator":
    st.markdown(f"""
    <div class="loop-strip" style="margin-bottom:18px;border-left:4px solid #4F46E5;">
        <div>
            <span class="pill-indigo">CHAMPION–CHALLENGER GOVERNANCE</span>
            <span style="font-size:13px;font-weight:600;margin-left:10px;">Active: <b>{esc(bundle['version_id'])}</b> ({esc(bundle['reason'])})</span>
            <span style="font-size:12px;color:#475569;margin-left:10px;">• Data Mix: {prov['SIMULATED']} SIMULATED / {prov['CSV_IMPORT']} CSV / {prov['ACTUAL_KITCHEN_LOG']} ACTUAL</span>
        </div>
    </div>""", unsafe_allow_html=True)

# ==============================================================================
# PAGE 1: OVERVIEW
# ==============================================================================
if nav_page == "Overview":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="kpi-card kpi-demand">
            <div class="kpi-top"><span class="kpi-label">Median Demand (q50)</span><span class="kpi-icon" style="background:#E0E7FF;color:#4F46E5;">📈</span></div>
            <div class="kpi-number">{res['pred_meals']} <span class="kpi-unit">meals</span></div>
            <div class="kpi-foot"><span class="pill-indigo">80% Band</span> {res['quantiles']['q10']}–{res['quantiles']['q90']} ({cal['coverage_80_pct']}% val. cov.)</div>
        </div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="kpi-card kpi-prep">
            <div class="kpi-top"><span class="kpi-label">Quantile Newsvendor Prep</span><span class="kpi-icon" style="background:#DCFCE7;color:#15803D;">🍳</span></div>
            <div class="kpi-number">{res['rec_prep']} <span class="kpi-unit">meals</span></div>
            <div class="kpi-foot"><span class="pill-green">Fractile {res['crit_fractile']}</span> Cu=₹{res['cu']} vs Co=₹{res['co']}</div>
        </div>""", unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="kpi-card kpi-waste">
            <div class="kpi-top"><span class="kpi-label">Expected Leftovers</span><span class="kpi-icon" style="background:#FFEDD5;color:#EA580C;">♻️</span></div>
            <div class="kpi-number">{exp_leftover} <span class="kpi-unit">meals</span></div>
            <div class="kpi-foot"><span class="pill-coral">↓ {meals_saved} meals</span> vs legacy rule ({legacy_leftover})</div>
        </div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class="kpi-card kpi-money">
            <div class="kpi-top"><span class="kpi-label">Surplus Cost Avoided</span><span class="kpi-icon" style="background:#D1FAE5;color:#059669;">₹</span></div>
            <div class="kpi-number">₹{est_cost_saved:,} <span class="kpi-unit">/ day</span></div>
            <div class="kpi-foot"><span class="pill-emerald">+{est_co2_saved} kg CO₂e</span> distribution est.</div>
        </div>""", unsafe_allow_html=True)

    rec_mae_txt = f"±{loop_stats['recorded_mae']} meals MAE" if loop_stats["recorded_mae"] is not None else "Log forecast-linked closing"
    st.markdown(f"""
    <div class="sp-panel">
        <div class="sp-panel-head">
            <div>
                <div class="sp-title">Financial & Environmental Impact — Simulated Projection vs. Actual Kitchen Logs</div>
                <div class="sp-sub">Strictly separating simulation-based projections from verified post-service closing logs</div>
            </div>
            <span class="pill-emerald">{loop_stats['recorded_count']} Actual Kitchen Logs</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;">
            <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:12px;padding:14px 16px;">
                <div style="font-size:11px;font-weight:700;color:#4F46E5;text-transform:uppercase;">Simulated Run-Rate (30d Est.)</div>
                <div style="font-size:21px;font-weight:800;margin-top:5px;">₹{est_cost_saved * 30:,} <span style="font-size:12px;font-weight:600;color:#64748B;">/ mo</span></div>
                <div style="font-size:12px;color:#475569;margin-top:3px;">{round(kg_saved * 30, 1)} kg food • {round(est_co2_saved * 30, 1)} kg CO₂e</div>
            </div>
            <div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:12px;padding:14px 16px;">
                <div style="font-size:11px;font-weight:700;color:#15803D;text-transform:uppercase;">Verified Cost Avoided</div>
                <div style="font-size:21px;font-weight:800;margin-top:5px;">₹{loop_stats['avoided_cost']:,}</div>
                <div style="font-size:12px;color:#475569;margin-top:3px;">From {loop_stats['recorded_count']} actual kitchen closings</div>
            </div>
            <div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:12px;padding:14px 16px;">
                <div style="font-size:11px;font-weight:700;color:#059669;text-transform:uppercase;">Verified Waste & CO₂e Avoided</div>
                <div style="font-size:21px;font-weight:800;margin-top:5px;">{loop_stats['avoided_kg']} kg <span style="font-size:12px;font-weight:600;color:#64748B;">({loop_stats['avoided_co2']} kg CO₂e)</span></div>
                <div style="font-size:12px;color:#475569;margin-top:3px;">{loop_stats['avoided_meals']} actual meals saved</div>
            </div>
            <div style="background:#EEF2FF;border:1px solid #C7D2FE;border-radius:12px;padding:14px 16px;">
                <div style="font-size:11px;font-weight:700;color:#3730A3;text-transform:uppercase;">Forecast-Linked Live MAE</div>
                <div style="font-size:18px;font-weight:800;margin-top:5px;">{esc(rec_mae_txt)}</div>
                <div style="font-size:12px;color:#475569;margin-top:3px;">Across {loop_stats['tracked_forecast_count']} forecast_id links</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown(f"""
        <div class="sp-panel">
            <div class="sp-panel-head">
                <div><div class="sp-title">Demand Analytics — 30-Day Out-of-Sample Trajectory</div><div class="sp-sub">Actual meal demand vs Selected Winner ({esc(bundle['best_algo'])}) & Random Forest</div></div>
                <span class="pill-indigo">{esc(bundle['best_algo'])} OOF MAE ±{bundle['benchmark']['best_mae']} meals</span>
            </div>
            {render_demand_chart_svg(test_df)}
        </div>""", unsafe_allow_html=True)
    with ch2:
        st.markdown(f"""
        <div class="sp-panel">
            <div class="sp-panel-head">
                <div><div class="sp-title">Waste Distribution — Legacy Prep vs Quantile Backtest</div><div class="sp-sub">Historical surplus bars compared against Newsvendor quantile policy</div></div>
                <span class="pill-coral">{len(bundle['anomalies'])} Anomalies Flagged</span>
            </div>
            {render_waste_chart_svg(test_df)}
        </div>""", unsafe_allow_html=True)

    m_col, i_col = st.columns([1.15, 1])
    with m_col:
        st.markdown(f"""
        <div class="sp-panel">
            <div class="sp-panel-head">
                <div><div class="sp-title">Menu Popularity & Consumption Volume</div><div class="sp-sub">Average daily servings across canteen records</div></div>
                <span class="pill-green">Top: {esc(menu_stats[0]['Menu'].split()[0])}</span>
            </div>
            {render_menu_bars(menu_stats, "AvgDemand", "meals/day", ["#4F46E5", "#0EA5E9", "#15803D", "#059669", "#F59E0B"])}
        </div>""", unsafe_allow_html=True)

    with i_col:
        reasons_html = "".join(
            f'<div class="insight-row"><span class="insight-dot" style="background:{r["color"]};"></span><div style="font-size:13px;line-height:1.45;"><b>{esc(r["title"])}:</b> {esc(r["detail"])}</div></div>'
            for r in res["explanation"]["reasons"]
        )
        st.markdown(f"""
        <div class="sp-panel">
            <div class="sp-panel-head">
                <div><div class="sp-title">SmartPlate Explain — Quantile & Economic Drivers</div><div class="sp-sub">Why SmartPlate recommends {res['rec_prep']} meals for {esc(st.session_state.sim_day)}</div></div>
                <span class="pill-emerald">Pinball Loss {cal['mean_pinball_loss']}</span>
            </div>
            {reasons_html}
        </div>""", unsafe_allow_html=True)

# ==============================================================================
# PAGE 2: WHAT-IF SIMULATOR & SMARTPLATE EXPLAIN
# ==============================================================================
elif nav_page == "What-If & Explain":
    sc_a_col, sc_b_col = st.columns(2)

    with sc_a_col:
        st.markdown('<div class="sp-panel" style="margin-bottom:10px;border-left:4px solid #4F46E5;"><div class="sp-title">Scenario A — Baseline Plan</div><div class="sp-sub" style="margin-bottom:0;">Primary scheduled kitchen operating conditions</div></div>', unsafe_allow_html=True)
        with st.form("scen_a_form"):
            c1, c2 = st.columns(2)
            fd = c1.selectbox("Day (A)", list(day_map.keys()), index=list(day_map.keys()).index(st.session_state.sim_day))
            fw = c2.selectbox("Weather (A)", ["Sunny", "Cloudy", "Rainy"], index=["Sunny", "Cloudy", "Rainy"].index(st.session_state.sim_weather))
            fm = st.selectbox("Menu (A)", menus_list, index=menus_list.index(st.session_state.sim_menu))
            c3, c4 = st.columns(2)
            fe = c3.selectbox("Event (A)", ["Normal Day", "Exam Week", "College Fest", "Holiday"], index=["Normal Day", "Exam Week", "College Fest", "Holiday"].index(st.session_state.sim_event))
            fa = c4.number_input("Attendance (A)", 150, 1600, st.session_state.sim_att, step=25)
            if st.form_submit_button("Update Scenario A", type="primary", use_container_width=True):
                st.session_state.update({"sim_day": fd, "sim_menu": fm, "sim_weather": fw, "sim_event": fe, "sim_att": fa})

    with sc_b_col:
        st.markdown('<div class="sp-panel" style="margin-bottom:10px;border-left:4px solid #EA580C;"><div class="sp-title">Scenario B — What-If Challenge</div><div class="sp-sub" style="margin-bottom:0;">Simulate sudden rain, attendance drops, or campus events</div></div>', unsafe_allow_html=True)
        with st.form("scen_b_form"):
            b1, b2 = st.columns(2)
            wd = b1.selectbox("Day (B)", list(day_map.keys()), index=list(day_map.keys()).index(st.session_state.wif_day))
            ww = b2.selectbox("Weather (B)", ["Sunny", "Cloudy", "Rainy"], index=["Sunny", "Cloudy", "Rainy"].index(st.session_state.wif_weather))
            wm = st.selectbox("Menu (B)", menus_list, index=menus_list.index(st.session_state.wif_menu))
            b3, b4 = st.columns(2)
            we = b3.selectbox("Event (B)", ["Normal Day", "Exam Week", "College Fest", "Holiday"], index=["Normal Day", "Exam Week", "College Fest", "Holiday"].index(st.session_state.wif_event))
            wa = b4.number_input("Attendance (B)", 150, 1600, st.session_state.wif_att, step=25)
            if st.form_submit_button("Run What-If Comparison", type="primary", use_container_width=True):
                st.session_state.update({"wif_day": wd, "wif_menu": wm, "wif_weather": ww, "wif_event": we, "wif_att": wa})

    # Recompute immediately after form updates
    res = predict_and_optimize(
        bundle, day_map[st.session_state.sim_day], st.session_state.sim_att,
        st.session_state.sim_weather, st.session_state.sim_event, st.session_state.sim_menu,
        st.session_state.buffer_pct, st.session_state.auto_opt, st.session_state.prep_cost, st.session_state.selling_price,
    )
    wif_res = predict_and_optimize(
        bundle, day_map[st.session_state.wif_day], st.session_state.wif_att,
        st.session_state.wif_weather, st.session_state.wif_event, st.session_state.wif_menu,
        st.session_state.buffer_pct, st.session_state.auto_opt, st.session_state.prep_cost, st.session_state.selling_price,
    )

    d_dem = wif_res["pred_meals"] - res["pred_meals"]
    d_prep = wif_res["rec_prep"] - res["rec_prep"]
    d_wst = round(wif_res["outcomes"]["exp_leftover_meals"] - res["outcomes"]["exp_leftover_meals"], 1)
    d_cost = wif_res["outcomes"]["exp_surplus_cost"] - res["outcomes"]["exp_surplus_cost"]
    avoided_overprep_risk = max(0, res["rec_prep"] - wif_res["pred_meals"]) * res["co"]

    def _fmt_delta(v, unit="", invert=False):
        if v == 0:
            return '<span class="pill-slate">No change</span>'
        good = (v < 0) if invert else (v > 0)
        cls = "pill-green" if good else "pill-coral"
        sign = "+" if v > 0 else ""
        return f'<span class="{cls}">{sign}{v}{unit}</span>'

    st.markdown(f"""
    <div class="sp-panel">
        <div class="sp-panel-head">
            <div>
                <div class="sp-title">What-If Kitchen Simulator — Quantile & Cost Exposure Comparison</div>
                <div class="sp-sub">Comparing <b>Scenario A</b> ({esc(st.session_state.sim_weather)}, {st.session_state.sim_att:,} students) vs. <b>Scenario B</b> ({esc(st.session_state.wif_weather)}, {st.session_state.wif_att:,} students)</div>
            </div>
            <span class="pill-coral">Avoided Over-Prep Exposure: ₹{avoided_overprep_risk:,}</span>
        </div>
        <table class="sp-table">
            <thead>
                <tr>
                    <th>Decision Metric</th>
                    <th>Scenario A ({esc(st.session_state.sim_day)} • {esc(st.session_state.sim_weather)})</th>
                    <th>Scenario B ({esc(st.session_state.wif_day)} • {esc(st.session_state.wif_weather)})</th>
                    <th>Scenario B vs. A Delta</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><b>Median Demand (q50) & 80% Band</b></td>
                    <td>{res['pred_meals']} meals <span style="color:#64748B;font-size:12px;">(q10–q90: {res['quantiles']['q10']}–{res['quantiles']['q90']})</span></td>
                    <td><b>{wif_res['pred_meals']} meals</b> <span style="color:#64748B;font-size:12px;">(q10–q90: {wif_res['quantiles']['q10']}–{wif_res['quantiles']['q90']})</span></td>
                    <td>{_fmt_delta(d_dem, " meals")}</td>
                </tr>
                <tr>
                    <td><b>Recommended Preparation (Fractile {res['crit_fractile']})</b></td>
                    <td>{res['rec_prep']} meals</td>
                    <td><b>{wif_res['rec_prep']} meals</b></td>
                    <td>{_fmt_delta(d_prep, " meals")}</td>
                </tr>
                <tr>
                    <td><b>Expected Leftovers (Distribution)</b></td>
                    <td>{res['outcomes']['exp_leftover_meals']} meals ({res['outcomes']['exp_leftover_kg']} kg)</td>
                    <td><b>{wif_res['outcomes']['exp_leftover_meals']} meals</b> ({wif_res['outcomes']['exp_leftover_kg']} kg)</td>
                    <td>{_fmt_delta(d_wst, " meals", invert=True)}</td>
                </tr>
                <tr>
                    <td><b>Expected Surplus / Shortage Cost</b></td>
                    <td>₹{res['outcomes']['exp_surplus_cost']:,} surplus / ₹{res['outcomes']['exp_shortage_cost']:,} shortage</td>
                    <td><b>₹{wif_res['outcomes']['exp_surplus_cost']:,} surplus</b> / ₹{wif_res['outcomes']['exp_shortage_cost']:,} shortage</td>
                    <td>{_fmt_delta(d_cost, " ₹ surplus", invert=True)}</td>
                </tr>
            </tbody>
        </table>
    </div>""", unsafe_allow_html=True)

    exp_target = st.radio(
        "Inspect Quantile Breakdown & Historical Analogs For:",
        ["Scenario A (Baseline Plan)", "Scenario B (What-If Challenge)"],
        horizontal=True,
    )
    active_obj = res if "Scenario A" in exp_target else wif_res
    active_exp = active_obj["explanation"]
    qs = active_obj["quantiles"]

    ex_l, ex_r = st.columns([1.35, 1])
    with ex_l:
        reasons_html = "".join(
            f'<div class="insight-row"><span class="insight-dot" style="background:{r["color"]};"></span><div style="font-size:13px;line-height:1.45;"><b>{esc(r["title"])}:</b> {esc(r["detail"])}</div></div>'
            for r in active_exp["reasons"]
        )
        nbr_trs = "".join(
            f'<tr><td>{esc(n["Date"])} ({esc(n["Day"])})</td><td>{n["Attendance"]}</td><td>{esc(n["Weather"])} / {esc(n["CampusEvent"])}</td><td><b>{n["ActualMeals"]} meals</b></td><td><span class="pill-indigo">{n["SimilarityPct"]}% match</span></td></tr>'
            for n in active_exp["neighbors"]
        )
        st.markdown(f"""
        <div class="sp-panel">
            <div class="sp-panel-head">
                <div>
                    <div class="sp-title">SmartPlate Explain — Demand Quantile Distribution</div>
                    <div class="sp-sub">Out-of-sample 80% coverage: {cal['coverage_80_pct']}% | Mean pinball loss: {cal['mean_pinball_loss']}</div>
                </div>
                <span class="pill-indigo">q50: {qs['q50']} meals</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-bottom:16px;text-align:center;">
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:10px;"><div style="font-size:11px;font-weight:700;color:#64748B;">10th %ile</div><div style="font-size:17px;font-weight:800;">{qs['q10']}</div></div>
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:10px;"><div style="font-size:11px;font-weight:700;color:#64748B;">25th %ile</div><div style="font-size:17px;font-weight:800;">{qs['q25']}</div></div>
                <div style="background:#EEF2FF;border:1px solid #818CF8;border-radius:10px;padding:10px;"><div style="font-size:11px;font-weight:700;color:#3730A3;">50th (Median)</div><div style="font-size:18px;font-weight:800;color:#3730A3;">{qs['q50']}</div></div>
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:10px;"><div style="font-size:11px;font-weight:700;color:#64748B;">75th %ile</div><div style="font-size:17px;font-weight:800;">{qs['q75']}</div></div>
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:10px;"><div style="font-size:11px;font-weight:700;color:#64748B;">90th %ile</div><div style="font-size:17px;font-weight:800;">{qs['q90']}</div></div>
            </div>
            {reasons_html}
            <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#475569;margin:14px 0 8px;">Top 3 Closest Historical Service Days (Analogs)</div>
            <table class="sp-table">
                <thead><tr><th>Past Date</th><th>Attendance</th><th>Conditions</th><th>Actual Consumed</th><th>Similarity</th></tr></thead>
                <tbody>{nbr_trs}</tbody>
            </table>
        </div>""", unsafe_allow_html=True)

    with ex_r:
        st.markdown(f"""
        <div class="sp-panel">
            <div class="sp-panel-head">
                <div>
                    <div class="sp-title">Model Feature Influence</div>
                    <div class="sp-sub">Relative variance reduction share across canteen logs</div>
                </div>
                <span class="pill-green">Drivers</span>
            </div>
            {render_feature_importance_bars(active_exp['importances'])}
            <div style="font-size:12px;color:#64748B;background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:10px 12px;margin-top:12px;">
                <b>Calibration Check:</b> Empirical validation coverage on [q10, q90] is <b>{cal['coverage_80_pct']}%</b> (monotonicity verified: {cal['monotonic_verified']}).
            </div>
        </div>""", unsafe_allow_html=True)

# ==============================================================================
# PAGE 3: WASTE & ANOMALIES
# ==============================================================================
elif nav_page == "Waste":
    avg_hw = round(sum(r["WasteMeals"] for r in dataset) / max(1, len(dataset)), 1)
    w1, w2, w3 = st.columns(3)
    w1.markdown(f'<div class="kpi-card kpi-waste"><div class="kpi-label">Historical Avg Waste</div><div class="kpi-number">{avg_hw} <span class="kpi-unit">meals/day</span></div><div class="kpi-foot"><span class="pill-slate">Historical</span> {round(sum(r["WasteKg"] for r in dataset), 1):,} kg total</div></div>', unsafe_allow_html=True)
    w2.markdown(f'<div class="kpi-card kpi-prep"><div class="kpi-label">Expected Leftover (Dist.)</div><div class="kpi-number">{exp_leftover} <span class="kpi-unit">meals ({res["outcomes"]["exp_leftover_kg"]} kg)</span></div><div class="kpi-foot"><span class="pill-green">Quantile Integral</span> Surplus cost: ₹{res["outcomes"]["exp_surplus_cost"]}</div></div>', unsafe_allow_html=True)
    w3.markdown(f'<div class="kpi-card kpi-money"><div class="kpi-label">Est. Surplus Reduction</div><div class="kpi-number">{meals_saved} <span class="kpi-unit">meals ({kg_saved} kg)</span></div><div class="kpi-foot"><span class="pill-emerald">Saved</span> vs legacy prep ({legacy_leftover} meals)</div></div>', unsafe_allow_html=True)

    wc1, wc2 = st.columns([1.3, 1])
    wc1.markdown(f'<div class="sp-panel"><div class="sp-title">Surplus Reduction Trajectory</div><div class="sp-sub">Recorded surplus bars vs Quantile Newsvendor backtest</div>{render_waste_chart_svg(test_df)}</div>', unsafe_allow_html=True)
    wc2.markdown(f'<div class="sp-panel"><div class="sp-title">Average Daily Waste by Dish</div><div class="sp-sub">Leftover meal volume per menu item</div>{render_menu_bars(menu_stats, "AvgWasteMeals", "wasted meals", ["#EA580C", "#F97316", "#F59E0B", "#FB923C", "#FBBF24"])}</div>', unsafe_allow_html=True)

    arows = "".join(
        f'<tr><td>{esc(a["Date"])} ({esc(a["Day"])})</td><td><b>{esc(a["MenuType"])}</b></td><td>{a["WasteMeals"]} meals ({a["WasteKg"]} kg)</td><td><b>{a["IForestScore"]}</b></td><td><span class="{"pill-red" if "Over-Prep" in a["ProbableCause"] else "pill-coral"}">{esc(a["ProbableCause"])}</span></td></tr>'
        for a in bundle["anomalies"][:12]
    )
    st.markdown(f'<div class="sp-panel"><div class="sp-panel-head"><div><div class="sp-title">Isolation Forest Waste Anomaly Detections ({len(bundle["anomalies"])} Flagged Days)</div><div class="sp-sub">Unsupervised binary tree isolation of abnormal leftover spikes</div></div><span class="pill-red">Anomaly Log</span></div><table class="sp-table"><thead><tr><th>Date</th><th>Menu</th><th>Waste Quantity</th><th>Anomaly Score</th><th>Probable Classification</th></tr></thead><tbody>{arows}</tbody></table></div>', unsafe_allow_html=True)

# ==============================================================================
# PAGE 4: OPTIMIZER
# ==============================================================================
elif nav_page == "Optimizer":
    opt_l, opt_r = st.columns([1.3, 1])
    with opt_l:
        is_staff_locked = active_role == "Kitchen Staff"
        lock_badge = " • Locked to Manager Policy" if is_staff_locked else ""
        st.markdown(f'<div class="sp-panel" style="margin-bottom:10px;"><div class="sp-title">Economic & Quantile Parameters{lock_badge}</div><div class="sp-sub" style="margin-bottom:0;">Changing prep cost or selling price dynamically shifts the Newsvendor demand percentile</div></div>', unsafe_allow_html=True)
        with st.form("opt_form"):
            oc1, oc2, oc3 = st.columns(3)
            pc = oc1.number_input("Prep Cost / Meal (₹)", 15, 150, st.session_state.prep_cost, step=2, disabled=is_staff_locked)
            sp = oc2.number_input("Selling Price / Meal (₹)", 20, 250, st.session_state.selling_price, step=5, disabled=is_staff_locked)
            bp = oc3.slider("Manual Buffer (%)", -10, 20, st.session_state.buffer_pct, disabled=is_staff_locked)
            ao = st.checkbox("Enable Quantile Newsvendor Auto-Optimization", value=st.session_state.auto_opt, disabled=is_staff_locked)
            if st.form_submit_button("Recalculate Optimal Quantity", type="primary", disabled=is_staff_locked):
                st.session_state.update({"prep_cost": pc, "selling_price": sp, "buffer_pct": bp, "auto_opt": ao})

        res = predict_and_optimize(
            bundle, day_map[st.session_state.sim_day], st.session_state.sim_att,
            st.session_state.sim_weather, st.session_state.sim_event, st.session_state.sim_menu,
            st.session_state.buffer_pct, st.session_state.auto_opt, st.session_state.prep_cost, st.session_state.selling_price,
        )
        out = res["outcomes"]
        est_sold = min(res["pred_meals"], res["rec_prep"])
        est_margin = (
            int(est_sold * st.session_state.selling_price)
            - int(res["rec_prep"] * st.session_state.prep_cost)
            + int(round(out["exp_leftover_meals"] * salvage_unit))
        )

        st.markdown(f"""
        <div class="sp-panel">
            <div class="sp-panel-head"><div><div class="sp-title">Stage 2 & 3 — Optimal Preparation & Distribution Risk</div><div class="sp-sub">{esc(st.session_state.sim_day)} • {esc(st.session_state.sim_menu)}</div></div><span class="pill-green">Target Fractile {res['crit_fractile']}</span></div>
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:14px;">
                <div class="kpi-card kpi-demand" style="margin:0;padding:14px;"><div class="kpi-label">Median Demand (q50)</div><div class="kpi-number" style="font-size:24px;">{res['pred_meals']}</div></div>
                <div class="kpi-card kpi-prep" style="margin:0;padding:14px;"><div class="kpi-label">Recommended Prep</div><div class="kpi-number" style="font-size:24px;color:#15803D !important;">{res['rec_prep']}</div></div>
                <div class="kpi-card kpi-money" style="margin:0;padding:14px;"><div class="kpi-label">Est. Contribution</div><div class="kpi-number" style="font-size:24px;">₹{est_margin:,}</div></div>
                <div class="kpi-card kpi-waste" style="margin:0;padding:14px;"><div class="kpi-label">Expected Leftovers</div><div class="kpi-number" style="font-size:20px;">{out['exp_leftover_meals']} <span class="kpi-unit">meals (₹{out['exp_surplus_cost']})</span></div></div>
                <div class="kpi-card" style="margin:0;padding:14px;background:#F8FAFC;"><div class="kpi-label">Expected Shortage</div><div class="kpi-number" style="font-size:20px;">{out['exp_shortage_meals']} <span class="kpi-unit">meals ({out['shortage_prob_pct']}%)</span></div></div>
                <div class="kpi-card" style="margin:0;padding:14px;background:#F8FAFC;"><div class="kpi-label">Total Mismatch Cost</div><div class="kpi-number" style="font-size:20px;">₹{out['total_expected_mismatch_cost']:,}</div></div>
            </div>
            <div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:10px;padding:14px;">
                <div style="font-size:13.5px;font-weight:700;color:#14532D;margin-bottom:4px;">Economic Decision Proof</div>
                <div style="font-size:13px;color:#1E293B;line-height:1.55;">Underage margin loss C<sub>u</sub> = <b>₹{res['cu']}</b> vs net overage cost C<sub>o</sub> = <b>₹{res['co']}</b> sets the critical fractile at <b>{res['crit_fractile']}</b>. Interpolating the {int(round(res['crit_fractile']*100))}th demand percentile across [q10={res['quantiles']['q10']}, q50={res['quantiles']['q50']}, q90={res['quantiles']['q90']}] prescribes <b>{res['rec_prep']} meals</b>.</div>
            </div>
        </div>""", unsafe_allow_html=True)

        target_dt = st.date_input("Target Service Date for Forecast Issuance", value=date.today())
        synced_day_full = full_day_names[target_dt.weekday()]
        synced_day_short = target_dt.strftime("%a")
        synced_res = predict_and_optimize(
            bundle,
            target_dt.weekday(),
            st.session_state.sim_att,
            st.session_state.sim_weather,
            st.session_state.sim_event,
            st.session_state.sim_menu,
            st.session_state.buffer_pct,
            st.session_state.auto_opt,
            st.session_state.prep_cost,
            st.session_state.selling_price,
        )
        st.caption(f"Calendar sync: **{target_dt.strftime('%Y-%m-%d')}** is **{synced_day_full}** (`{synced_day_short}`) → Forecast Prep: **{synced_res['rec_prep']} meals**")

        b1, b2 = st.columns(2)
        if b1.button("Issue Tracked Forecast to DB (`forecasts`)", type="primary", use_container_width=True):
            try:
                fid = issue_forecast_record(
                    target_dt.strftime("%Y-%m-%d"),
                    synced_day_short,
                    st.session_state.sim_menu,
                    st.session_state.sim_att,
                    st.session_state.sim_weather,
                    st.session_state.sim_event,
                    synced_res["quantiles"],
                    synced_res["rec_prep"],
                    synced_res["crit_fractile"],
                    bundle["version_id"],
                    active_role,
                )
                st.success(f"Forecast `{fid}` issued for {target_dt.strftime('%Y-%m-%d')} ({synced_day_short}) • {st.session_state.sim_menu}: {synced_res['rec_prep']} meals.")
            except ValueError as err:
                st.error(str(err))

        ticket = (
            f"SMARTPLATE QUANTILE KITCHEN TICKET ({active_role.upper()})\n"
            f"Service Date: {target_dt.strftime('%Y-%m-%d')} ({synced_day_full}) | Menu: {st.session_state.sim_menu}\n"
            f"Demand Band: q10={synced_res['quantiles']['q10']} | q50={synced_res['pred_meals']} | q90={synced_res['quantiles']['q90']}\n"
            f"RECOMMENDED PREP: {synced_res['rec_prep']} meals (Fractile {synced_res['crit_fractile']})\n"
            f"Exp. Leftovers: {synced_res['outcomes']['exp_leftover_meals']} meals | Exp. Shortage: {synced_res['outcomes']['exp_shortage_meals']} meals\n"
        )
        b2.download_button("Download Kitchen Ticket (.txt)", ticket, file_name="smartplate_ticket.txt", use_container_width=True)

    with opt_r:
        fcs = load_recent_forecasts(limit=10)
        if fcs:
            fc_trs = "".join(
                f'<tr><td><b>{esc(f["forecast_id"])}</b></td><td>{esc(f["service_date"])} ({esc(f["day_name"])})</td><td>{esc(f["menu_type"].split()[0])}</td><td><span class="pill-green">{f["recommended_prep"]} meals</span></td></tr>'
                for f in fcs
            )
            body = f'<table class="sp-table"><thead><tr><th>Forecast ID</th><th>Date (Day)</th><th>Menu</th><th>Prep</th></tr></thead><tbody>{fc_trs}</tbody></table>'
        else:
            body = '<div style="font-size:13px;color:#64748B;padding:14px;background:#F8FAFC;border-radius:8px;">No tracked forecasts issued yet. Click <b>Issue Tracked Forecast</b> to create a Forecast ID for post-service closing linkage.</div>'
        st.markdown(f'<div class="sp-panel"><div class="sp-title">Issued Forecasts Table (`forecasts`)</div><div class="sp-sub">Tracked pre-service predictions with verified date/day alignment</div>{body}</div>', unsafe_allow_html=True)

# ==============================================================================
# PAGE 5: MENU WASTE INTELLIGENCE & BENCHMARK
# ==============================================================================
elif nav_page == "Menu & Benchmark":
    rrows = "".join(
        f"""<tr>
            <td><b>#{i}</b></td>
            <td><b>{esc(m["Menu"])}</b></td>
            <td><span class="{"pill-indigo" if m["DemandTier"]=="High" else "pill-slate"}">{m["DemandTier"]} ({m["AvgDemand"]}/d)</span></td>
            <td><span class="{"pill-coral" if m["WasteTier"]=="High" else "pill-green"}">{m["WasteTier"]} ({m["AvgWasteMeals"]}/d)</span></td>
            <td>{m["PrepEfficiencyPct"]}% <span style="color:#64748B;font-size:11.5px;">(±{m["VolatilityPct"]}% CV)</span></td>
            <td><span class="{m["ActionBadge"]}">{esc(m["Action"])}</span><div style="font-size:11.5px;color:#64748B;margin-top:3px;">{esc(m["Rationale"])}</div></td>
        </tr>"""
        for i, m in enumerate(menu_stats, 1)
    )
    st.markdown(f"""
    <div class="sp-panel">
        <div class="sp-panel-head">
            <div>
                <div class="sp-title">Menu Waste Intelligence — Actionable Kitchen Strategy</div>
                <div class="sp-sub">Classifies every menu item by consumption volume, waste tier, and demand volatility</div>
            </div>
            <span class="pill-green">Decision Matrix</span>
        </div>
        <table class="sp-table">
            <thead>
                <tr>
                    <th>Rank</th>
                    <th>Menu Item</th>
                    <th>Demand Tier</th>
                    <th>Waste Tier</th>
                    <th>Prep Efficiency</th>
                    <th>SmartPlate Recommendation</th>
                </tr>
            </thead>
            <tbody>{rrows}</tbody>
        </table>
    </div>""", unsafe_allow_html=True)

    ic1, ic2 = st.columns(2)
    ic1.markdown(f'<div class="sp-panel"><div class="sp-title">Average Daily Demand by Menu</div><div class="sp-sub">Historical consumption volume</div>{render_menu_bars(menu_stats, "AvgDemand", "meals/day", ["#4F46E5", "#0EA5E9", "#15803D", "#059669", "#F59E0B"])}</div>', unsafe_allow_html=True)

    scores = bundle["benchmark"]["mae_scores"]
    best_a = bundle["best_algo"]
    bench_trs = "".join(
        f'<tr><td><b>{esc(algo)}</b></td><td>±{mae} meals</td><td>{"<span class=\'pill-green\'>Winner Selected</span>" if algo==best_a else "<span class=\'pill-slate\'>Benchmarked</span>"}</td></tr>'
        for algo, mae in scores.items()
    )
    ic2.markdown(f"""<div class="sp-panel"><div class="sp-title">Chronological Walk-Forward Benchmark ({bundle['benchmark']['n_folds']} Windows)</div><div class="sp-sub">Selected Winner: <b>{esc(best_a)}</b> • 80% Quantile Coverage: <b>{cal['coverage_80_pct']}%</b></div>
    <table class="sp-table"><thead><tr><th>Algorithm</th><th>Out-of-Fold MAE</th><th>Status</th></tr></thead><tbody>{bench_trs}</tbody></table></div>""", unsafe_allow_html=True)

# ==============================================================================
# PAGE 6: CLOSED-LOOP LEARNING, REPLENISHMENT & CHAMPION-CHALLENGER
# ==============================================================================
elif nav_page == "Closed-Loop Data":
    st.markdown("""
    <div class="loop-strip">
        <span class="loop-step">1. Validated Data</span><span>→</span>
        <span class="loop-step">2. Quantile Forecast (`forecast_id`)</span><span>→</span>
        <span class="loop-step">3. Kitchen Service + Replenishment</span><span>→</span>
        <span class="loop-step active">4. Atomic Closing Log</span><span>→</span>
        <span class="loop-step active">5. Champion–Challenger Gate</span>
    </div>""", unsafe_allow_html=True)

    dl, dr = st.columns([1.15, 1.05])
    with dr:
        st.markdown(f'<div class="sp-panel" style="margin-bottom:10px;border-left:4px solid #15803D;"><div class="sp-title">Atomic Post-Service Closing Log</div><div class="sp-sub" style="margin-bottom:0;">Validates forecast ID, service date, and menu match before committing both tables</div></div>', unsafe_allow_html=True)
        recent_fcs = load_recent_forecasts(limit=10)
        fc_map = {
            f"{f['forecast_id']} | {f['service_date']} | {f['menu_type']} (Prep={f['recommended_prep']})": f
            for f in recent_fcs
        }
        fc_options = ["None (Ad-hoc Closing)"] + list(fc_map.keys())
        selected_fc = st.selectbox("Link to Issued Forecast ID", fc_options)

        linked_fc = fc_map.get(selected_fc)
        default_dt_str = linked_fc["service_date"] if linked_fc else datetime.now().strftime("%Y-%m-%d")
        default_menu_idx = menus_list.index(linked_fc["menu_type"]) if (linked_fc and linked_fc["menu_type"] in menus_list) else menus_list.index(st.session_state.sim_menu)
        default_prep_qty = int(linked_fc["recommended_prep"]) if linked_fc else res["rec_prep"]

        with st.form("k_form"):
            c_dt, c_mn = st.columns(2)
            kd = c_dt.text_input("Service Date (YYYY-MM-DD)", value=default_dt_str)
            km = c_mn.selectbox("Menu Served", menus_list, index=default_menu_idx)
            c_prep, c_rep, c_cons = st.columns(3)
            kp = c_prep.number_input("Initial Prepared", 20, 2000, default_prep_qty)
            krep = c_rep.number_input("Mid-Shift Replenished", 0, 1000, 0)
            ks = c_cons.number_input("Actual Consumed", 10, 2500, min(res["pred_meals"], default_prep_qty))
            submitted_closing = st.form_submit_button("Submit Closing & Run Champion–Challenger", type="primary", use_container_width=True)

        if submitted_closing:
            try:
                fid_parsed = selected_fc.split("|")[0].strip() if "|" in selected_fc else None
                out_res = record_closing_with_linkage(
                    kd.strip(),
                    km,
                    kp,
                    krep,
                    ks,
                    fid_parsed,
                    st.session_state.sim_att,
                    st.session_state.sim_weather,
                    st.session_state.sim_event,
                    active_role,
                )
                st.cache_data.clear()
                st.success(f"Closing logged (Waste: {out_res['actual_waste']} meals). Retraining evaluated!")
                st.rerun()
            except ValueError as err:
                st.error(str(err))

    with dl:
        if closing_history:
            fb_trs = ""
            for r in closing_history[:10]:
                err_str = f"±{r['forecast_error']} meals" if r["forecast_error"] is not None else "Unlinked"
                fid_str = r["forecast_id"] if r["forecast_id"] else "Ad-hoc"
                fb_trs += f"<tr><td><b>{esc(fid_str)}</b></td><td>{esc(r['service_date'])}</td><td>{esc(r['menu_type'].split()[0])}</td><td>{r['initial_prepared']}+{r['replenished_meals']}</td><td>{r['actual_consumed']}</td><td>{r['actual_waste']}</td><td><span class='pill-indigo'>{err_str}</span></td></tr>"
            fb_body = f'<table class="sp-table"><thead><tr><th>Forecast ID</th><th>Date</th><th>Menu</th><th>Prep+Repl</th><th>Consumed</th><th>Waste</th><th>Error</th></tr></thead><tbody>{fb_trs}</tbody></table>'
        else:
            fb_body = '<div style="font-size:13px;color:#64748B;padding:14px;background:#F8FAFC;border-radius:8px;">No closing records logged yet. Issue a forecast in Optimizer and submit a closing log on the right to see forecast-to-actual tracking.</div>'

        st.markdown(f"""
        <div class="sp-panel">
            <div class="sp-panel-head">
                <div>
                    <div class="sp-title">Linked Closing Logs (`closing_logs` ⋈ `forecasts`)</div>
                    <div class="sp-sub">Atomic post-service consumption, replenishment, and forecast error</div>
                </div>
                <span class="pill-emerald">{loop_stats['recorded_count']} Logged</span>
            </div>
            {fb_body}
        </div>""", unsafe_allow_html=True)

        reg_rows = load_model_registry(limit=5)
        reg_trs = "".join(
            f'<tr><td><b>{esc(rg["version_id"])}</b></td><td>{rg["train_rows"]} ({rg["real_rows"]} actual)</td><td>±{rg["val_mae"]}</td><td><span class="{"pill-green" if rg["status"]=="CHAMPION_ACTIVE" else "pill-coral"}">{esc(rg["status"])}</span></td></tr>'
            for rg in reg_rows
        )
        st.markdown(f"""
        <div class="sp-panel">
            <div class="sp-panel-head">
                <div>
                    <div class="sp-title">Champion–Challenger Model Registry (`model_registry`)</div>
                    <div class="sp-sub">Active Champion: <b>{esc(bundle['version_id'])}</b> • Rejected models are never activated</div>
                </div>
                <span class="pill-indigo">Validation Gate</span>
            </div>
            <table class="sp-table"><thead><tr><th>Candidate Version</th><th>Rows (Actual)</th><th>Window MAE</th><th>Gate Decision</th></tr></thead><tbody>{reg_trs}</tbody></table>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sp-panel" style="margin-bottom:10px;"><div class="sp-title">Institutional CSV Data Import & Provenance</div><div class="sp-sub" style="margin-bottom:0;">Protected: CSV imports cannot overwrite verified ACTUAL_KITCHEN_LOG entries</div></div>', unsafe_allow_html=True)
        up = st.file_uploader("Upload Institutional Canteen CSV", type=["csv"])
        if up is not None:
            fh = hashlib.md5(up.getvalue()).hexdigest()
            if fh in st.session_state.imported_hashes:
                st.info("This CSV file has already been imported.")
            elif st.button("Confirm & Import CSV (`CSV_IMPORT`)", type="primary"):
                try:
                    nr = parse_uploaded_csv(up)
                    res_imp = insert_validated_logs(nr, data_source="CSV_IMPORT", recorded_by=f"{active_role} ({up.name})")
                    st.session_state.imported_hashes.add(fh)
                    st.cache_data.clear()
                    st.success(f"Imported {res_imp['inserted']} rows (protected {res_imp['skipped_protected']} actual kitchen logs).")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
        ci, cr = st.columns([1.6, 1])
        ci.markdown(f"**Provenance Mix:** `{prov['SIMULATED']}` SIMULATED • `{prov['CSV_IMPORT']}` CSV_IMPORT • `{prov['ACTUAL_KITCHEN_LOG']}` ACTUAL_KITCHEN_LOG")
        if cr.button("Reset to Demo Dataset", use_container_width=True, disabled=(active_role == "Kitchen Staff")):
            reset_db_to_default()
            if os.path.exists(CHAMPION_BUNDLE_PATH):
                os.remove(CHAMPION_BUNDLE_PATH)
            st.session_state.imported_hashes.clear()
            st.cache_data.clear()
            st.rerun()

    hrows = "".join(
        f'<tr><td>{esc(r["Date"])} ({esc(r["Day"])})</td><td>{r["ExpectedAttendance"]}</td><td>{esc(r["Weather"])}</td><td><b>{esc(r["MenuType"])}</b></td><td>{r["ActualMeals"]}</td><td>{r["TraditionalPrep"]}+{r.get("ReplenishedMeals",0)}</td><td>{r["WasteMeals"]} ({r["WasteKg"]} kg)</td><td><span class="{"pill-green" if r["DataSource"]=="ACTUAL_KITCHEN_LOG" else ("pill-indigo" if r["DataSource"]=="CSV_IMPORT" else "pill-slate")}">{esc(r["DataSource"])}</span></td></tr>'
        for r in reversed(dataset[-15:])
    )
    st.markdown(f'<div class="sp-panel"><div class="sp-title">Database `canteen_logs` with Explicit Data Provenance (Latest 15)</div><table class="sp-table"><thead><tr><th>Date</th><th>Attendance</th><th>Weather</th><th>Menu</th><th>Actual</th><th>Prep+Repl</th><th>Waste</th><th>Data Source</th></tr></thead><tbody>{hrows}</tbody></table></div>', unsafe_allow_html=True)
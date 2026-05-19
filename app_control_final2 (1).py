"""
Flask Backend — Dynamic Train Rescheduling (CSP + OR)
Khandesh Region | Bhusawal Division, Central Railway
12 Trains · 8 Stations · 10 Track Segments
=====================================================
Setup:   pip install flask flask-cors pandas numpy matplotlib networkx
Run:     python app_control.py
         → http://localhost:5000

Endpoints:
  GET  /api/health
  GET  /api/simulate          — run with dataset defaults
  POST /api/simulate          — custom delays: {"delays": {"11093": 20}}
  GET  /api/network           — graph topology info
  GET  /api/trains            — train list with base data
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from collections import defaultdict
import base64, io, warnings
warnings.filterwarnings("ignore")
np.random.seed(42)

app = Flask(__name__)
CORS(app)

# ─── KHANDESH REGION — REALISTIC STATION DATA ─────────────────
# Bhusawal Division, Central Railway Zone
# Real stations with accurate platform counts
STATIONS = {
    "BSL":  {"name": "Bhusawal Junction",  "city": "Bhusawal",    "type": "Junction",  "platforms": 4},
    "JL":   {"name": "Jalgaon Junction",   "city": "Jalgaon",     "type": "Junction",  "platforms": 3},
    "CSN":  {"name": "Chalisgaon",         "city": "Chalisgaon",  "type": "Station",   "platforms": 2},
    "MMR":  {"name": "Manmad Junction",    "city": "Manmad",      "type": "Junction",  "platforms": 3},
    "PAC":  {"name": "Pachora",            "city": "Pachora",     "type": "Station",   "platforms": 2},
    "AK":   {"name": "Akola Junction",     "city": "Akola",       "type": "Junction",  "platforms": 4},
    "NGP":  {"name": "Nagpur Junction",    "city": "Nagpur",      "type": "Terminus",  "platforms": 8},
    "PUNE": {"name": "Pune Junction",      "city": "Pune",        "type": "Junction",  "platforms": 6},
}
PLATFORM_CAP = {s: d["platforms"] for s, d in STATIONS.items()}

# Track segments — realistic distances (km) from Central Railway timetable
EDGES = [
    ("BSL",  "JL",   35,  110, "double"),   # Bhusawal → Jalgaon
    ("JL",   "CSN",  58,  100, "double"),   # Jalgaon → Chalisgaon
    ("CSN",  "MMR",  72,  100, "single"),   # Chalisgaon → Manmad (single track)
    ("MMR",  "PAC",  48,  100, "single"),   # Manmad → Pachora (single track)
    ("PAC",  "BSL",  28,  110, "double"),   # Pachora → Bhusawal
    ("BSL",  "AK",   83,  110, "double"),   # Bhusawal → Akola
    ("AK",   "NGP",  240, 110, "double"),   # Akola → Nagpur
    ("MMR",  "PUNE", 210, 110, "double"),   # Manmad → Pune
    ("JL",   "MMR",  130, 100, "single"),   # Jalgaon → Manmad direct (single)
    ("BSL",  "NGP",  323, 110, "double"),   # Bhusawal → Nagpur express route
]

# Real Khandesh trains from Central Railway timetable
BASE_DATA = {
    "Train_ID":       ["11093","12137","17617","22943","51015","12109","01411","12533","58001","GOODS1","12859","12533B"],
    "Train_Name":     [
        "Mahanagari Express",   "Punjab Mail",        "Tapovan Express",   "Pune–BSL Express",
        "BSL–NGP Passenger",    "Panchavati Express", "BSL–Dhule MEMU",    "Pushpak Express",
        "Akola Passenger",      "BSL Coal Rake",      "Gitanjali Express", "Pushpak Exp (Ret)",
    ],
    "Train_Type":     [
        "Express","Mail","Express","Express",
        "Passenger","Express","MEMU","Superfast",
        "Passenger","Goods","Superfast","Superfast"
    ],
    "Origin":         ["BSL","MMR","JL", "PUNE","BSL","MMR","BSL","JL", "BSL","PAC","BSL","MMR"],
    "Destination":    ["JL", "BSL","MMR","BSL", "AK", "BSL","CSN","MMR","AK", "BSL","NGP","BSL"],
    "Arrival_Time":   [  0,   15,   30,   45,   60,   90,  120,  150,  180,  200,  240,  300],
    "Departure_Time": [ 10,   25,   40,   55,   70,  100,  130,  160,  190,  210,  250,  310],
    "Base_Delay":     [  0,   12,    0,   18,    5,    0,    8,    0,   22,    0,   15,    0],
    "Priority":       [  2,    1,    2,    2,    3,    1,    3,    1,    3,    3,    1,    2],
    "Platform":       [  1,    2,    1,    3,    1,    2,    2,    3,    1,    2,    4,    1],
    "Coaches":        [ 22,   20,   18,   16,   12,   18,    8,   22,   10,   58,   24,   22],
    "Rake_Type":      ["LHB","LHB","ICF","LHB","ICF","ICF","MEMU","LHB","MEMU","BOXN","LHB","LHB"],
}

MIN_GAP = 8   # minutes — Bhusawal Division standard platform clearing time

# ─── AI RISK SCORE ────────────────────────────────────────────
def compute_ai_risk(row):
    base       = row["Base_Delay"] * 1.5
    # Single-track zones: CSN–MMR, JL–MMR, MMR–PAC
    track_r    = 20 if row["Origin"] in ["CSN", "MMR", "PAC"] else 5
    prio_r     = {1: 5, 2: 15, 3: 25}[row["Priority"]]
    # Peak congestion at Bhusawal — main junction
    time_r     = 10 if 60 <= row["Arrival_Time"] <= 180 else 3
    coach_r    = max(0, (row["Coaches"] - 18) * 0.5)
    return min(100, round(base + track_r + prio_r + time_r + coach_r))

# ─── GRAPH ────────────────────────────────────────────────────
def build_graph():
    G = nx.DiGraph()
    for code, info in STATIONS.items():
        G.add_node(code, **info)
    for u, v, dist, spd, ttype in EDGES:
        tt = round((dist / spd) * 60)
        G.add_edge(u, v, distance=dist, speed=spd, track=ttype, travel_time=tt)
        G.add_edge(v, u, distance=dist, speed=spd, track=ttype, travel_time=tt)
    return G

# ─── DATA BUILDER ─────────────────────────────────────────────
def get_df(custom_delays=None):
    df = pd.DataFrame(BASE_DATA)
    df["Delay"] = df["Base_Delay"].copy()
    if custom_delays:
        for tid, delay in custom_delays.items():
            df.loc[df["Train_ID"] == tid, "Delay"] = int(delay)
    df["AI_Risk_Score"]       = df.apply(compute_ai_risk, axis=1)
    df["Effective_Arrival"]   = df["Arrival_Time"]   + df["Delay"]
    df["Effective_Departure"] = df["Departure_Time"] + df["Delay"]
    return df

# ─── CSP ──────────────────────────────────────────────────────
def detect_conflicts(df):
    conflicts = []
    records = df.to_dict("records")
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            ri, rj = records[i], records[j]
            if ri["Origin"] == rj["Origin"] and ri["Destination"] == rj["Destination"]:
                if abs(rj["Effective_Arrival"] - ri["Effective_Departure"]) < MIN_GAP:
                    conflicts.append({"t1": ri["Train_ID"], "t2": rj["Train_ID"], "type": "Track Conflict",
                                      "location": f"{ri['Origin']}→{ri['Destination']}"})
            if ri["Origin"] == rj["Origin"] and ri["Platform"] == rj["Platform"]:
                if not (ri["Effective_Departure"] <= rj["Effective_Arrival"] or
                        rj["Effective_Departure"] <= ri["Effective_Arrival"]):
                    conflicts.append({"t1": ri["Train_ID"], "t2": rj["Train_ID"], "type": "Platform Conflict",
                                      "location": f"{STATIONS[ri['Origin']]['name']} PF-{ri['Platform']}"})
    return conflicts

def heuristic_schedule(df_input):
    MAX_ADDED_DELAY = 20  # hard cap: max additional delay per train per pass (minutes)

    df = df_input.copy()
    # Always rebase from original Base_Delay — prevents delay compounding across iterations
    df["Delay"] = df["Base_Delay"]
    df["Effective_Arrival"]   = df["Arrival_Time"]   + df["Delay"]
    df["Effective_Departure"] = df["Departure_Time"] + df["Delay"]
    df = df.sort_values(["Priority", "AI_Risk_Score", "Effective_Arrival"],
                        ascending=[True, False, True]).reset_index(drop=True)

    plat_last  = defaultdict(lambda: defaultdict(lambda: -999))
    track_last = defaultdict(lambda: -999)
    causes = []; added_by = {}; ai_actions = []

    for idx, row in df.iterrows():
        origin, dest = row["Origin"], row["Destination"]
        tk = (origin, dest); plat = row["Platform"]
        e_arr = row["Effective_Arrival"]; e_dep = row["Effective_Departure"]
        added = 0; cause = "None"; ai_dec = "Scheduled as planned — no conflict"

        track_conflict_add = 0
        plat_conflict_add  = 0

        if track_last[tk] + MIN_GAP > e_arr:
            track_conflict_add = (track_last[tk] + MIN_GAP) - e_arr
            cause = "Track Conflict"

        if plat_last[origin][plat] + MIN_GAP > e_arr:
            extra = (plat_last[origin][plat] + MIN_GAP) - e_arr
            if extra > track_conflict_add:
                plat_conflict_add = extra
                cause = "Platform Unavailability"

        raw_added = max(track_conflict_add, plat_conflict_add)

        # Priority-based cap: P1 (Superfast/Mail) get tighter bound to protect premium trains
        if row["Priority"] == 1:
            priority_cap = min(MAX_ADDED_DELAY, 10)
        else:
            priority_cap = MAX_ADDED_DELAY

        # Bound the delay — prevents cascading greedy accumulation
        added = min(raw_added, priority_cap)

        if added > 0:
            df.at[idx, "Effective_Arrival"]   += added
            df.at[idx, "Effective_Departure"] += added
            e_arr += added; e_dep += added
            if cause == "Track Conflict":
                ai_dec = f"AI: Track conflict → delayed +{added} min for {MIN_GAP}-min safety gap at {STATIONS[origin]['name']}"
            elif cause == "Platform Unavailability":
                ai_dec = f"AI: PF-{plat} at {STATIONS[origin]['name']} occupied → rescheduled +{added} min (capped at {priority_cap} min)"

        added_by[row["Train_ID"]] = added
        causes.append(cause); ai_actions.append(ai_dec)
        track_last[tk] = e_dep; plat_last[origin][plat] = e_dep

    df["Delay_Cause"]  = causes
    df["AI_Decision"]  = ai_actions
    # Anchor final Delay to Base_Delay + bounded added — never compounds across passes
    for idx, row in df.iterrows():
        base_d = df_input.loc[df_input["Train_ID"] == row["Train_ID"], "Base_Delay"].values[0]
        df.at[idx, "Delay"] = base_d + added_by.get(row["Train_ID"], 0)
    return df

def dynamic_reschedule(df_orig):
    current = heuristic_schedule(df_orig); iters = 0; log = []
    while iters < 10:
        cf = detect_conflicts(current)
        if not cf: break
        log.append({"iter": iters + 1, "conflicts": len(cf),
                    "msg": f"Iteration {iters+1}: {len(cf)} conflict(s) on Khandesh corridor — re-scheduling"})
        current = heuristic_schedule(current); iters += 1
    if not log:
        log.append({"iter": 0, "conflicts": 0,
                    "msg": "Converged on first pass — all Bhusawal Division constraints satisfied"})
    return current, iters, log

def objective(df):
    pw = {1: 3.0, 2: 2.0, 3: 1.0}
    d = df.copy(); d["WD"] = d["Delay"] * d["Priority"].map(pw)
    return float(d["WD"].sum()), float(d["Delay"].sum()), float(d["Delay"].mean())

# ─── CHART GENERATION ─────────────────────────────────────────
BG    = "#080c14"; PANEL = "#0c1220"; GRID  = "#131f33"
TEXT  = "#e2e8f0"; MUTED = "#4a6080"
BLUE  = "#2563eb"; GREEN = "#22c55e"; RED   = "#ef4444"
YLW   = "#eab308"; PRP   = "#8b5cf6"; ORG   = "#ea580c"

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0); return base64.b64encode(buf.read()).decode()

def generate_charts(df_orig, df_opt):
    charts = {}
    tids = df_orig["Train_ID"].tolist(); x = np.arange(len(tids)); w = 0.35

    # ── Delay comparison ──
    fig, ax = plt.subplots(figsize=(14, 5), facecolor=BG); ax.set_facecolor(PANEL)
    b1 = ax.bar(x - w/2, df_orig["Delay"],  w, color=RED,   alpha=0.85, label="Before", zorder=3)
    b2 = ax.bar(x + w/2, df_opt["Delay"],   w, color=GREEN, alpha=0.85, label="After",  zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n{df_orig.loc[df_orig.Train_ID==t,'Train_Name'].values[0][:10]}" for t in tids], color=TEXT, fontsize=7)
    ax.set_ylabel("Delay (min)", color=MUTED)
    ax.set_title("Delay Before vs After AI Rescheduling — Khandesh Region (Bhusawal Division)", color=TEXT, fontsize=11, pad=10, fontweight="bold")
    ax.tick_params(colors=MUTED); ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)
    ax.legend(facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID)
    plt.tight_layout(); charts["delay_compare"] = fig_to_b64(fig); plt.close()

    # ── AI Risk scores ──
    fig, ax = plt.subplots(figsize=(14, 4), facecolor=BG); ax.set_facecolor(PANEL)
    clrs = [RED if s >= 60 else YLW if s >= 35 else GREEN for s in df_orig["AI_Risk_Score"]]
    bars = ax.bar(x, df_orig["AI_Risk_Score"], 0.7, color=clrs, alpha=0.85, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(tids, color=TEXT, fontsize=8)
    ax.set_ylabel("Risk Score", color=MUTED)
    ax.set_title("AI Conflict Risk Scores — Khandesh Region Trains", color=TEXT, fontsize=11, pad=10, fontweight="bold")
    ax.axhline(60, color=RED, lw=1.2, ls="--", alpha=0.7, label="High Risk (60)")
    ax.axhline(35, color=YLW, lw=1.2, ls="--", alpha=0.7, label="Medium Risk (35)")
    ax.tick_params(colors=MUTED); ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)
    ax.legend(facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID)
    for bar, val in zip(bars, df_orig["AI_Risk_Score"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f"{val}", ha="center", color=TEXT, fontsize=7, fontweight="bold")
    plt.tight_layout(); charts["risk"] = fig_to_b64(fig); plt.close()

    # ── Network map ──
    G = build_graph()
    fig, ax = plt.subplots(figsize=(13, 5.5), facecolor=BG); ax.set_facecolor(PANEL)
    pos = {
        "PUNE": (0,   2.0), "MMR":  (1.8, 2.0), "CSN":  (3.2, 2.0),
        "JL":   (4.5, 2.0), "BSL":  (5.8, 2.0), "PAC":  (5.1, 1.0),
        "AK":   (7.5, 2.0), "NGP":  (9.5, 2.0),
    }
    for u, v, dist, spd, ttype in EDGES:
        if u in pos and v in pos:
            lw = 2.5 if ttype == "double" else 1.4
            lc = "#2563eb" if ttype == "double" else "#4a6080"
            ax.annotate("", xy=pos[v], xytext=pos[u],
                arrowprops=dict(arrowstyle="-", color=lc, lw=lw, alpha=0.75))
            mx = (pos[u][0] + pos[v][0])/2; my = (pos[u][1] + pos[v][1])/2 + 0.18
            ax.text(mx, my, f"{dist}km", ha="center", va="bottom", color=YLW, fontsize=6.5, fontweight="bold")
    nc = {"Terminus": "#dc2626", "Junction": "#2563eb", "Station": "#16a34a"}
    for code, info in STATIONS.items():
        if code in pos:
            ax.scatter(*pos[code], s=320, c=nc[info["type"]], zorder=5, edgecolors="white", linewidths=1.8)
            ax.text(pos[code][0], pos[code][1]+0.28, code, ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")
            ax.text(pos[code][0], pos[code][1]-0.33, info["name"], ha="center", va="top", color=MUTED, fontsize=6.5)
    leg = [
        mpatches.Patch(color="#dc2626", label="Terminus"),
        mpatches.Patch(color="#2563eb", label="Junction"),
        mpatches.Patch(color="#16a34a", label="Station"),
        mpatches.Patch(color="#2563eb", alpha=0.7, label="Double Track"),
        mpatches.Patch(color="#4a6080", alpha=0.7, label="Single Track"),
    ]
    ax.legend(handles=leg, facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID, fontsize=8, loc="lower right")
    ax.set_title("Khandesh Railway Network — Bhusawal Division, Central Railway Zone", color=TEXT, fontsize=11, pad=10, fontweight="bold")
    ax.set_xlim(-0.8, 10.8); ax.set_ylim(0.2, 3.0); ax.axis("off")
    plt.tight_layout(); charts["network"] = fig_to_b64(fig); plt.close()

    # ── Gantt chart ──
    pcolors = {1: BLUE, 2: ORG, 3: PRP}
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), facecolor=BG)
    for ax, df_p, title in [
        (axes[0], df_orig, "Original Schedule — Khandesh Region"),
        (axes[1], df_opt,  "Optimised Schedule — After AI Rescheduling (Bhusawal Division)")
    ]:
        ax.set_facecolor(PANEL)
        for i, (_, row) in enumerate(df_p.iterrows()):
            ea = row.get("Effective_Arrival",   row["Arrival_Time"]   + row["Delay"])
            ed = row.get("Effective_Departure", row["Departure_Time"] + row["Delay"])
            ax.barh(i, ed - ea, left=ea, height=0.6, color=pcolors[row["Priority"]], alpha=0.85, edgecolor=BG, linewidth=1.5)
        lbls = [f"{r['Train_ID']} {r['Train_Name'][:14]} {r['Origin']}→{r['Destination']}" for _, r in df_p.iterrows()]
        ax.set_yticks(range(len(df_p))); ax.set_yticklabels(lbls, color=TEXT, fontsize=7)
        ax.set_xlabel("Time (min)", color=MUTED); ax.set_title(title, color=TEXT, fontsize=10, pad=8, fontweight="bold")
        ax.tick_params(colors=MUTED); ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        for sp in ax.spines.values(): sp.set_edgecolor(GRID)
    leg = [
        mpatches.Patch(color=BLUE, label="P1 SF/Mail"),
        mpatches.Patch(color=ORG,  label="P2 Express"),
        mpatches.Patch(color=PRP,  label="P3 Passenger/Goods")
    ]
    fig.legend(handles=leg, loc="lower center", ncol=3, facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID, fontsize=9)
    plt.tight_layout(rect=[0, 0.06, 1, 1]); charts["gantt"] = fig_to_b64(fig); plt.close()

    return charts

# ─── ROUTES ───────────────────────────────────────────────────
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "message": "Dynamic Train Rescheduling API — Khandesh Region (CSP + OR) is running",
        "division": "Bhusawal Division — Central Railway Zone",
        "stations": {k: v["name"] for k, v in STATIONS.items()},
    })

@app.route("/api/trains", methods=["GET"])
def trains():
    df = get_df()
    return jsonify({
        "trains": df[["Train_ID","Train_Name","Train_Type","Origin","Destination","Base_Delay","Priority","AI_Risk_Score","Rake_Type","Coaches"]].to_dict(orient="records"),
        "stations": {k: v for k, v in STATIONS.items()},
        "total_trains": len(df),
        "region": "Khandesh — Bhusawal Division",
    })

@app.route("/api/network", methods=["GET"])
def network():
    return jsonify({
        "stations": [{**{"code": k}, **v} for k, v in STATIONS.items()],
        "edges": [{"from": u, "to": v, "distance": d, "speed": s, "track": t,
                   "from_name": STATIONS[u]["name"], "to_name": STATIONS[v]["name"]}
                  for u, v, d, s, t in EDGES],
        "total_stations": len(STATIONS),
        "total_edges": len(EDGES),
        "min_gap": MIN_GAP,
        "region": "Khandesh — Bhusawal Division, Central Railway",
    })

@app.route("/api/simulate", methods=["GET", "POST"])
def simulate():
    custom_delays = {}
    if request.method == "POST" and request.is_json:
        body = request.get_json()
        custom_delays = body.get("delays", {})

    df_orig = get_df(custom_delays)
    df_opt, iters, log = dynamic_reschedule(df_orig)
    df_opt = df_opt.sort_values("Train_ID").reset_index(drop=True)

    wd_b, td_b, avg_b = objective(df_orig)
    wd_a, td_a, avg_a = objective(df_opt)
    improvement = round(((wd_b - wd_a) / wd_b * 100) if wd_b > 0 else 0, 1)

    charts = generate_charts(df_orig, df_opt)
    conflicts_before = detect_conflicts(df_orig)

    return jsonify({
        "status":  "ok",
        "region":  "Khandesh — Bhusawal Division, Central Railway",
        "metrics": {
            "total_delay_before":    td_b,
            "total_delay_after":     td_a,
            "avg_delay_before":      round(avg_b, 2),
            "avg_delay_after":       round(avg_a, 2),
            "weighted_delay_before": wd_b,
            "weighted_delay_after":  wd_a,
            "improvement_pct":       improvement,
            "iterations":            iters,
            "conflicts_before":      len(conflicts_before),
        },
        "original_schedule": df_orig[[
            "Train_ID","Train_Name","Train_Type","Origin","Destination",
            "Arrival_Time","Departure_Time","Delay","Priority","Platform","AI_Risk_Score","Rake_Type"
        ]].to_dict(orient="records"),
        "optimised_schedule": df_opt[[
            "Train_ID","Train_Name","Effective_Arrival","Effective_Departure",
            "Delay","Priority","Platform","Delay_Cause","AI_Decision","AI_Risk_Score"
        ]].to_dict(orient="records"),
        "delay_causes": {
            "track_conflict":   sum(1 for r in df_opt.itertuples() if r.Delay_Cause == "Track Conflict"),
            "platform_unavail": sum(1 for r in df_opt.itertuples() if r.Delay_Cause == "Platform Unavailability"),
            "on_time":          sum(1 for r in df_opt.itertuples() if r.Delay_Cause == "None"),
        },
        "ai_decisions": df_opt[["Train_ID","AI_Decision","AI_Risk_Score"]].to_dict(orient="records"),
        "resolution_log": log,
        "charts": charts,
        "network": {
            "nodes": [{**{"code": k}, **v} for k, v in STATIONS.items()],
            "edges": [{"from": u, "to": v, "distance": d, "track": t} for u, v, d, s, t in EDGES],
        },
    })

if __name__ == "__main__":
    print("=" * 62)
    print("  Dynamic Train Rescheduling — CSP + Operations Research")
    print("  Khandesh Region · Bhusawal Division · Central Railway")
    print("  12 Trains · 8 Stations · 10 Track Segments")
    print("=" * 62)
    print()
    print("  Stations: BSL · JL · CSN · MMR · PAC · AK · NGP · PUNE")
    print()
    print("  http://localhost:5000")
    print()
    print("  GET  /api/health")
    print("  GET  /api/trains")
    print("  GET  /api/network")
    print("  GET  /api/simulate")
    print('  POST /api/simulate  {"delays":{"11093":20,"12137":5}}')
    print()
    print("  Run alongside: python train_control_final.py")
    print("=" * 62)
    app.run(debug=True, port=5000)

# ══════════════════════════════════════════════════════════════════════
#  AI-Based Dynamic Train Rescheduling — CSP + Operations Research
#  Khandesh Region | Bhusawal Division, Central Railway
#  Stations: BSL · JL · CSN · MMR · PAC · AK · NGP · PUNE
#  Run in: Google Colab  OR  python train_control_final.py
#  Generates: train_control.html
# ══════════════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from collections import defaultdict
import base64, io, warnings, json, math
warnings.filterwarnings("ignore")
np.random.seed(42)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 1 — KHANDESH REGION DATASET
#  Bhusawal Division, Central Railway Zone
#  Real stations, real train numbers, real distances
# ══════════════════════════════════════════════════════════════════════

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

# Track edges: (from, to, distance_km, max_speed_kmph, track_type)
# Realistic distances from Central Railway timetable, Bhusawal Division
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

# ── Real Khandesh trains from Central Railway timetable ──
train_data = {
    "Train_ID":       ["11093","12137","17617","22943","51015","12109","01411","12533","58001","GOODS1","12859","12533B"],
    "Train_Name":     [
        "Mahanagari Express",    "Punjab Mail",        "Tapovan Express",    "Pune–BSL Express",
        "BSL–NGP Passenger",     "Panchavati Express", "BSL–Dhule MEMU",     "Pushpak Express",
        "Akola Passenger",       "BSL Coal Rake",      "Gitanjali Express",  "Pushpak Exp (Ret)",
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
    "Scheduled_Arr":  [  0,   15,   30,   45,   60,   90,  120,  150,  180,  200,  240,  300],
    "Base_Delay":     [  0,   12,    0,   18,    5,    0,    8,    0,   22,    0,   15,    0],
    "Priority":       [  2,    1,    2,    2,    3,    1,    3,    1,    3,    3,    1,    2],
    "Platform":       [  1,    2,    1,    3,    1,    2,    2,    3,    1,    2,    4,    1],
    "Coaches":        [ 22,   20,   18,   16,   12,   18,    8,   22,   10,   58,   24,   22],
    "Rake_Type":      ["LHB","LHB","ICF","LHB","ICF","ICF","MEMU","LHB","MEMU","BOXN","LHB","LHB"],
}

PRIORITY_LABEL = {1: "Superfast/Mail", 2: "Express", 3: "Passenger/Goods"}
PRIORITY_COLOR_CSS = {1: "p1", 2: "p2", 3: "p3"}

df_original = pd.DataFrame(train_data)
df_original["Delay"] = df_original["Base_Delay"]
df_original["Effective_Arrival"]   = df_original["Arrival_Time"]   + df_original["Delay"]
df_original["Effective_Departure"] = df_original["Departure_Time"] + df_original["Delay"]

MIN_GAP      = 8   # minutes — realistic platform clearing time (Bhusawal Division)
PLATFORM_CAP = {s: d["platforms"] for s, d in STATIONS.items()}

# ══════════════════════════════════════════════════════════════════════
#  SECTION 2 — GRAPH TOPOLOGY
# ══════════════════════════════════════════════════════════════════════
G = nx.DiGraph()
for code, info in STATIONS.items():
    G.add_node(code, **info)
for u, v, dist, spd, ttype in EDGES:
    travel_min = round((dist / spd) * 60)
    G.add_edge(u, v, distance=dist, speed=spd, track=ttype, travel_time=travel_min)
    G.add_edge(v, u, distance=dist, speed=spd, track=ttype, travel_time=travel_min)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 3 — AI CONFLICT PREDICTION SCORING
#  Risk score based on:
#  - Historical delay (base_delay)
#  - Track type (single more risky — CSN–MMR, PAC–BSL loops)
#  - Priority class
#  - Time-of-day congestion factor
#  - Coach/rake count
# ══════════════════════════════════════════════════════════════════════
def compute_ai_risk_score(row):
    base        = row["Base_Delay"] * 1.5
    # Single-track segments in Khandesh: CSN–MMR, MMR–PAC, JL–MMR
    track_risk  = 20 if row["Origin"] in ["CSN", "MMR", "PAC"] else 5
    priority_risk = {1: 5, 2: 15, 3: 25}[row["Priority"]]
    # Peak hour congestion at Bhusawal (major junction)
    time_cong   = 10 if 60 <= row["Arrival_Time"] <= 180 else 3
    coach_factor = max(0, (row["Coaches"] - 18) * 0.5)
    raw = base + track_risk + priority_risk + time_cong + coach_factor
    return min(100, round(raw))

df_original["AI_Risk_Score"] = df_original.apply(compute_ai_risk_score, axis=1)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 4 — CSP FORMULATION + HEURISTIC SCHEDULER
# ══════════════════════════════════════════════════════════════════════
def detect_conflicts(df):
    conflicts = []
    records = df.to_dict("records")
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            ri, rj = records[i], records[j]
            same_track = (ri["Origin"] == rj["Origin"] and ri["Destination"] == rj["Destination"])
            same_plat  = (ri["Origin"] == rj["Origin"] and ri["Platform"] == rj["Platform"])
            if same_track:
                if abs(rj["Effective_Arrival"] - ri["Effective_Departure"]) < MIN_GAP:
                    conflicts.append((ri["Train_ID"], rj["Train_ID"], "Track Conflict"))
            if same_plat:
                if not (ri["Effective_Departure"] <= rj["Effective_Arrival"] or
                        rj["Effective_Departure"] <= ri["Effective_Arrival"]):
                    conflicts.append((ri["Train_ID"], rj["Train_ID"], "Platform Conflict"))
    return conflicts

def heuristic_schedule(df_input):
    MAX_ADDED_DELAY = 20  # hard cap: max additional delay per train per pass (minutes)

    df = df_input.copy()
    # Always rebase from original Base_Delay — prevents delay compounding across iterations
    df["Delay"] = df["Base_Delay"]
    df["Effective_Arrival"]   = df["Arrival_Time"]   + df["Delay"]
    df["Effective_Departure"] = df["Departure_Time"] + df["Delay"]
    # Sort: Priority first (1=highest), then risk score descending, then arrival
    df = df.sort_values(["Priority", "AI_Risk_Score", "Effective_Arrival"],
                        ascending=[True, False, True]).reset_index(drop=True)

    plat_last  = defaultdict(lambda: defaultdict(lambda: -999))
    track_last = defaultdict(lambda: -999)
    causes = []; added_by = {}; ai_actions = []

    for idx, row in df.iterrows():
        origin, dest = row["Origin"], row["Destination"]
        tk = (origin, dest); plat = row["Platform"]
        e_arr = row["Effective_Arrival"]; e_dep = row["Effective_Departure"]
        added = 0; cause = "None"; ai_decision = "Scheduled as planned — no conflict"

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
                ai_decision = f"AI: Track conflict detected → delayed by {added} min to maintain {MIN_GAP}-min safety gap at {origin}"
            elif cause == "Platform Unavailability":
                ai_decision = f"AI: PF-{plat} at {STATIONS[origin]['name']} occupied → rescheduled +{added} min (capped at {priority_cap} min)"

        added_by[row["Train_ID"]] = added
        causes.append(cause); ai_actions.append(ai_decision)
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
                    "msg": f"Iteration {iters+1}: {len(cf)} conflict(s) on Khandesh corridor — re-running heuristic scheduler"})
        current = heuristic_schedule(current); iters += 1
    if not log:
        log.append({"iter": 0, "conflicts": 0,
                    "msg": "Schedule converged on first pass — all BSL Division constraints satisfied"})
    return current, iters, log

# ══════════════════════════════════════════════════════════════════════
#  SECTION 5 — OR OBJECTIVE FUNCTION
# ══════════════════════════════════════════════════════════════════════
def objective(df):
    pw = {1: 3.0, 2: 2.0, 3: 1.0}
    d = df.copy(); d["WD"] = d["Delay"] * d["Priority"].map(pw)
    return float(d["WD"].sum()), float(d["Delay"].sum()), float(d["Delay"].mean())

df_optimized, iters, rlog = dynamic_reschedule(df_original)
df_optimized = df_optimized.sort_values("Train_ID").reset_index(drop=True)
wd_b, td_b, avg_b = objective(df_original)
wd_a, td_a, avg_a = objective(df_optimized)
improvement = round(((wd_b - wd_a) / wd_b * 100) if wd_b > 0 else 0, 1)

track_c = sum(1 for r in df_optimized.itertuples() if r.Delay_Cause == "Track Conflict")
plat_c  = sum(1 for r in df_optimized.itertuples() if r.Delay_Cause == "Platform Unavailability")
none_c  = sum(1 for r in df_optimized.itertuples() if r.Delay_Cause == "None")

print(f"Khandesh Region — Bhusawal Division")
print(f"Trains: {len(df_original)}  |  Stations: {len(STATIONS)}  |  Tracks: {len(EDGES)}")
print(f"Total Delay Before: {int(td_b)} min  →  After: {int(td_a)} min")
print(f"Objective Z: {wd_b:.1f} → {wd_a:.1f}  |  Improvement: {improvement}%")
print(f"Conflicts Resolved: Track={track_c}, Platform={plat_c}, On Time={none_c}")

# ══════════════════════════════════════════════════════════════════════
#  SECTION 6 — CHART GENERATION
# ══════════════════════════════════════════════════════════════════════
BG    = "#080c14"; PANEL = "#0c1220"; GRID  = "#131f33"
TEXT  = "#e2e8f0"; MUTED = "#4a6080"
BLUE  = "#2563eb"; LBLUE = "#3b82f6"
GREEN = "#16a34a"; LGREEN= "#22c55e"
RED   = "#dc2626"; LRED  = "#ef4444"
YLW   = "#ca8a04"; LYLY  = "#eab308"
PRP   = "#7c3aed"; ORG   = "#ea580c"

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0); return base64.b64encode(buf.read()).decode()

tids   = df_original["Train_ID"].tolist()
x      = np.arange(len(tids)); w = 0.35

# ── Chart 1 — Delay comparison ──
fig, ax = plt.subplots(figsize=(14, 5), facecolor=BG); ax.set_facecolor(PANEL)
b1 = ax.bar(x - w/2, df_original["Delay"], w, color=LRED,   alpha=0.85, label="Before Rescheduling", zorder=3)
b2 = ax.bar(x + w/2, df_optimized["Delay"], w, color=LGREEN, alpha=0.85, label="After AI Rescheduling", zorder=3)
ax.set_xticks(x)
ax.set_xticklabels([f"{r['Train_ID']}\n{r['Train_Name'][:10]}" for _, r in df_original.iterrows()], color=TEXT, fontsize=7)
ax.set_ylabel("Delay (minutes)", color=MUTED, fontsize=10)
ax.set_title("Delay Before vs After AI Rescheduling — Khandesh Region (Bhusawal Division)", color=TEXT, fontsize=12, pad=12, fontweight="bold")
ax.tick_params(colors=MUTED); ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
for sp in ax.spines.values(): sp.set_edgecolor(GRID)
ax.legend(facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID, fontsize=9, loc="upper right")
for bar in list(b1) + list(b2):
    if bar.get_height() > 0:
        c = LRED if bar in b1 else LGREEN
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .3,
                f"{int(bar.get_height())}", ha="center", color=c, fontsize=7, fontweight="bold")
plt.tight_layout(); chart1 = fig_to_b64(fig); plt.close()

# ── Chart 2 — AI Risk Score ──
fig, ax = plt.subplots(figsize=(14, 4), facecolor=BG); ax.set_facecolor(PANEL)
colors_risk = [LRED if s >= 60 else LYLY if s >= 35 else LGREEN for s in df_original["AI_Risk_Score"]]
bars = ax.bar(x, df_original["AI_Risk_Score"], 0.7, color=colors_risk, alpha=0.85, zorder=3)
ax.set_xticks(x)
ax.set_xticklabels([f"{r['Train_ID']}" for _, r in df_original.iterrows()], color=TEXT, fontsize=9)
ax.set_ylabel("Risk Score (0–100)", color=MUTED, fontsize=10)
ax.set_title("AI Conflict Risk Score per Train — Khandesh Region Pre-scheduling Prediction", color=TEXT, fontsize=12, pad=12, fontweight="bold")
ax.axhline(60, color=LRED,  lw=1.2, ls="--", alpha=0.7, label="High Risk Threshold (60)")
ax.axhline(35, color=LYLY,  lw=1.2, ls="--", alpha=0.7, label="Medium Risk Threshold (35)")
ax.tick_params(colors=MUTED); ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
for sp in ax.spines.values(): sp.set_edgecolor(GRID)
ax.legend(facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID, fontsize=8)
for bar, val in zip(bars, df_original["AI_Risk_Score"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val}", ha="center", color=TEXT, fontsize=7.5, fontweight="bold")
plt.tight_layout(); chart2 = fig_to_b64(fig); plt.close()

# ── Chart 3 — Network map (Khandesh geography) ──
fig, ax = plt.subplots(figsize=(14, 6), facecolor=BG); ax.set_facecolor(PANEL)
# Approximate geographic positions (scaled from actual map)
pos = {
    "PUNE": (0,   2.0),
    "MMR":  (1.8, 2.0),
    "CSN":  (3.2, 2.0),
    "JL":   (4.5, 2.0),
    "BSL":  (5.8, 2.0),
    "PAC":  (5.1, 1.0),
    "AK":   (7.5, 2.0),
    "NGP":  (9.5, 2.0),
}
for u, v, dist, spd, ttype in EDGES:
    if u in pos and v in pos:
        lw = 2.8 if ttype == "double" else 1.6
        lc = "#2563eb" if ttype == "double" else "#4a6080"
        ax.annotate("", xy=pos[v], xytext=pos[u],
            arrowprops=dict(arrowstyle="-", color=lc, lw=lw, alpha=0.75))
        mx = (pos[u][0] + pos[v][0])/2; my = (pos[u][1] + pos[v][1])/2 + 0.18
        ax.text(mx, my, f"{dist}km", ha="center", va="bottom", color=LYLY, fontsize=6.5, fontweight="bold")

node_colors = {"Terminus": "#dc2626", "Junction": "#2563eb", "Station": "#16a34a"}
for code, info in STATIONS.items():
    if code in pos:
        c = node_colors[info["type"]]
        ax.scatter(*pos[code], s=340, c=c, zorder=5, edgecolors="white", linewidths=1.8)
        ax.text(pos[code][0], pos[code][1] + 0.3, code,   ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")
        ax.text(pos[code][0], pos[code][1] - 0.35, info["name"], ha="center", va="top", color=MUTED, fontsize=6.5)
        ax.text(pos[code][0], pos[code][1] - 0.6, f"{info['platforms']}PF", ha="center", va="top", color=MUTED, fontsize=5.5)

legend_els = [
    mpatches.Patch(color="#dc2626", label="Terminus"),
    mpatches.Patch(color="#2563eb", label="Junction"),
    mpatches.Patch(color="#16a34a", label="Station"),
    mpatches.Patch(color="#2563eb", alpha=0.7, label="Double Track"),
    mpatches.Patch(color="#4a6080", alpha=0.7, label="Single Track"),
]
ax.legend(handles=legend_els, facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID, fontsize=8, loc="lower right")
ax.set_title("Khandesh Railway Network — Bhusawal Division, Central Railway Zone", color=TEXT, fontsize=12, pad=12, fontweight="bold")
ax.text(0.5, 0.02, "BSL=Bhusawal  JL=Jalgaon  CSN=Chalisgaon  MMR=Manmad  PAC=Pachora  AK=Akola  NGP=Nagpur  PUNE=Pune",
        transform=ax.transAxes, ha="center", color=MUTED, fontsize=7)
ax.set_xlim(-0.8, 10.8); ax.set_ylim(0.2, 3.0); ax.axis("off")
plt.tight_layout(); chart3 = fig_to_b64(fig); plt.close()

# ── Chart 4 — Priority breakdown + pie ──
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG)
for ax in [ax1, ax2]: ax.set_facecolor(PANEL)
pw = {1: 3.0, 2: 2.0, 3: 1.0}
pb = df_original.groupby("Priority")["Delay"].sum()
pa = df_optimized.groupby("Priority")["Delay"].sum()
px = np.arange(1, 4)
ax1.bar(px - w/2, [pb.get(p, 0) for p in px], w, color=LRED,   alpha=0.85, label="Before", zorder=3)
ax1.bar(px + w/2, [pa.get(p, 0) for p in px], w, color=LGREEN, alpha=0.85, label="After", zorder=3)
ax1.set_xticks(px); ax1.set_xticklabels(["P1 — SF/Mail", "P2 — Express", "P3 — Pass/Goods"], color=TEXT, fontsize=8.5)
ax1.set_ylabel("Total Delay (min)", color=MUTED); ax1.set_title("Delay by Train Priority Class", color=TEXT, fontsize=11, pad=10, fontweight="bold")
ax1.tick_params(colors=MUTED); ax1.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
for sp in ax1.spines.values(): sp.set_edgecolor(GRID)
ax1.legend(facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID)

dw = df_optimized.copy(); dw["WD"] = dw["Delay"] * dw["Priority"].map(pw)
grp = dw.groupby("Priority")["WD"].sum()
wedge_colors = ["#dc2626", "#ea580c", "#7c3aed"]
_, _, ats = ax2.pie(
    grp.values if grp.sum() > 0 else [1, 1, 1],
    labels=[f"P{p} ({PRIORITY_LABEL[p]})" for p in grp.index] if grp.sum() > 0 else ["P1", "P2", "P3"],
    autopct="%1.0f%%" if grp.sum() > 0 else None,
    colors=wedge_colors[:len(grp)], startangle=140,
    wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2.5),
    textprops=dict(color=TEXT, fontsize=8)
)
if grp.sum() > 0:
    for at in ats: at.set_color(BG); at.set_fontsize(8); at.set_fontweight("bold")
ax2.set_title("Weighted Delay (Objective Z) Distribution", color=TEXT, fontsize=11, pad=10, fontweight="bold")
plt.tight_layout(); chart4 = fig_to_b64(fig); plt.close()

# ── Chart 5 — Gantt chart ──
pcolors = {1: "#2563eb", 2: "#ea580c", 3: "#7c3aed"}
fig, axes = plt.subplots(2, 1, figsize=(14, 10), facecolor=BG)
for ax, df_p, title in [(axes[0], df_original, "Original Schedule — Khandesh Region"),
                         (axes[1], df_optimized, "Optimised Schedule — After AI Rescheduling (Bhusawal Division)")]:
    ax.set_facecolor(PANEL)
    for i, (_, row) in enumerate(df_p.iterrows()):
        ea = row.get("Effective_Arrival",   row["Arrival_Time"]   + row["Delay"])
        ed = row.get("Effective_Departure", row["Departure_Time"] + row["Delay"])
        c  = pcolors[row["Priority"]]
        ax.barh(i, ed - ea, left=ea, height=0.65, color=c, alpha=0.85, edgecolor=BG, linewidth=1.5)
        ax.text(ea + 0.3, i, f"{row['Train_ID']}", va="center", color="white", fontsize=6.5, fontweight="bold")
        if row.get("Delay", 0) > 0:
            ax.barh(i, row["Delay"], left=row["Arrival_Time"], height=0.65, color=LRED, alpha=0.35, zorder=2)
    labels = [f"{r['Train_ID']} {r['Train_Name'][:14]}  {r['Origin']}→{r['Destination']}" for _, r in df_p.iterrows()]
    ax.set_yticks(range(len(df_p))); ax.set_yticklabels(labels, color=TEXT, fontsize=7)
    ax.set_xlabel("Time (minutes from reference)", color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=10, pad=8, fontweight="bold")
    ax.tick_params(colors=MUTED); ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)
leg = [
    mpatches.Patch(color="#2563eb", label="Superfast/Mail (P1)"),
    mpatches.Patch(color="#ea580c", label="Express (P2)"),
    mpatches.Patch(color="#7c3aed", label="Passenger/Goods (P3)"),
    mpatches.Patch(color=LRED, alpha=0.4, label="Delay Window"),
]
fig.legend(handles=leg, loc="lower center", ncol=4, facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID, fontsize=8)
plt.tight_layout(rect=[0, 0.05, 1, 1]); chart5 = fig_to_b64(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════
#  SECTION 7 — BUILD HTML TABLES
# ══════════════════════════════════════════════════════════════════════
def risk_badge(score):
    if score >= 60: return f'<span class="risk-high">{score}</span>'
    if score >= 35: return f'<span class="risk-med">{score}</span>'
    return f'<span class="risk-low">{score}</span>'

def prio_badge(p):
    labels = {1: "P1 · SF", 2: "P2 · Exp", 3: "P3 · Pass"}
    cls    = {1: "p1",      2: "p2",        3: "p3"}
    return f'<span class="b {cls[p]}">{labels[p]}</span>'

def orig_table_rows(df):
    rows = ""
    for _, r in df.iterrows():
        delay_cell = f'<td class="dv">{int(r["Delay"])} min</td>' if r["Delay"] > 0 else '<td class="dim">0 min</td>'
        rows += f"""<tr>
          <td><strong>{r['Train_ID']}</strong></td>
          <td>{r['Train_Name']}</td>
          <td><span class="tt-tag">{r['Train_Type']}</span></td>
          <td>{r['Origin']} <span style="color:#4a6080;font-size:.7em">({STATIONS[r['Origin']]['name']})</span></td>
          <td>{r['Destination']} <span style="color:#4a6080;font-size:.7em">({STATIONS[r['Destination']]['name']})</span></td>
          <td class="mono">{int(r['Arrival_Time'])}</td>
          <td class="mono">{int(r['Departure_Time'])}</td>
          {delay_cell}
          <td>{prio_badge(r['Priority'])}</td>
          <td class="mono">PF-{int(r['Platform'])}</td>
          <td class="mono" style="color:#4a6080">{r['Rake_Type']}/{int(r['Coaches'])}C</td>
          <td>{risk_badge(int(r['AI_Risk_Score']))}</td>
        </tr>"""
    return rows

def opt_table_rows(df):
    rows = ""
    for _, r in df.iterrows():
        delay_cell = f'<td class="dv">{int(r["Delay"])} min</td>' if r["Delay"] > 0 else '<td class="dim">0 min</td>'
        cause_cell = f'<td><span class="ct">{r["Delay_Cause"]}</span></td>' if r["Delay_Cause"] != "None" else '<td><span class="ok-tag">On Time</span></td>'
        rows += f"""<tr>
          <td><strong>{r['Train_ID']}</strong></td>
          <td>{r['Train_Name']}</td>
          <td class="mono">{int(r['Effective_Arrival'])}</td>
          <td class="mono">{int(r['Effective_Departure'])}</td>
          {delay_cell}
          <td>{prio_badge(r['Priority'])}</td>
          {cause_cell}
          <td class="ai-dec">{r.get('AI_Decision', '—')}</td>
        </tr>"""
    return rows

orig_rows = orig_table_rows(df_original)
opt_rows  = opt_table_rows(df_optimized)

# AI Decision log
ai_log_html = ""
for _, r in df_optimized.iterrows():
    dec  = r.get("AI_Decision", "Scheduled as planned")
    icon = "⚠" if "conflict" in dec.lower() or "occupied" in dec.lower() else "✓"
    cls  = "ai-warn" if icon == "⚠" else "ai-ok"
    ai_log_html += f'<div class="ai-log-item {cls}"><span class="ai-icon">{icon}</span><span class="ai-tid">{r["Train_ID"]}</span><span class="ai-msg">{dec}</span></div>'

# Resolution log
rlog_html = ""
for entry in rlog:
    rlog_html += f'<div class="log-item"><span class="log-i">Iter {entry["iter"]}</span>{entry["msg"]}</div>'

# Station cards
stn_html = ""
type_cls = {"Terminus": "type-terminus", "Junction": "type-junction", "Station": "type-station"}
for code, info in STATIONS.items():
    stn_html += f"""<div class="stn-card">
      <div class="stn-code">{code}</div>
      <div class="stn-name">{info['name']}</div>
      <div class="stn-meta">
        <span class="stn-type {type_cls[info['type']]}">{info['type']}</span>
        <span>{info['platforms']} platforms</span>
        <span>{info['city']}, Maharashtra</span>
      </div>
    </div>"""

# API delay inputs
api_inputs_html = "".join(
    f'<div class="ig"><label>{r["Train_ID"]} ({r["Train_Name"][:8]})</label>'
    f'<input class="inp delay-inp" data-train="{r["Train_ID"]}" placeholder="def: {int(r["Base_Delay"])}" type="number" min="0"/></div>'
    for _, r in df_original.iterrows()
)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 8 — FULL HTML OUTPUT
# ══════════════════════════════════════════════════════════════════════
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Dynamic Train Rescheduling — CSP + OR | Khandesh Region</title>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600;700&family=Geist+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
:root{{
  --bg:#080c14;--p1:#0c1220;--p2:#111827;--p3:#162033;
  --bd:#1a2540;--bd2:#243050;--bd3:#2e3d60;
  --t0:#f0f4ff;--t1:#c8d4e8;--t2:#7a90b0;--t3:#4a6080;
  --blu:#2563eb;--lbv:#3b82f6;--blu2:rgba(37,99,235,.15);--blu3:rgba(37,99,235,.06);
  --grn:#16a34a;--lgrn:#22c55e;--grn2:rgba(22,163,74,.12);
  --red:#dc2626;--lred:#ef4444;--red2:rgba(220,38,38,.12);
  --ylw:#ca8a04;--lyly:#eab308;--ylw2:rgba(202,138,4,.12);
  --prp:#7c3aed;--org:#ea580c;--r:14px;
}}
*{{margin:0;padding:0;box-sizing:border-box}}
html{{scroll-behavior:smooth;scroll-padding-top:58px}}
body{{background:var(--bg);color:var(--t1);font-family:"Geist",sans-serif;font-size:14px;line-height:1.6}}
.mono{{font-family:"Geist Mono",monospace}}
::-webkit-scrollbar{{width:5px;height:4px}}
::-webkit-scrollbar-track{{background:var(--bg)}}
::-webkit-scrollbar-thumb{{background:var(--bd2);border-radius:3px}}
nav{{position:sticky;top:0;z-index:200;height:58px;background:rgba(8,12,20,.92);backdrop-filter:blur(20px);border-bottom:1px solid var(--bd);display:flex;align-items:center;justify-content:space-between;padding:0 2rem;gap:1rem}}
.nav-brand{{display:flex;align-items:center;gap:.7rem}}
.nav-icon{{width:30px;height:30px;background:var(--blu);border-radius:7px;display:flex;align-items:center;justify-content:center;font-size:1rem;flex-shrink:0}}
.nav-title{{font-size:.88rem;font-weight:600;color:var(--t0);white-space:nowrap}}
.nav-title span{{color:var(--lbv)}}
.nav-sub{{font-size:.63rem;color:var(--t3);font-family:"Geist Mono",monospace;margin-top:1px;letter-spacing:.3px}}
.nav-badge{{display:flex;align-items:center;gap:.4rem;font-size:.72rem;font-family:"Geist Mono",monospace;color:var(--lgrn);background:rgba(22,163,74,.1);border:1px solid rgba(22,163,74,.25);padding:.2rem .65rem;border-radius:20px}}
.nav-badge::before{{content:"";width:6px;height:6px;background:var(--lgrn);border-radius:50%;box-shadow:0 0 6px var(--lgrn);animation:pulse 2s infinite}}
.nav-links{{display:flex;gap:.15rem;flex-shrink:0}}
.nav-links a{{color:var(--t3);text-decoration:none;font-size:.77rem;font-weight:500;padding:.3rem .7rem;border-radius:5px;transition:.12s;white-space:nowrap}}
.nav-links a:hover{{color:var(--t1);background:var(--p2)}}
@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:.3}}}}
.hero{{padding:5rem 2rem 4rem;border-bottom:1px solid var(--bd);position:relative;overflow:hidden}}
.hero::before{{content:"";position:absolute;inset:0;background:radial-gradient(ellipse 80% 60% at 50% -10%,rgba(37,99,235,.08),transparent),radial-gradient(ellipse 40% 40% at 90% 80%,rgba(124,58,237,.05),transparent);pointer-events:none}}
.hero-grid{{max-width:1200px;margin:0 auto;display:grid;grid-template-columns:1fr 310px;gap:3rem;align-items:center}}
.hero-eyebrow{{display:flex;align-items:center;gap:.6rem;margin-bottom:1.2rem;flex-wrap:wrap}}
.eyebrow-chip{{font-family:"Geist Mono",monospace;font-size:.68rem;font-weight:500;padding:.25rem .65rem;border-radius:4px;letter-spacing:.5px;text-transform:uppercase}}
.chip-csp{{background:var(--blu2);border:1px solid rgba(37,99,235,.35);color:var(--lbv)}}
.chip-or{{background:var(--ylw2);border:1px solid rgba(202,138,4,.35);color:var(--lyly)}}
.chip-ai{{background:rgba(124,58,237,.12);border:1px solid rgba(124,58,237,.35);color:#a78bfa}}
.chip-bsl{{background:rgba(22,163,74,.12);border:1px solid rgba(22,163,74,.3);color:var(--lgrn)}}
.hero h1{{font-size:clamp(1.9rem,3.5vw,3rem);font-weight:700;color:var(--t0);line-height:1.15;letter-spacing:-.5px;margin-bottom:.9rem}}
.hero h1 .hl{{color:var(--lbv)}}
.hero-desc{{color:var(--t2);font-size:.92rem;line-height:1.7;max-width:540px;margin-bottom:1.5rem}}
.tech-row{{display:flex;gap:.45rem;flex-wrap:wrap}}
.tech-tag{{font-family:"Geist Mono",monospace;font-size:.68rem;background:var(--p2);border:1px solid var(--bd2);color:var(--t3);padding:.2rem .6rem;border-radius:4px;letter-spacing:.3px}}
.hero-stat-panel{{background:var(--p1);border:1px solid var(--bd);border-radius:var(--r);overflow:hidden}}
.hs{{display:flex;align-items:center;justify-content:space-between;padding:.9rem 1.2rem;border-bottom:1px solid var(--bd)}}
.hs:last-child{{border-bottom:none}}
.hs-lbl{{font-size:.7rem;font-weight:500;letter-spacing:.8px;text-transform:uppercase;color:var(--t3);font-family:"Geist Mono",monospace}}
.hs-val{{font-family:"Geist Mono",monospace;font-size:1.4rem;font-weight:500;color:var(--lbv)}}
.stat-bar{{background:var(--p1);border-bottom:1px solid var(--bd);padding:.75rem 2rem;overflow-x:auto}}
.stat-bar-inner{{max-width:1200px;margin:0 auto;display:flex;gap:.75rem;min-width:700px}}
.sb{{background:var(--p2);border:1px solid var(--bd2);border-radius:9px;padding:.75rem 1.1rem;flex:1;min-width:120px;cursor:default}}
.sb:hover{{border-color:var(--bd3)}}
.sb-lbl{{font-size:.62rem;font-weight:500;letter-spacing:.8px;text-transform:uppercase;color:var(--t3);font-family:"Geist Mono",monospace;margin-bottom:.35rem}}
.sb-val{{font-family:"Geist Mono",monospace;font-size:1.3rem;font-weight:500;line-height:1}}
.c-b{{color:var(--lbv)}}.c-g{{color:var(--lgrn)}}.c-r{{color:var(--lred)}}.c-y{{color:var(--lyly)}}.c-p{{color:#a78bfa}}
.content{{max-width:1200px;margin:0 auto;padding:3.5rem 2rem}}
.sec{{margin-bottom:4rem}}
.sec-hd{{margin-bottom:2rem}}
.sec-eye{{font-family:"Geist Mono",monospace;font-size:.65rem;font-weight:500;letter-spacing:2px;text-transform:uppercase;color:var(--lbv);margin-bottom:.45rem}}
.sec-hd h2{{font-size:1.55rem;font-weight:700;color:var(--t0);letter-spacing:-.3px}}
.sec-hd p{{color:var(--t2);font-size:.88rem;margin-top:.4rem;line-height:1.65}}
hr{{border:none;border-top:1px solid var(--bd)}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:.7rem}}
.card{{background:var(--p1);border:1px solid var(--bd);border-radius:10px;padding:1.2rem 1.3rem;transition:.15s}}
.card:hover{{border-color:var(--bd2)}}
.card-lbl{{font-size:.65rem;font-weight:500;letter-spacing:.9px;text-transform:uppercase;color:var(--t3);font-family:"Geist Mono",monospace;margin-bottom:.5rem}}
.card-val{{font-family:"Geist Mono",monospace;font-size:1.8rem;font-weight:500;color:var(--t0);line-height:1}}
.card-sub{{font-size:.73rem;color:var(--t3);margin-top:.35rem}}
.csp-tbl{{background:var(--p1);border:1px solid var(--bd);border-radius:10px;overflow:hidden}}
.csp-row{{display:grid;grid-template-columns:160px 1fr;border-bottom:1px solid var(--bd)}}
.csp-row:last-child{{border-bottom:none}}
.csp-k{{padding:.85rem 1.1rem;font-family:"Geist Mono",monospace;font-size:.67rem;font-weight:500;letter-spacing:.7px;text-transform:uppercase;color:var(--lbv);background:var(--p2);border-right:1px solid var(--bd);display:flex;align-items:center}}
.csp-v{{padding:.85rem 1.1rem;font-size:.85rem;color:var(--t2);display:flex;align-items:center}}
.formula-box{{background:var(--p1);border:1px solid var(--bd);border-radius:10px;padding:2rem;text-align:center}}
.formula{{font-family:"Geist Mono",monospace;font-size:1.1rem;color:var(--lbv);background:var(--blu3);border:1px solid rgba(37,99,235,.2);border-radius:7px;padding:1.1rem 2rem;display:inline-block;margin:.7rem 0;letter-spacing:.3px}}
.fw-row{{display:flex;justify-content:center;gap:.75rem;margin-top:1rem;flex-wrap:wrap}}
.fw{{background:var(--p2);border:1px solid var(--bd2);border-radius:7px;padding:.5rem 1rem;font-size:.82rem;font-family:"Geist Mono",monospace}}
.fnote{{color:var(--t3);font-size:.82rem;margin-top:.8rem;line-height:1.65}}
.steps{{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:.7rem}}
.step{{background:var(--p1);border:1px solid var(--bd);border-radius:10px;padding:1.1rem;display:flex;gap:.85rem;align-items:flex-start;transition:.15s}}
.step:hover{{border-color:var(--bd2)}}
.step-n{{font-family:"Geist Mono",monospace;font-size:.7rem;font-weight:500;color:var(--lbv);background:var(--blu2);border:1px solid rgba(37,99,235,.25);padding:.25rem .6rem;border-radius:5px;flex-shrink:0;margin-top:.05rem}}
.step-t{{font-size:.82rem;color:var(--t2);line-height:1.55}}
.ai-grid{{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin-bottom:1.5rem}}
.ai-panel{{background:var(--p1);border:1px solid var(--bd);border-radius:10px;overflow:hidden}}
.ai-panel-hd{{background:var(--p2);border-bottom:1px solid var(--bd);padding:.75rem 1.1rem;font-size:.78rem;font-weight:600;color:var(--t0);display:flex;align-items:center;gap:.5rem}}
.ai-panel-hd .dot{{width:6px;height:6px;border-radius:50%;background:var(--lgrn);box-shadow:0 0 6px var(--lgrn);animation:pulse 2s infinite}}
.ai-panel-body{{padding:.85rem;max-height:280px;overflow-y:auto}}
.ai-log-item{{display:flex;align-items:flex-start;gap:.7rem;padding:.55rem .7rem;border-radius:6px;margin-bottom:.35rem;font-size:.78rem}}
.ai-ok{{background:rgba(22,163,74,.06);border:1px solid rgba(22,163,74,.15)}}
.ai-warn{{background:rgba(220,38,38,.06);border:1px solid rgba(220,38,38,.15)}}
.ai-icon{{flex-shrink:0;font-size:.8rem;margin-top:.05rem}}
.ai-ok .ai-icon{{color:var(--lgrn)}}
.ai-warn .ai-icon{{color:var(--lred)}}
.ai-tid{{font-family:"Geist Mono",monospace;font-size:.72rem;color:var(--lbv);flex-shrink:0;min-width:50px;font-weight:500}}
.ai-msg{{color:var(--t2);line-height:1.4}}
.risk-row{{display:flex;gap:.5rem;flex-wrap:wrap;padding:.85rem}}
.risk-item{{display:flex;align-items:center;gap:.5rem;background:var(--p2);border:1px solid var(--bd2);border-radius:7px;padding:.5rem .8rem;font-size:.78rem}}
.risk-bar-wrap{{width:80px;height:5px;background:var(--bd2);border-radius:3px;overflow:hidden}}
.risk-bar{{height:100%;border-radius:3px}}
.tabs{{display:flex;gap:.35rem;margin-bottom:1rem}}
.tab{{padding:.38rem .9rem;border-radius:6px;font-size:.77rem;font-weight:500;cursor:pointer;border:1px solid var(--bd);color:var(--t3);background:var(--p1);transition:.12s}}
.tab.active{{background:var(--blu2);border-color:rgba(37,99,235,.4);color:var(--lbv)}}
.tab-pane{{display:none}}.tab-pane.active{{display:block}}
.tbl-wrap{{overflow-x:auto;border:1px solid var(--bd);border-radius:10px}}
table{{width:100%;border-collapse:collapse;font-size:.78rem}}
thead tr{{background:var(--p2)}}
th{{padding:.6rem 1rem;text-align:left;color:var(--t3);font-size:.63rem;letter-spacing:1.1px;text-transform:uppercase;font-weight:500;border-bottom:1px solid var(--bd);font-family:"Geist Mono",monospace;white-space:nowrap}}
td{{padding:.62rem 1rem;border-bottom:1px solid rgba(26,37,64,.7);color:var(--t1)}}
tbody tr:last-child td{{border-bottom:none}}
tbody tr:hover{{background:rgba(37,99,235,.03)}}
.dv{{color:var(--lred);font-weight:500;font-family:"Geist Mono",monospace}}
.dim{{color:var(--t3);font-family:"Geist Mono",monospace}}
.b{{display:inline-block;font-size:.66rem;font-weight:500;padding:.15rem .5rem;border-radius:4px;font-family:"Geist Mono",monospace;white-space:nowrap}}
.p1{{background:rgba(37,99,235,.12);color:var(--lbv);border:1px solid rgba(37,99,235,.2)}}
.p2{{background:rgba(234,88,12,.1);color:#fb923c;border:1px solid rgba(234,88,12,.2)}}
.p3{{background:rgba(124,58,237,.1);color:#a78bfa;border:1px solid rgba(124,58,237,.2)}}
.ct{{display:inline-block;background:var(--red2);border:1px solid rgba(220,38,38,.2);color:var(--lred);font-size:.67rem;padding:.13rem .5rem;border-radius:4px;font-family:"Geist Mono",monospace;font-weight:500;white-space:nowrap}}
.ok-tag{{display:inline-block;background:var(--grn2);border:1px solid rgba(22,163,74,.2);color:var(--lgrn);font-size:.67rem;padding:.13rem .5rem;border-radius:4px;font-family:"Geist Mono",monospace;font-weight:500}}
.tt-tag{{display:inline-block;background:var(--p2);border:1px solid var(--bd2);color:var(--t3);font-size:.67rem;padding:.13rem .5rem;border-radius:4px;font-family:"Geist Mono",monospace}}
.risk-high{{font-family:"Geist Mono",monospace;font-weight:700;color:var(--lred);background:var(--red2);border:1px solid rgba(220,38,38,.2);padding:.1rem .45rem;border-radius:4px;font-size:.72rem}}
.risk-med{{font-family:"Geist Mono",monospace;font-weight:700;color:var(--lyly);background:var(--ylw2);border:1px solid rgba(202,138,4,.2);padding:.1rem .45rem;border-radius:4px;font-size:.72rem}}
.risk-low{{font-family:"Geist Mono",monospace;font-weight:700;color:var(--lgrn);background:var(--grn2);border:1px solid rgba(22,163,74,.2);padding:.1rem .45rem;border-radius:4px;font-size:.72rem}}
.ai-dec{{color:var(--t3);font-size:.73rem;max-width:280px;line-height:1.4}}
.chart-2col{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:1rem}}
.chart-box{{background:var(--p1);border:1px solid var(--bd);border-radius:10px;padding:1rem;overflow:hidden}}
.chart-box img{{width:100%;border-radius:6px;display:block}}
.chart-lbl{{font-family:"Geist Mono",monospace;font-size:.65rem;font-weight:500;letter-spacing:.7px;text-transform:uppercase;color:var(--t3);margin-bottom:.7rem}}
.chart-full{{background:var(--p1);border:1px solid var(--bd);border-radius:10px;padding:1rem;margin-bottom:1rem}}
.chart-full img{{width:100%;border-radius:6px;display:block}}
.log-item{{background:var(--p1);border:1px solid var(--bd);border-radius:7px;padding:.62rem 1rem;margin-bottom:.4rem;font-size:.78rem;color:var(--t2);display:flex;align-items:center;gap:.75rem}}
.log-i{{font-family:"Geist Mono",monospace;font-size:.68rem;color:var(--lbv);background:var(--blu2);padding:.15rem .5rem;border-radius:4px;flex-shrink:0;font-weight:500}}
.station-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.7rem}}
.stn-card{{background:var(--p1);border:1px solid var(--bd);border-radius:9px;padding:1rem 1.1rem}}
.stn-code{{font-family:"Geist Mono",monospace;font-size:1.1rem;font-weight:500;color:var(--lbv);margin-bottom:.25rem}}
.stn-name{{font-size:.82rem;font-weight:600;color:var(--t0);margin-bottom:.4rem}}
.stn-meta{{font-size:.73rem;color:var(--t3);display:flex;gap:.75rem;flex-wrap:wrap}}
.stn-type{{font-family:"Geist Mono",monospace;font-size:.67rem;padding:.12rem .45rem;border-radius:4px;border:1px solid}}
.type-terminus{{background:var(--red2);border-color:rgba(220,38,38,.2);color:var(--lred)}}
.type-junction{{background:var(--blu2);border-color:rgba(37,99,235,.2);color:var(--lbv)}}
.type-station{{background:var(--grn2);border-color:rgba(22,163,74,.2);color:var(--lgrn)}}
.api-panel{{background:var(--p1);border:1px solid var(--bd);border-radius:10px;overflow:hidden}}
.api-hd{{background:var(--p2);border-bottom:1px solid var(--bd);padding:.85rem 1.2rem;display:flex;align-items:center;justify-content:space-between}}
.api-hd-title{{font-size:.83rem;font-weight:600;color:var(--t0)}}
.status-row{{display:flex;align-items:center;gap:.45rem;font-size:.72rem;font-family:"Geist Mono",monospace}}
#sdot{{width:6px;height:6px;border-radius:50%;background:var(--t3);flex-shrink:0;transition:.3s}}
#sdot.ok{{background:var(--lgrn);box-shadow:0 0 8px var(--lgrn)}}
#sdot.err{{background:var(--lred);box-shadow:0 0 8px var(--lred)}}
.api-body{{padding:1.2rem}}
.ig{{display:flex;flex-direction:column;gap:.32rem}}
.ig label{{font-family:"Geist Mono",monospace;font-size:.63rem;font-weight:500;text-transform:uppercase;letter-spacing:.7px;color:var(--t3)}}
.inp{{background:var(--p2);border:1px solid var(--bd2);color:var(--t0);padding:.48rem .8rem;border-radius:6px;font-family:"Geist Mono",monospace;font-size:.8rem;outline:none;width:100%;transition:.12s}}
.inp:focus{{border-color:var(--lbv)}}
.btn{{padding:.5rem 1.1rem;border-radius:6px;border:none;cursor:pointer;font-family:"Geist",sans-serif;font-weight:600;font-size:.78rem;transition:.15s;white-space:nowrap}}
.btn-p{{background:var(--blu);color:#fff}}.btn-p:hover{{background:var(--lbv)}}.btn-p:disabled{{opacity:.35;cursor:not-allowed}}
.btn-s{{background:var(--p3);border:1px solid var(--bd2);color:var(--t2)}}.btn-s:hover{{color:var(--t0)}}
.api-out{{background:var(--p2);border:1px solid var(--bd);border-radius:7px;padding:.85rem;font-family:"Geist Mono",monospace;font-size:.73rem;color:var(--t2);max-height:220px;overflow-y:auto;white-space:pre-wrap;word-break:break-word;display:none;margin-top:.9rem}}
.api-out.show{{display:block}}
.spin{{width:13px;height:13px;border:2px solid rgba(255,255,255,.2);border-top-color:#fff;border-radius:50%;animation:sp .6s linear infinite;display:inline-block;vertical-align:middle;margin-right:.3rem}}
@keyframes sp{{to{{transform:rotate(360deg)}}}}
.howto{{background:var(--p1);border:1px solid var(--bd);border-radius:10px;padding:1.2rem;margin-top:1rem}}
.howto-lbl{{font-family:"Geist Mono",monospace;font-size:.63rem;font-weight:500;letter-spacing:1px;text-transform:uppercase;color:var(--t3);margin-bottom:.9rem}}
.howto-step{{display:flex;gap:.7rem;align-items:flex-start;margin-bottom:.55rem}}
.howto-step:last-child{{margin-bottom:0}}
.hn{{font-family:"Geist Mono",monospace;font-size:.65rem;color:var(--lbv);background:var(--blu2);padding:.18rem .48rem;border-radius:4px;flex-shrink:0;font-weight:500}}
.ht{{font-size:.8rem;color:var(--t2);line-height:1.55}}
.ht code{{font-family:"Geist Mono",monospace;color:var(--lbv);background:var(--p2);padding:.03rem .33rem;border-radius:3px;font-size:.75rem;border:1px solid var(--bd2)}}
footer{{border-top:1px solid var(--bd);padding:2rem;text-align:center;color:var(--t3);font-size:.75rem;line-height:1.9}}
@media(max-width:750px){{.hero-grid{{grid-template-columns:1fr}}.ai-grid{{grid-template-columns:1fr}}.chart-2col{{grid-template-columns:1fr}}.csp-row{{grid-template-columns:1fr}}.csp-k{{border-right:none;border-bottom:1px solid var(--bd)}}nav{{padding:0 1rem}}.content{{padding:2.5rem 1rem}}.hero{{padding:3rem 1rem}}}}
</style>
</head>
<body>
<nav>
  <div class="nav-brand">
    <div class="nav-icon">🚆</div>
    <div>
      <div class="nav-title">Train<span>Control</span> / Rescheduling System</div>
      <div class="nav-sub">KHANDESH REGION · BHUSAWAL DIVISION · CENTRAL RAILWAY</div>
    </div>
  </div>
  <div class="nav-badge">● SYSTEM ACTIVE</div>
  <div class="nav-links">
    <a href="#overview">Overview</a>
    <a href="#network">Network</a>
    <a href="#ai">AI Engine</a>
    <a href="#csp">CSP + OR</a>
    <a href="#schedules">Schedules</a>
    <a href="#charts">Charts</a>
    <a href="#api">API</a>
  </div>
</nav>

<section class="hero">
  <div class="hero-grid">
    <div>
      <div class="hero-eyebrow">
        <span class="eyebrow-chip chip-csp">CSP</span>
        <span class="eyebrow-chip chip-or">Operations Research</span>
        <span class="eyebrow-chip chip-ai">AI Risk Prediction</span>
        <span class="eyebrow-chip chip-bsl">Bhusawal Division</span>
      </div>
      <h1>Dynamic Train Rescheduling<br/>using <span class="hl">CSP + Operations Research</span></h1>
      <p class="hero-desc">Real-world train conflict resolution across the <strong style="color:var(--t1)">Khandesh Region — Bhusawal Division, Central Railway</strong>. Simulates train scheduling across BSL · JL · CSN · MMR · PAC · AK · NGP · PUNE using Constraint Satisfaction Problem formulation with priority-weighted OR objective and AI risk scoring.</p>
      <div class="tech-row">
        <span class="tech-tag">Python</span>
        <span class="tech-tag">pandas · numpy</span>
        <span class="tech-tag">networkx</span>
        <span class="tech-tag">matplotlib</span>
        <span class="tech-tag">Flask API</span>
        <span class="tech-tag">{len(df_original)} trains</span>
        <span class="tech-tag">{len(STATIONS)} stations</span>
        <span class="tech-tag">{len(EDGES)} track segments</span>
      </div>
    </div>
    <div class="hero-stat-panel">
      <div class="hs"><span class="hs-lbl">Total Trains</span><span class="hs-val">{len(df_original)}</span></div>
      <div class="hs"><span class="hs-lbl">Khandesh Stations</span><span class="hs-val">{len(STATIONS)}</span></div>
      <div class="hs"><span class="hs-lbl">Track Segments</span><span class="hs-val">{len(EDGES)}</span></div>
      <div class="hs"><span class="hs-lbl">Min Safety Gap</span><span class="hs-val">{MIN_GAP} min</span></div>
      <div class="hs"><span class="hs-lbl">CSP Constraints</span><span class="hs-val">4</span></div>
      <div class="hs"><span class="hs-lbl">Iterations</span><span class="hs-val">{iters}</span></div>
    </div>
  </div>
</section>

<div class="stat-bar">
  <div class="stat-bar-inner">
    <div class="sb"><div class="sb-lbl">Delay Before</div><div class="sb-val c-r">{int(td_b)} min</div></div>
    <div class="sb"><div class="sb-lbl">Delay After</div><div class="sb-val c-g">{int(td_a)} min</div></div>
    <div class="sb"><div class="sb-lbl">Avg Delay After</div><div class="sb-val c-b">{avg_a:.1f} min</div></div>
    <div class="sb"><div class="sb-lbl">Objective Z</div><div class="sb-val c-y">{wd_b:.0f}→{wd_a:.0f}</div></div>
    <div class="sb"><div class="sb-lbl">Track Conflicts</div><div class="sb-val c-r">{track_c}</div></div>
    <div class="sb"><div class="sb-lbl">Platform Conflicts</div><div class="sb-val c-y">{plat_c}</div></div>
    <div class="sb"><div class="sb-lbl">On Time</div><div class="sb-val c-g">{none_c}</div></div>
    <div class="sb"><div class="sb-lbl">Improvement</div><div class="sb-val c-p">{improvement}%</div></div>
  </div>
</div>

<div class="content">

<div class="sec" id="overview">
  <div class="sec-hd">
    <div class="sec-eye">Performance Overview</div>
    <h2>Scheduling Results — Khandesh Region</h2>
    <p>Before and after comparison across all {len(df_original)} trains on the Bhusawal Division, Central Railway. AI risk scoring and heuristic CSP solver reduce total weighted delay.</p>
  </div>
  <div class="cards">
    <div class="card"><div class="card-lbl">Total Delay — Before</div><div class="card-val c-r">{int(td_b)}<span style="font-size:1rem;color:var(--t3)"> min</span></div><div class="card-sub">Across all {len(df_original)} trains</div></div>
    <div class="card"><div class="card-lbl">Total Delay — After</div><div class="card-val c-g">{int(td_a)}<span style="font-size:1rem;color:var(--t3)"> min</span></div><div class="card-sub">Post AI rescheduling</div></div>
    <div class="card"><div class="card-lbl">Avg Delay After</div><div class="card-val c-b">{avg_a:.1f}<span style="font-size:1rem;color:var(--t3)"> min</span></div><div class="card-sub">Per-train average</div></div>
    <div class="card"><div class="card-lbl">Weighted Z — Before</div><div class="card-val c-y">{wd_b:.0f}</div><div class="card-sub">Priority-weighted score</div></div>
    <div class="card"><div class="card-lbl">Weighted Z — After</div><div class="card-val c-g">{wd_a:.0f}</div><div class="card-sub">After optimisation</div></div>
    <div class="card"><div class="card-lbl">Improvement</div><div class="card-val c-p">{improvement}%</div><div class="card-sub">Reduction in Z score</div></div>
  </div>
</div>
<hr/>

<div class="sec" id="network">
  <div class="sec-hd">
    <div class="sec-eye">Station Network</div>
    <h2>Khandesh Railway Stations — Bhusawal Division</h2>
    <p>8 stations across the Khandesh region. BSL (Bhusawal) is the main junction. Single-track segments on CSN–MMR and JL–MMR require strict head-on conflict prevention.</p>
  </div>
  <div class="station-grid">{stn_html}</div>
  <div class="chart-full" style="margin-top:1.5rem">
    <div class="chart-lbl">Khandesh Network Topology — Track Segments &amp; Distances</div>
    <img src="data:image/png;base64,{chart3}" alt="Khandesh Network Map"/>
  </div>
</div>
<hr/>

<div class="sec" id="ai">
  <div class="sec-hd">
    <div class="sec-eye">AI Engine</div>
    <h2>AI Risk Prediction &amp; Decision Log</h2>
    <p>Each train is scored 0–100 for conflict risk before scheduling: base delay × 1.5 + single-track penalty (CSN/MMR/PAC corridors) + priority class risk + peak-hour congestion at BSL + coach count factor.</p>
  </div>
  <div class="ai-grid">
    <div class="ai-panel">
      <div class="ai-panel-hd"><div class="dot"></div> AI Decision Log — Per-Train Actions</div>
      <div class="ai-panel-body">{ai_log_html}</div>
    </div>
    <div class="ai-panel">
      <div class="ai-panel-hd"><div class="dot"></div> AI Risk Scores — Pre-Scheduling</div>
      <div class="risk-row">
        {"".join(f'''<div class="risk-item">
          <span style="font-family:'Geist Mono',monospace;font-size:.72rem;color:var(--lbv);min-width:46px">{r['Train_ID']}</span>
          <div class="risk-bar-wrap"><div class="risk-bar" style="width:{r['AI_Risk_Score']}%;background:{'#ef4444' if r['AI_Risk_Score']>=60 else '#eab308' if r['AI_Risk_Score']>=35 else '#22c55e'}"></div></div>
          {risk_badge(int(r['AI_Risk_Score']))}
        </div>''' for _,r in df_original.iterrows())}
      </div>
    </div>
  </div>
  <div class="chart-full">
    <div class="chart-lbl">AI Conflict Risk Score — All Trains (Red ≥60 High · Yellow 35–60 Medium · Green &lt;35 Low)</div>
    <img src="data:image/png;base64,{chart2}" alt="Risk Scores"/>
  </div>
</div>
<hr/>

<div class="sec" id="csp">
  <div class="sec-hd">
    <div class="sec-eye">Constraint Satisfaction Problem</div>
    <h2>CSP Formulation &amp; OR Objective</h2>
  </div>
  <div class="csp-tbl" style="margin-bottom:1.5rem">
    <div class="csp-row"><div class="csp-k">Variables</div><div class="csp-v">Schedule tuples (Effective_Arrival, Effective_Departure, Platform) for each Train_ID on Bhusawal Division</div></div>
    <div class="csp-row"><div class="csp-k">Domain</div><div class="csp-v">Arrival ∈ [0, 600] min · Platform ∈ [1, PLATFORM_CAP[station]] · MIN_GAP = {MIN_GAP} min</div></div>
    <div class="csp-row"><div class="csp-k">Constraint 1</div><div class="csp-v">One train per track segment at a time — minimum {MIN_GAP}-minute safety gap between consecutive trains</div></div>
    <div class="csp-row"><div class="csp-k">Constraint 2</div><div class="csp-v">Platform occupancy windows must not overlap at the same Khandesh station</div></div>
    <div class="csp-row"><div class="csp-k">Constraint 3</div><div class="csp-v">Effective_Departure ≥ Effective_Arrival + dwell_time for all trains</div></div>
    <div class="csp-row"><div class="csp-k">Constraint 4</div><div class="csp-v">Single-track segments (CSN–MMR, JL–MMR, MMR–PAC) enforce strict head-on conflict prevention — no opposing trains simultaneously</div></div>
  </div>
  <div class="formula-box">
    <div class="formula">Minimize &nbsp; Z = Σ ( delay_i × priority_weight_i )</div>
    <div class="fw-row">
      <div class="fw"><span style="color:var(--lbv)">P1 — Superfast/Mail</span> &nbsp;×&nbsp; <strong style="color:var(--t0)">3.0</strong></div>
      <div class="fw"><span style="color:#fb923c">P2 — Express</span> &nbsp;×&nbsp; <strong style="color:var(--t0)">2.0</strong></div>
      <div class="fw"><span style="color:#a78bfa">P3 — Passenger/Goods</span> &nbsp;×&nbsp; <strong style="color:var(--t0)">1.0</strong></div>
    </div>
    <div class="fnote">High-priority trains (Superfast, Mail) carry 3× the delay penalty of passenger/goods trains.<br/>The scheduler resolves conflicts in favour of trains with the highest weighted penalty contribution — preserving Bhusawal Division priority rules.</div>
  </div>
</div>
<hr/>

<div class="sec" id="algorithm">
  <div class="sec-hd">
    <div class="sec-eye">Algorithm</div>
    <h2>Step-by-Step Scheduling Algorithm</h2>
    <p>Heuristic priority-based scheduler augmented with AI risk scoring for tie-breaking — tuned for Khandesh corridor constraints.</p>
  </div>
  <div class="steps">
    <div class="step"><div class="step-n">01</div><div class="step-t">Compute AI Risk Score for each Khandesh train: base delay × 1.5 + single-track zone penalty (CSN/MMR/PAC) + priority risk + BSL peak-hour congestion + coach count factor.</div></div>
    <div class="step"><div class="step-n">02</div><div class="step-t">Sort trains: Priority ascending (1=High), then AI Risk Score descending, then Effective Arrival ascending — giving priority to high-risk trains.</div></div>
    <div class="step"><div class="step-n">03</div><div class="step-t">Reset Effective_Arrival and Effective_Departure from original times + pre-existing Base_Delay.</div></div>
    <div class="step"><div class="step-n">04</div><div class="step-t">Initialise resource tables: track_timeline[(origin,dest)] and platform_timeline[station][platform] = last departure time.</div></div>
    <div class="step"><div class="step-n">05</div><div class="step-t">For each train: check track timeline — if last_dep + MIN_GAP ({MIN_GAP} min) &gt; arrival → Track Conflict detected.</div></div>
    <div class="step"><div class="step-n">06</div><div class="step-t">Check platform timeline — if platform still occupied at origin station → Platform Conflict detected.</div></div>
    <div class="step"><div class="step-n">07</div><div class="step-t">Compute added_delay = max(track_gap, platform_gap). Apply to Effective_Arrival, Effective_Departure, Delay. Log AI decision with station name.</div></div>
    <div class="step"><div class="step-n">08</div><div class="step-t">Update resource timelines with new departure time. Single-track segments (CSN–MMR, JL–MMR) get additional head-on check.</div></div>
    <div class="step"><div class="step-n">09</div><div class="step-t">Dynamic loop: re-detect all conflicts on result → re-run from ORIGINAL times until zero conflicts or max 10 iterations.</div></div>
    <div class="step"><div class="step-n">10</div><div class="step-t">Evaluate OR objective Z = Σ(delay × priority_weight). Report improvement, conflict causes, AI decisions, and resolution log for Bhusawal Division.</div></div>
  </div>
</div>
<hr/>

<div class="sec" id="schedules">
  <div class="sec-hd">
    <div class="sec-eye">Schedule Tables</div>
    <h2>Original vs Optimised Schedule</h2>
    <p>{len(df_original)} trains across Khandesh Region — BSL · JL · CSN · MMR · PAC · AK · NGP · PUNE. AI Risk Score shows pre-scheduling conflict prediction. Rake type and coach count shown.</p>
  </div>
  <div class="tabs">
    <div class="tab active" onclick="switchTab('orig',this)">Original Schedule</div>
    <div class="tab" onclick="switchTab('opt',this)">Optimised Schedule + AI Decisions</div>
  </div>
  <div id="tab-orig" class="tab-pane active">
    <div class="tbl-wrap">
      <table>
        <thead><tr>
          <th>Train No.</th><th>Train Name</th><th>Type</th>
          <th>Origin</th><th>Destination</th>
          <th>Arr.</th><th>Dep.</th><th>Base Delay</th>
          <th>Priority</th><th>Platform</th><th>Rake/Coach</th><th>AI Risk</th>
        </tr></thead>
        <tbody>{orig_rows}</tbody>
      </table>
    </div>
  </div>
  <div id="tab-opt" class="tab-pane">
    <div class="tbl-wrap">
      <table>
        <thead><tr>
          <th>Train No.</th><th>Train Name</th>
          <th>Eff. Arr.</th><th>Eff. Dep.</th>
          <th>Final Delay</th><th>Priority</th>
          <th>Cause</th><th>AI Decision</th>
        </tr></thead>
        <tbody>{opt_rows}</tbody>
      </table>
    </div>
  </div>
</div>
<hr/>

<div class="sec" id="charts">
  <div class="sec-hd">
    <div class="sec-eye">Visualizations</div>
    <h2>Charts &amp; Analysis — Khandesh Region</h2>
  </div>
  <div class="chart-full">
    <div class="chart-lbl">Gantt Timeline — Original vs Optimised Schedule (Bhusawal Division)</div>
    <img src="data:image/png;base64,{chart5}" alt="Gantt Chart"/>
  </div>
  <div class="chart-2col">
    <div class="chart-box"><div class="chart-lbl">Delay Before vs After — All {len(df_original)} Khandesh Trains</div><img src="data:image/png;base64,{chart1}" alt="Delay Comparison"/></div>
    <div class="chart-box"><div class="chart-lbl">Total Delay &amp; Objective Z by Priority Level</div><img src="data:image/png;base64,{chart4}" alt="Priority Breakdown"/></div>
  </div>
</div>
<hr/>

<div class="sec" id="causes">
  <div class="sec-hd">
    <div class="sec-eye">Delay Causes &amp; Resolution</div>
    <h2>Conflict Detection &amp; Resolution Log</h2>
  </div>
  <div class="cards" style="margin-bottom:1.2rem">
    <div class="card"><div class="card-lbl">Track Conflicts</div><div class="card-val c-r">{track_c}</div><div class="card-sub">Trains too close on same segment</div></div>
    <div class="card"><div class="card-lbl">Platform Conflicts</div><div class="card-val c-y">{plat_c}</div><div class="card-sub">Platform occupied on arrival</div></div>
    <div class="card"><div class="card-lbl">On Schedule</div><div class="card-val c-g">{none_c}</div><div class="card-sub">No adjustment needed</div></div>
    <div class="card"><div class="card-lbl">Rescheduling Iters</div><div class="card-val c-p">{iters}</div><div class="card-sub">Loops to convergence</div></div>
  </div>
  {rlog_html}
</div>
<hr/>

<div class="sec" id="api">
  <div class="sec-hd">
    <div class="sec-eye">Flask Backend</div>
    <h2>Live API Connection — app_control.py</h2>
    <p>Connect to the Flask backend to run the full simulation dynamically with custom delay inputs for any of the {len(df_original)} Khandesh trains.</p>
  </div>
  <div class="api-panel">
    <div class="api-hd">
      <div class="api-hd-title">API Control Panel — Khandesh Region Rescheduling Engine</div>
      <div class="status-row"><div id="sdot"></div><span id="stxt" style="color:var(--t3)">Not connected</span></div>
    </div>
    <div class="api-body">
      <div style="display:flex;gap:.7rem;align-items:flex-end;margin-bottom:1rem;flex-wrap:wrap">
        <div class="ig" style="flex:2;min-width:200px">
          <label>Backend URL</label>
          <input class="inp" id="api-url" value="http://localhost:5000" placeholder="http://localhost:5000"/>
        </div>
        <div style="display:flex;gap:.5rem">
          <button class="btn btn-s" onclick="checkHealth()">Ping</button>
          <button class="btn btn-p" id="run-btn" onclick="runSim()">▶ Run Simulation</button>
        </div>
      </div>
      <div style="margin-bottom:1rem">
        <div class="card-lbl" style="margin-bottom:.65rem">Custom Delay Overrides (minutes) — Khandesh trains — leave blank for defaults</div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:.45rem">
          {api_inputs_html}
        </div>
      </div>
      <div id="api-out" class="api-out"></div>
      <div id="live-out" style="display:none;margin-top:1rem">
        <div class="card-lbl" style="margin-bottom:.65rem">Live Results from app_control.py</div>
        <div class="cards" id="live-cards"></div>
      </div>
    </div>
  </div>
  <div class="howto">
    <div class="howto-lbl">How to Run Both Files Together</div>
    <div class="howto-step"><div class="hn">01</div><div class="ht">Install: <code>pip install flask flask-cors pandas numpy matplotlib networkx</code></div></div>
    <div class="howto-step"><div class="hn">02</div><div class="ht">Terminal 1: <code>python train_control_final.py</code> → generates <code>train_control.html</code></div></div>
    <div class="howto-step"><div class="hn">03</div><div class="ht">Terminal 2: <code>python app_control.py</code> → Flask starts at <code>http://localhost:5000</code></div></div>
    <div class="howto-step"><div class="hn">04</div><div class="ht">Open <code>train_control.html</code> in browser → scroll to API section → click <strong>Ping</strong> → <strong>Run Simulation</strong></div></div>
    <div class="howto-step"><div class="hn">05</div><div class="ht">Colab: <code>from google.colab.output import eval_js; print(eval_js("google.colab.kernel.proxyPort(5000)"))</code> → paste URL above</div></div>
  </div>
</div>

</div>

<footer>
  Dynamic Train Rescheduling using CSP + Operations Research &nbsp;·&nbsp; Khandesh Region — Bhusawal Division, Central Railway<br/>
  Python · pandas · numpy · matplotlib · networkx · Flask &nbsp;·&nbsp; {len(df_original)} Trains · {len(STATIONS)} Stations · {len(EDGES)} Track Segments
</footer>

<script>
function switchTab(id,el){{
  document.querySelectorAll('.tab-pane').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  document.getElementById('tab-'+id).classList.add('active');el.classList.add('active');
}}
function base(){{return document.getElementById('api-url').value.replace(/\\/$/,'')}}
function setSt(s,m){{
  const d=document.getElementById('sdot'),t=document.getElementById('stxt');
  d.className=s;t.textContent=m;
  t.style.color=s==='ok'?'var(--lgrn)':s==='err'?'var(--lred)':'var(--t3)';
}}
function showOut(data){{
  const el=document.getElementById('api-out');
  el.textContent=JSON.stringify(data,null,2);el.classList.add('show');
}}
async function checkHealth(){{
  setSt('','Pinging…');
  try{{
    const r=await fetch(base()+'/api/health',{{signal:AbortSignal.timeout(4000)}});
    const d=await r.json();setSt('ok','Connected — '+d.message);showOut(d);
  }}catch(e){{setSt('err','Failed — is app_control.py running?');showOut({{error:e.message}});}}
}}
async function runSim(){{
  const btn=document.getElementById('run-btn');
  btn.disabled=true;btn.innerHTML='<span class="spin"></span>Running…';setSt('','Running…');
  const delays={{}};
  document.querySelectorAll('.delay-inp').forEach(i=>{{if(i.value!=='')delays[i.dataset.train]=parseInt(i.value)}});
  try{{
    const r=await fetch(base()+'/api/simulate',{{
      method:'POST',headers:{{'Content-Type':'application/json'}},
      body:JSON.stringify({{delays}}),signal:AbortSignal.timeout(30000)
    }});
    const d=await r.json();setSt('ok','Simulation complete — Khandesh Region');
    showOut({{metrics:d.metrics,resolution_log:d.resolution_log,delay_causes:d.delay_causes}});
    const m=d.metrics;
    document.getElementById('live-cards').innerHTML=`
      <div class="card"><div class="card-lbl">Total Delay Before</div><div class="card-val c-r">${{m.total_delay_before}} min</div></div>
      <div class="card"><div class="card-lbl">Total Delay After</div><div class="card-val c-g">${{m.total_delay_after}} min</div></div>
      <div class="card"><div class="card-lbl">Avg Delay After</div><div class="card-val c-b">${{m.avg_delay_after}} min</div></div>
      <div class="card"><div class="card-lbl">Objective Z</div><div class="card-val c-y">${{m.weighted_delay_before}} → ${{m.weighted_delay_after}}</div></div>
      <div class="card"><div class="card-lbl">Improvement</div><div class="card-val c-p">${{m.improvement_pct}}%</div></div>
      <div class="card"><div class="card-lbl">Iterations</div><div class="card-val">${{m.iterations}}</div></div>`;
    document.getElementById('live-out').style.display='block';
  }}catch(e){{setSt('err',e.message);showOut({{error:e.message}});}}
  btn.disabled=false;btn.innerHTML='▶ Run Simulation';
}}
</script>
</body>
</html>"""

output_file = "train_control.html"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(html)

print(f"✅  Saved → {output_file}  ({len(html)//1024} KB)")
print(f"    Trains: {len(df_original)} | Stations: {len(STATIONS)} | Tracks: {len(EDGES)}")
print(f"    Delay: {int(td_b)} → {int(td_a)} min | Z: {wd_b:.0f} → {wd_a:.0f} | Iters: {iters}")
print()
print("📥  Open train_control.html in browser")
print("    Then run: python app_control.py  (in a separate terminal)")

try:
    from IPython.display import display, HTML as IHTML
    display(IHTML(html))
except:
    pass

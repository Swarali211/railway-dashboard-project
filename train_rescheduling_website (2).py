# ╔══════════════════════════════════════════════════════════════════╗
# ║  AI-Based Dynamic Train Rescheduling — Website Generator        ║
# ║  Run this in Google Colab. It will:                             ║
# ║   1. Run the full simulation (CSP + OR)                         ║
# ║   2. Generate all charts as base64 images                       ║
# ║   3. Build a beautiful HTML website                             ║
# ║   4. Display it inline in Colab + save as train_schedule.html   ║
# ╚══════════════════════════════════════════════════════════════════╝

# ── Install / import ──────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from collections import defaultdict
import base64, io, warnings, json
warnings.filterwarnings("ignore")
np.random.seed(42)

# ════════════════════════════════════════════════════════════════
#  SECTION 1 — DATASET
# ════════════════════════════════════════════════════════════════
stations     = ["Station_A","Station_B","Station_C","Station_D","Station_E"]
PLATFORM_CAP = {"Station_A":2,"Station_B":2,"Station_C":3,"Station_D":2,"Station_E":2}
MIN_GAP      = 5

train_data = {
    "Train_ID":       ["T101","T102","T103","T104","T105",
                       "T106","T107","T108","T109","T110"],
    "Origin":         ["Station_A","Station_A","Station_B","Station_C","Station_D",
                       "Station_A","Station_B","Station_C","Station_D","Station_E"],
    "Destination":    ["Station_E","Station_C","Station_D","Station_E","Station_E",
                       "Station_D","Station_E","Station_D","Station_C","Station_A"],
    "Arrival_Time":   [  0, 10, 15, 20, 25,  5, 30, 40, 35, 50],
    "Departure_Time": [ 10, 20, 25, 30, 35, 15, 40, 50, 45, 60],
    "Delay":          [  0,  5,  0, 10,  0,  8,  0,  3,  6,  0],
    "Priority":       [  3,  1,  2,  3,  2,  1,  2,  3,  1,  2],
    "Platform":       [  1,  2,  1,  2,  1,  1,  2,  3,  1,  2],
}

df_original = pd.DataFrame(train_data)
df_original["Effective_Arrival"]   = df_original["Arrival_Time"]   + df_original["Delay"]
df_original["Effective_Departure"] = df_original["Departure_Time"] + df_original["Delay"]

# ════════════════════════════════════════════════════════════════
#  SECTION 2 — GRAPH
# ════════════════════════════════════════════════════════════════
G = nx.DiGraph()
G.add_nodes_from(stations)
edges = [
    ("Station_A","Station_B",50),("Station_B","Station_C",40),
    ("Station_C","Station_D",60),("Station_D","Station_E",45),
    ("Station_A","Station_C",90),("Station_B","Station_D",70),
    ("Station_C","Station_E",80),
]
for u,v,d in edges:
    G.add_edge(u,v,distance=d)
    G.add_edge(v,u,distance=d)

# ════════════════════════════════════════════════════════════════
#  SECTION 3 — CSP HELPERS
# ════════════════════════════════════════════════════════════════
def detect_conflicts(df):
    conflicts = []
    records = df.to_dict("records")
    for i in range(len(records)):
        for j in range(i+1, len(records)):
            ri,rj = records[i],records[j]
            if (ri["Origin"]==rj["Origin"] and ri["Destination"]==rj["Destination"]):
                if abs(rj["Effective_Arrival"]-ri["Effective_Departure"]) < MIN_GAP:
                    conflicts.append((ri["Train_ID"],rj["Train_ID"],"Track Conflict"))
            if (ri["Origin"]==rj["Origin"] and ri["Platform"]==rj["Platform"]):
                if not (ri["Effective_Departure"]<=rj["Effective_Arrival"] or
                        rj["Effective_Departure"]<=ri["Effective_Arrival"]):
                    conflicts.append((ri["Train_ID"],rj["Train_ID"],"Platform Conflict"))
    return conflicts

# ════════════════════════════════════════════════════════════════
#  SECTION 4 — OR OBJECTIVE
# ════════════════════════════════════════════════════════════════
def objective_function(df):
    pw = {1:3.0, 2:2.0, 3:1.0}
    df = df.copy()
    df["Weight"]         = df["Priority"].map(pw)
    df["Weighted_Delay"] = df["Delay"] * df["Weight"]
    return df["Weighted_Delay"].sum(), df["Delay"].sum(), df["Delay"].mean()

# ════════════════════════════════════════════════════════════════
#  SECTION 5 — HEURISTIC SCHEDULER
# ════════════════════════════════════════════════════════════════
def heuristic_schedule(df_input):
    df = df_input.copy()
    df = df.sort_values(["Priority","Effective_Arrival"],
                        ascending=[True,True]).reset_index(drop=True)
    plat_last  = defaultdict(lambda: defaultdict(lambda: -999))
    track_last = defaultdict(lambda: -999)
    causes = []
    for idx, row in df.iterrows():
        origin,dest = row["Origin"], row["Destination"]
        tk    = (origin, dest)
        plat  = row["Platform"]
        e_arr = row["Effective_Arrival"]
        e_dep = row["Effective_Departure"]
        added = 0; cause = "None"

        if track_last[tk] + MIN_GAP > e_arr:
            added = max(added, (track_last[tk]+MIN_GAP) - e_arr)
            cause = "Track Conflict"
        if plat_last[origin][plat] + MIN_GAP > e_arr:
            added = max(added, (plat_last[origin][plat]+MIN_GAP) - e_arr)
            cause = "Platform Unavailability" if cause=="None" else cause

        if added > 0:
            df.at[idx,"Effective_Arrival"]   += added
            df.at[idx,"Effective_Departure"] += added
            df.at[idx,"Delay"]               += added
            e_arr += added; e_dep += added

        causes.append(cause)
        track_last[tk]            = e_dep
        plat_last[origin][plat]   = e_dep

    df["Delay_Cause"] = causes
    return df

def dynamic_reschedule(df_s):
    current, iters = df_s.copy(), 0
    log = []
    while iters < 10:
        conflicts = detect_conflicts(current)
        if not conflicts: break
        log.append(f"Iteration {iters+1}: {len(conflicts)} conflict(s) resolved")
        current = heuristic_schedule(current)
        iters  += 1
    return current, iters, log

# ════════════════════════════════════════════════════════════════
#  RUN PIPELINE
# ════════════════════════════════════════════════════════════════
df_scheduled              = heuristic_schedule(df_original)
df_optimized, iters, rlog = dynamic_reschedule(df_scheduled)
df_optimized              = df_optimized.sort_values("Train_ID").reset_index(drop=True)

wd_b, td_b, avg_b = objective_function(df_original)
wd_a, td_a, avg_a = objective_function(df_optimized)
improvement = round(((wd_b-wd_a)/wd_b*100) if wd_b>0 else 0, 1)

# ════════════════════════════════════════════════════════════════
#  CHART HELPERS
# ════════════════════════════════════════════════════════════════
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

BG    = "#0d1117"; PANEL = "#161b22"; GRID = "#21262d"
TEXT  = "#e6edf3"; MUTED = "#8b949e"
BLUE  = "#58a6ff"; GREEN = "#3fb950"; RED  = "#f85149"
YLW   = "#d29922"; PRP   = "#bc8cff"; ORG  = "#f0883e"

trains = df_original["Train_ID"].tolist()
x      = np.arange(len(trains)); w = 0.35

# ── Chart 1: Delay before vs after ───────────────────────────────
fig1, ax = plt.subplots(figsize=(10,5), facecolor=BG)
ax.set_facecolor(PANEL)
b1 = ax.bar(x-w/2, df_original["Delay"],  w, color=RED,   alpha=0.85, label="Before", zorder=3)
b2 = ax.bar(x+w/2, df_optimized["Delay"], w, color=GREEN, alpha=0.85, label="After",  zorder=3)
ax.set_xticks(x); ax.set_xticklabels(trains, color=TEXT, fontsize=9)
ax.set_ylabel("Delay (minutes)", color=MUTED, fontsize=10)
ax.set_title("Delay Before vs After Rescheduling", color=TEXT, fontsize=13, pad=12)
ax.tick_params(colors=MUTED); ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
for sp in ax.spines.values(): sp.set_edgecolor(GRID)
ax.legend(facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID, fontsize=9)
for bar in b1:
    if bar.get_height()>0:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                f"{bar.get_height():.0f}", ha="center", color=RED, fontsize=8)
for bar in b2:
    if bar.get_height()>0:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                f"{bar.get_height():.0f}", ha="center", color=GREEN, fontsize=8)
plt.tight_layout()
chart1 = fig_to_b64(fig1); plt.close()

# ── Chart 2: Priority-wise delay ────────────────────────────────
fig2, ax = plt.subplots(figsize=(7,5), facecolor=BG)
ax.set_facecolor(PANEL)
pb = df_original.groupby("Priority")["Delay"].sum()
pa = df_optimized.groupby("Priority")["Delay"].sum()
px = np.arange(1,4)
ax.bar(px-w/2, [pb.get(p,0) for p in px], w, color=RED,   alpha=0.85, label="Before", zorder=3)
ax.bar(px+w/2, [pa.get(p,0) for p in px], w, color=GREEN, alpha=0.85, label="After",  zorder=3)
ax.set_xticks(px); ax.set_xticklabels(["Priority 1\n(High)","Priority 2\n(Med)","Priority 3\n(Low)"],
                                        color=TEXT, fontsize=9)
ax.set_ylabel("Total Delay (min)", color=MUTED, fontsize=10)
ax.set_title("Total Delay by Priority Level", color=TEXT, fontsize=13, pad=12)
ax.tick_params(colors=MUTED); ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
for sp in ax.spines.values(): sp.set_edgecolor(GRID)
ax.legend(facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID, fontsize=9)
plt.tight_layout()
chart2 = fig_to_b64(fig2); plt.close()

# ── Chart 3: Network graph ────────────────────────────────────────
fig3, ax = plt.subplots(figsize=(8,5), facecolor=BG)
ax.set_facecolor(PANEL)
pos = {"Station_A":(0,1),"Station_B":(1,2),"Station_C":(2,1),
       "Station_D":(3,2),"Station_E":(4,1)}
el  = {(u,v):f"{d['distance']}km" for u,v,d in G.edges(data=True)
       if pos[u][0]<pos[v][0]}
nx.draw_networkx_nodes(G, pos, ax=ax, node_size=900, node_color=BLUE, alpha=0.9)
nx.draw_networkx_labels(G, pos, ax=ax, font_color=BG, font_size=7, font_weight="bold")
nx.draw_networkx_edges(G, pos, ax=ax, edge_color=MUTED, arrows=False, width=2, alpha=0.6)
nx.draw_networkx_edge_labels(G, pos, el, ax=ax, font_color=YLW, font_size=8)
ax.set_title("Railway Network Topology", color=TEXT, fontsize=13, pad=12)
ax.axis("off")
plt.tight_layout()
chart3 = fig_to_b64(fig3); plt.close()

# ── Chart 4: Weighted delay donut ────────────────────────────────
fig4, ax = plt.subplots(figsize=(6,5), facecolor=BG)
ax.set_facecolor(PANEL)
pw = {1:3.0,2:2.0,3:1.0}
df_w = df_optimized.copy()
df_w["WD"] = df_w["Delay"]*df_w["Priority"].map(pw)
grp = df_w.groupby("Priority")["WD"].sum()
labels = [f"P{p} ({'High' if p==1 else 'Med' if p==2 else 'Low'})" for p in grp.index]
colors = [BLUE, ORG, PRP]
wedges, texts, autotexts = ax.pie(
    grp.values, labels=labels, autopct="%1.0f%%",
    colors=colors[:len(grp)], startangle=140,
    wedgeprops=dict(width=0.5, edgecolor=BG, linewidth=2),
    textprops=dict(color=TEXT, fontsize=9))
for at in autotexts: at.set_color(BG); at.set_fontsize(8); at.set_fontweight("bold")
ax.set_title("Weighted Delay Distribution", color=TEXT, fontsize=13, pad=12)
plt.tight_layout()
chart4 = fig_to_b64(fig4); plt.close()

# ── Chart 5: Timeline Gantt ───────────────────────────────────────
fig5, axes = plt.subplots(1,2, figsize=(14,6), facecolor=BG)
pcolors = {1:BLUE, 2:ORG, 3:PRP}
for ax, df_p, title in [(axes[0], df_original,"Original Schedule"),
                         (axes[1], df_optimized,"Optimized Schedule")]:
    ax.set_facecolor(PANEL)
    yticks, ylabels = [], []
    for i, (_, row) in enumerate(df_p.iterrows()):
        c = pcolors[row["Priority"]]
        ax.barh(i, row.get("Effective_Departure", row["Departure_Time"]+row["Delay"]) -
                   row.get("Effective_Arrival",   row["Arrival_Time"]+row["Delay"]),
                left=row.get("Effective_Arrival", row["Arrival_Time"]+row["Delay"]),
                height=0.6, color=c, alpha=0.85, edgecolor=BG, linewidth=1)
        yticks.append(i); ylabels.append(row["Train_ID"])
    ax.set_yticks(yticks); ax.set_yticklabels(ylabels, color=TEXT, fontsize=8)
    ax.set_xlabel("Time (minutes)", color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=12, pad=8)
    ax.tick_params(colors=MUTED); ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)

legend_els = [mpatches.Patch(color=BLUE,label="Priority 1 (High)"),
              mpatches.Patch(color=ORG, label="Priority 2 (Med)"),
              mpatches.Patch(color=PRP, label="Priority 3 (Low)")]
fig5.legend(handles=legend_els, loc="lower center", ncol=3,
            facecolor=PANEL, labelcolor=TEXT, edgecolor=GRID, fontsize=9)
plt.tight_layout(rect=[0,0.06,1,1])
chart5 = fig_to_b64(fig5); plt.close()

# ════════════════════════════════════════════════════════════════
#  BUILD TABLE HTML
# ════════════════════════════════════════════════════════════════
def df_to_html_rows(df, cols, highlight_col=None, high_val=None, color="#f8514933"):
    rows = ""
    for _, r in df.iterrows():
        cells = ""
        for c in cols:
            val = r[c]
            cls = ""
            if c == "Priority":
                badge = {"1":"badge-high","2":"badge-med","3":"badge-low"}.get(str(val),"")
                cells += f'<td><span class="badge {badge}">P{val}</span></td>'
                continue
            if c == "Delay_Cause" and val != "None":
                cells += f'<td><span class="cause-tag">{val}</span></td>'
                continue
            if c == "Delay" and isinstance(val, (int,float)) and val > 0:
                cells += f'<td class="delay-val">{val}</td>'
                continue
            cells += f"<td>{val}</td>"
        rows += f"<tr>{cells}</tr>"
    return rows

orig_rows = df_to_html_rows(df_original,
    ["Train_ID","Origin","Destination","Arrival_Time","Departure_Time","Delay","Priority","Platform"])
opt_rows  = df_to_html_rows(df_optimized,
    ["Train_ID","Origin","Destination","Effective_Arrival","Effective_Departure","Delay","Priority","Platform","Delay_Cause"])

algo_steps = [
    ("Step 1", "Sort trains by Priority (1=High first), then Effective Arrival time."),
    ("Step 2", "Initialise resource tables: track_timeline[(origin,dest)] and platform_timeline[station][platform] = last departure time."),
    ("Step 3", "For each train T in sorted order: check track timeline — if last_dep + MIN_GAP &gt; T.arrival → conflict exists."),
    ("Step 4", "Check platform timeline — if platform still occupied → conflict exists."),
    ("Step 5", "If conflict: added_delay = gap needed to satisfy MIN_GAP. Update T.arrival, T.departure, T.delay."),
    ("Step 6", "Record delay cause: Track Conflict / Platform Unavailability / None."),
    ("Step 7", "Update resource timelines with new departure time."),
    ("Step 8", "Run dynamic loop: re-detect conflicts → re-schedule until zero conflicts (max 10 iterations)."),
    ("Step 9", "Compute OR objective: Σ(delay × priority_weight) to evaluate schedule quality."),
    ("Step 10","Output original vs optimised schedule with metrics."),
]
algo_html = "".join(f"""
<div class="step-card">
  <div class="step-num">{s}</div>
  <div class="step-desc">{d}</div>
</div>""" for s,d in algo_steps)

csp_items = [
    ("Variables", "Train schedule tuples: (Effective_Arrival, Effective_Departure, Platform) for each Train_ID"),
    ("Domain", "Arrival ∈ [0, 120] minutes &nbsp;|&nbsp; Platform ∈ [1, PLATFORM_CAP[station]]"),
    ("Constraint 1", "One train per track segment at a time — minimum gap of 5 minutes between successive trains"),
    ("Constraint 2", "Platform occupancy windows must not overlap at the same station"),
    ("Constraint 3", "Effective_Departure ≥ Effective_Arrival + dwell_time for all trains"),
    ("Constraint 4", "No two trains share the same platform at the same station at the same time"),
]
csp_html = "".join(f"""
<div class="csp-row">
  <div class="csp-label">{l}</div>
  <div class="csp-val">{v}</div>
</div>""" for l,v in csp_items)

# ════════════════════════════════════════════════════════════════
#  FULL HTML
# ════════════════════════════════════════════════════════════════
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AI Train Rescheduling — CSP + OR</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
:root{{
  --bg:#0d1117;--panel:#161b22;--panel2:#1c2128;
  --border:#30363d;--text:#e6edf3;--muted:#8b949e;
  --blue:#58a6ff;--green:#3fb950;--red:#f85149;
  --ylw:#d29922;--prp:#bc8cff;--org:#f0883e;
}}
*{{margin:0;padding:0;box-sizing:border-box}}
html{{scroll-behavior:smooth}}
body{{background:var(--bg);color:var(--text);font-family:"Syne",sans-serif;line-height:1.6}}

/* ── NAV ── */
nav{{
  position:sticky;top:0;z-index:100;
  background:rgba(13,17,23,0.92);backdrop-filter:blur(12px);
  border-bottom:1px solid var(--border);
  display:flex;align-items:center;justify-content:space-between;
  padding:0 2rem;height:56px;
}}
.nav-logo{{font-size:1rem;font-weight:800;color:var(--blue);letter-spacing:-0.5px}}
.nav-logo span{{color:var(--text)}}
.nav-links{{display:flex;gap:1.5rem}}
.nav-links a{{color:var(--muted);text-decoration:none;font-size:0.82rem;font-weight:600;
              letter-spacing:0.5px;transition:color .2s}}
.nav-links a:hover{{color:var(--blue)}}

/* ── HERO ── */
.hero{{
  padding:5rem 2rem 4rem;text-align:center;
  background:radial-gradient(ellipse 80% 50% at 50% -10%,rgba(88,166,255,.12),transparent);
  border-bottom:1px solid var(--border);
}}
.hero-tag{{display:inline-block;background:rgba(88,166,255,.1);border:1px solid rgba(88,166,255,.3);
           color:var(--blue);font-size:0.72rem;font-weight:700;letter-spacing:2px;
           padding:.3rem .9rem;border-radius:20px;margin-bottom:1.2rem;text-transform:uppercase}}
.hero h1{{font-size:clamp(2rem,5vw,3.6rem);font-weight:800;line-height:1.1;
          letter-spacing:-2px;margin-bottom:1rem}}
.hero h1 em{{font-style:normal;color:var(--blue)}}
.hero p{{color:var(--muted);font-size:1.05rem;max-width:580px;margin:0 auto 2rem}}
.hero-stats{{display:flex;justify-content:center;gap:2rem;flex-wrap:wrap}}
.hstat{{text-align:center}}
.hstat-val{{font-size:2rem;font-weight:800;color:var(--blue)}}
.hstat-lbl{{font-size:0.75rem;color:var(--muted);letter-spacing:1px;text-transform:uppercase}}

/* ── SECTIONS ── */
.section{{padding:4rem 2rem;max-width:1200px;margin:0 auto}}
.section-header{{margin-bottom:2.5rem}}
.section-tag{{font-size:0.72rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;
              color:var(--blue);margin-bottom:.4rem}}
.section-header h2{{font-size:1.9rem;font-weight:800;letter-spacing:-1px}}
.section-header p{{color:var(--muted);font-size:.95rem;margin-top:.4rem}}
hr.divider{{border:none;border-top:1px solid var(--border);margin:0}}

/* ── METRIC CARDS ── */
.metric-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1rem}}
.mcard{{background:var(--panel);border:1px solid var(--border);border-radius:12px;
        padding:1.4rem 1.6rem;transition:border-color .2s}}
.mcard:hover{{border-color:var(--blue)}}
.mcard-label{{font-size:0.75rem;font-weight:600;letter-spacing:1px;text-transform:uppercase;
              color:var(--muted);margin-bottom:.5rem}}
.mcard-val{{font-size:2rem;font-weight:800;line-height:1}}
.mcard-sub{{font-size:0.8rem;color:var(--muted);margin-top:.3rem}}
.c-blue{{color:var(--blue)}}.c-green{{color:var(--green)}}
.c-red{{color:var(--red)}}.c-ylw{{color:var(--ylw)}}.c-prp{{color:var(--prp)}}

/* ── TABLES ── */
.table-wrap{{overflow-x:auto;border:1px solid var(--border);border-radius:12px}}
table{{width:100%;border-collapse:collapse;font-size:0.85rem;font-family:"JetBrains Mono",monospace}}
thead tr{{background:var(--panel2);border-bottom:1px solid var(--border)}}
th{{padding:.75rem 1rem;text-align:left;color:var(--muted);font-size:.72rem;
    letter-spacing:1px;text-transform:uppercase;font-weight:600}}
td{{padding:.7rem 1rem;border-bottom:1px solid rgba(48,54,61,.5);color:var(--text)}}
tbody tr:last-child td{{border-bottom:none}}
tbody tr:hover{{background:rgba(88,166,255,.04)}}
.delay-val{{color:var(--red);font-weight:700}}
.badge{{display:inline-block;font-size:.7rem;font-weight:700;padding:.15rem .5rem;
        border-radius:6px;letter-spacing:.5px}}
.badge-high{{background:rgba(248,81,73,.15);color:var(--red)}}
.badge-med{{background:rgba(240,136,62,.15);color:var(--org)}}
.badge-low{{background:rgba(188,140,255,.15);color:var(--prp)}}
.cause-tag{{display:inline-block;background:rgba(210,153,34,.12);border:1px solid rgba(210,153,34,.3);
            color:var(--ylw);font-size:.72rem;padding:.1rem .5rem;border-radius:6px}}

/* ── CHARTS ── */
.chart-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:1.5rem}}
.chart-card{{background:var(--panel);border:1px solid var(--border);border-radius:12px;
             padding:1rem;overflow:hidden}}
.chart-card img{{width:100%;border-radius:8px;display:block}}
.chart-card h4{{font-size:.85rem;font-weight:700;color:var(--muted);
                letter-spacing:.5px;text-transform:uppercase;margin-bottom:.8rem}}
.chart-full{{background:var(--panel);border:1px solid var(--border);border-radius:12px;
             padding:1rem;overflow:hidden;margin-bottom:1.5rem}}
.chart-full img{{width:100%;border-radius:8px;display:block}}
.chart-full h4{{font-size:.85rem;font-weight:700;color:var(--muted);
                letter-spacing:.5px;text-transform:uppercase;margin-bottom:.8rem}}

/* ── CSP BLOCK ── */
.csp-block{{background:var(--panel);border:1px solid var(--border);border-radius:12px;overflow:hidden}}
.csp-row{{display:grid;grid-template-columns:200px 1fr;border-bottom:1px solid var(--border);
          transition:background .15s}}
.csp-row:last-child{{border-bottom:none}}
.csp-row:hover{{background:rgba(88,166,255,.04)}}
.csp-label{{padding:.9rem 1.2rem;font-size:.78rem;font-weight:700;letter-spacing:.5px;
            text-transform:uppercase;color:var(--blue);background:var(--panel2)}}
.csp-val{{padding:.9rem 1.2rem;font-size:.88rem;color:var(--text);
          font-family:"JetBrains Mono",monospace}}

/* ── ALGO STEPS ── */
.steps-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem}}
.step-card{{background:var(--panel);border:1px solid var(--border);border-radius:12px;
            padding:1.2rem 1.4rem;display:flex;gap:1rem;align-items:flex-start;
            transition:border-color .2s}}
.step-card:hover{{border-color:var(--blue)}}
.step-num{{background:rgba(88,166,255,.12);border:1px solid rgba(88,166,255,.3);
           color:var(--blue);font-size:.72rem;font-weight:800;letter-spacing:.5px;
           padding:.25rem .7rem;border-radius:6px;white-space:nowrap;flex-shrink:0}}
.step-desc{{font-size:.86rem;color:var(--muted);line-height:1.5}}

/* ── OR FORMULA ── */
.formula-box{{background:var(--panel);border:1px solid var(--border);border-radius:12px;
              padding:2rem;text-align:center}}
.formula{{font-family:"JetBrains Mono",monospace;font-size:1.15rem;color:var(--blue);
          background:rgba(88,166,255,.06);border:1px solid rgba(88,166,255,.2);
          border-radius:8px;padding:1.2rem 2rem;display:inline-block;margin:1rem 0}}
.formula-note{{color:var(--muted);font-size:.88rem}}

/* ── FOOTER ── */
footer{{border-top:1px solid var(--border);padding:2rem;text-align:center;
        color:var(--muted);font-size:.82rem}}

/* ── TABS ── */
.tabs{{display:flex;gap:.5rem;margin-bottom:1rem}}
.tab{{padding:.4rem 1rem;border-radius:6px;font-size:.82rem;font-weight:700;cursor:pointer;
      border:1px solid var(--border);color:var(--muted);background:var(--panel);
      transition:all .2s}}
.tab.active{{background:rgba(88,166,255,.12);border-color:var(--blue);color:var(--blue)}}
.tab-panel{{display:none}}.tab-panel.active{{display:block}}

@media(max-width:640px){{
  .chart-grid{{grid-template-columns:1fr}}
  .csp-row{{grid-template-columns:1fr}}
  .csp-label{{border-bottom:1px solid var(--border)}}
  .hero h1{{font-size:2rem}}
}}
</style>
</head>
<body>

<nav>
  <div class="nav-logo">🚆 <span>Train</span>Reschedule<em style="color:var(--blue)">AI</em></div>
  <div class="nav-links">
    <a href="#overview">Overview</a>
    <a href="#csp">CSP</a>
    <a href="#algorithm">Algorithm</a>
    <a href="#schedules">Schedules</a>
    <a href="#charts">Charts</a>
    <a href="#metrics">Metrics</a>
  </div>
</nav>

<!-- HERO -->
<section class="hero">
  <div class="hero-tag">Mini Project · CSP + Operations Research</div>
  <h1>AI-Based Dynamic<br/><em>Train Rescheduling</em></h1>
  <p>Constraint Satisfaction Problem formulation with priority-weighted Operations Research objective function and heuristic-based dynamic conflict resolution.</p>
  <div class="hero-stats">
    <div class="hstat"><div class="hstat-val c-blue">10</div><div class="hstat-lbl">Trains</div></div>
    <div class="hstat"><div class="hstat-val c-green">5</div><div class="hstat-lbl">Stations</div></div>
    <div class="hstat"><div class="hstat-val c-ylw">7</div><div class="hstat-lbl">Track Segments</div></div>
    <div class="hstat"><div class="hstat-val c-prp">4</div><div class="hstat-lbl">CSP Constraints</div></div>
    <div class="hstat"><div class="hstat-val c-org">{iters}</div><div class="hstat-lbl">Reschedule Iterations</div></div>
  </div>
</section>
<hr class="divider"/>

<!-- OVERVIEW / METRICS -->
<section class="section" id="overview">
  <div class="section-header">
    <div class="section-tag">Overview</div>
    <h2>Key Performance Metrics</h2>
    <p>Before and after applying the heuristic scheduler with dynamic conflict resolution.</p>
  </div>
  <div class="metric-grid">
    <div class="mcard">
      <div class="mcard-label">Total Delay — Before</div>
      <div class="mcard-val c-red">{int(td_b)} min</div>
      <div class="mcard-sub">Across all 10 trains</div>
    </div>
    <div class="mcard">
      <div class="mcard-label">Total Delay — After</div>
      <div class="mcard-val c-green">{int(td_a)} min</div>
      <div class="mcard-sub">After conflict resolution</div>
    </div>
    <div class="mcard">
      <div class="mcard-label">Avg Delay — Before</div>
      <div class="mcard-val c-ylw">{avg_b:.2f} min</div>
      <div class="mcard-sub">Per train average</div>
    </div>
    <div class="mcard">
      <div class="mcard-label">Avg Delay — After</div>
      <div class="mcard-val c-blue">{avg_a:.2f} min</div>
      <div class="mcard-sub">Per train average</div>
    </div>
    <div class="mcard">
      <div class="mcard-label">Weighted Delay — Before</div>
      <div class="mcard-val c-red">{wd_b:.1f}</div>
      <div class="mcard-sub">Σ(delay × priority_wt)</div>
    </div>
    <div class="mcard">
      <div class="mcard-label">Weighted Delay — After</div>
      <div class="mcard-val c-green">{wd_a:.1f}</div>
      <div class="mcard-sub">Σ(delay × priority_wt)</div>
    </div>
  </div>
</section>
<hr class="divider"/>

<!-- CSP -->
<section class="section" id="csp">
  <div class="section-header">
    <div class="section-tag">Constraint Satisfaction Problem</div>
    <h2>CSP Formulation</h2>
    <p>Formal definition of variables, domains, and constraints used to model the train scheduling problem.</p>
  </div>
  <div class="csp-block">{csp_html}</div>
</section>
<hr class="divider"/>

<!-- OR -->
<section class="section" id="or">
  <div class="section-header">
    <div class="section-tag">Operations Research</div>
    <h2>Objective Function</h2>
    <p>Priority-weighted delay minimisation drives the scheduling decisions.</p>
  </div>
  <div class="formula-box">
    <div class="formula">Minimize &nbsp; Z = Σ ( delay_i × priority_weight_i )</div>
    <div class="formula-note">
      where priority_weight: &nbsp;
      <strong style="color:var(--red)">P1 = 3.0</strong> &nbsp;|&nbsp;
      <strong style="color:var(--org)">P2 = 2.0</strong> &nbsp;|&nbsp;
      <strong style="color:var(--prp)">P3 = 1.0</strong>
      <br/><br/>
      Higher-priority trains carry a heavier penalty per minute of delay,<br/>
      forcing the scheduler to protect them from conflicts first.
    </div>
  </div>
</section>
<hr class="divider"/>

<!-- ALGORITHM -->
<section class="section" id="algorithm">
  <div class="section-header">
    <div class="section-tag">Algorithm</div>
    <h2>Step-by-Step Scheduling Algorithm</h2>
    <p>Heuristic priority-based scheduling with iterative dynamic conflict resolution.</p>
  </div>
  <div class="steps-grid">{algo_html}</div>
</section>
<hr class="divider"/>

<!-- SCHEDULES -->
<section class="section" id="schedules">
  <div class="section-header">
    <div class="section-tag">Schedule Tables</div>
    <h2>Original vs Optimised Schedule</h2>
  </div>
  <div class="tabs">
    <div class="tab active" onclick="switchTab('orig',this)">Original Schedule</div>
    <div class="tab" onclick="switchTab('opt',this)">Optimised Schedule</div>
  </div>
  <div id="tab-orig" class="tab-panel active">
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th>Train ID</th><th>Origin</th><th>Destination</th>
          <th>Arrival</th><th>Departure</th><th>Delay</th>
          <th>Priority</th><th>Platform</th>
        </tr></thead>
        <tbody>{orig_rows}</tbody>
      </table>
    </div>
  </div>
  <div id="tab-opt" class="tab-panel">
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th>Train ID</th><th>Origin</th><th>Destination</th>
          <th>Eff. Arrival</th><th>Eff. Departure</th><th>Delay</th>
          <th>Priority</th><th>Platform</th><th>Delay Cause</th>
        </tr></thead>
        <tbody>{opt_rows}</tbody>
      </table>
    </div>
  </div>
</section>
<hr class="divider"/>

<!-- CHARTS -->
<section class="section" id="charts">
  <div class="section-header">
    <div class="section-tag">Visualizations</div>
    <h2>Charts &amp; Analysis</h2>
  </div>

  <div class="chart-full">
    <h4>🚄 Train Schedule Timeline (Gantt)</h4>
    <img src="data:image/png;base64,{chart5}" alt="Gantt"/>
  </div>

  <div class="chart-grid">
    <div class="chart-card">
      <h4>📊 Delay Before vs After</h4>
      <img src="data:image/png;base64,{chart1}" alt="Delay comparison"/>
    </div>
    <div class="chart-card">
      <h4>🎯 Delay by Priority Level</h4>
      <img src="data:image/png;base64,{chart2}" alt="Priority delay"/>
    </div>
    <div class="chart-card">
      <h4>🗺️ Railway Network Topology</h4>
      <img src="data:image/png;base64,{chart3}" alt="Network"/>
    </div>
    <div class="chart-card">
      <h4>🍩 Weighted Delay Distribution</h4>
      <img src="data:image/png;base64,{chart4}" alt="Donut"/>
    </div>
  </div>
</section>
<hr class="divider"/>

<!-- DELAY CAUSES -->
<section class="section" id="metrics">
  <div class="section-header">
    <div class="section-tag">Delay Causes</div>
    <h2>Simulation Causes &amp; Resolution Log</h2>
  </div>
  <div class="metric-grid" style="margin-bottom:1.5rem">
    <div class="mcard">
      <div class="mcard-label">Track Conflict</div>
      <div class="mcard-val c-red">{sum(1 for r in df_optimized.itertuples() if r.Delay_Cause=="Track Conflict")}</div>
      <div class="mcard-sub">Two trains too close on same segment</div>
    </div>
    <div class="mcard">
      <div class="mcard-label">Platform Unavailability</div>
      <div class="mcard-val c-ylw">{sum(1 for r in df_optimized.itertuples() if r.Delay_Cause=="Platform Unavailability")}</div>
      <div class="mcard-sub">Platform occupied on arrival</div>
    </div>
    <div class="mcard">
      <div class="mcard-label">No Conflict</div>
      <div class="mcard-val c-green">{sum(1 for r in df_optimized.itertuples() if r.Delay_Cause=="None")}</div>
      <div class="mcard-sub">Scheduled without issue</div>
    </div>
    <div class="mcard">
      <div class="mcard-label">Rescheduling Iterations</div>
      <div class="mcard-val c-prp">{iters}</div>
      <div class="mcard-sub">Dynamic loops to convergence</div>
    </div>
  </div>
  {"".join(f'<div style="background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:.7rem 1rem;margin-bottom:.5rem;font-size:.85rem;color:var(--muted);font-family:JetBrains Mono,monospace">✓ {l}</div>' for l in (rlog or ["No additional iterations needed — schedule converged on first pass."]))}
</section>

<footer>
  Built with Python · pandas · numpy · matplotlib · networkx &nbsp;|&nbsp;
  AI-Based Dynamic Train Rescheduling using CSP + Operations Research
</footer>

<script>
function switchTab(id, el) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-'+id).classList.add('active');
  el.classList.add('active');
}}
</script>
</body>
</html>"""

# ════════════════════════════════════════════════════════════════
#  SAVE + DISPLAY IN COLAB
# ════════════════════════════════════════════════════════════════
output_file = "train_schedule.html"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(html)

print(f"✅ Website saved as: {output_file}")
print(f"   Size: {len(html)//1024} KB")
print()
print("📊 Simulation Results:")
print(f"   Total Delay Before : {int(td_b)} min")
print(f"   Total Delay After  : {int(td_a)} min")
print(f"   Weighted Delay     : {wd_b:.1f} → {wd_a:.1f}")
print(f"   Iterations         : {iters}")

# Display inline in Colab
try:
    from IPython.display import IFrame, display, HTML
    display(HTML(f'<a href="{output_file}" target="_blank" style="font-size:16px;color:#58a6ff">🔗 Open train_schedule.html in new tab</a>'))
    display(IFrame(src=output_file, width="100%", height="900px"))
except:
    print("\n💡 To view: download train_schedule.html and open in your browser.")
    print("   In Colab: Files panel → right-click train_schedule.html → Download")

"""Block Blast RL Dashboard — Streamlit, port 8502.

Çalıştırma:
    streamlit run dashboard/app.py --server.port 8502
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Repo root'u path'e ekle
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.data import (
    load_config,
    load_eval_jsons,
    load_tb_scalars,
    latest_step_for_run,
)


st.set_page_config(page_title="Block Blast RL", layout="wide")

CFG = load_config(str(ROOT / "dashboard" / "config.yaml"))
EVAL_DF = load_eval_jsons(ROOT / CFG.get("eval_results_dir", "eval_results"))
RUNS_DIR = ROOT / CFG.get("runs_dir", "logs/tensorboard")
CHAMPION = CFG.get("champion", "v12_bc_only")


def _format_eval_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    cols = [
        "run_name", "category", "ep_len_mean", "ep_len_median", "ep_len_max",
        "score_mean", "clears_per_ep_mean", "clears_per_move", "n_episodes",
    ]
    cols = [c for c in cols if c in df.columns]
    out = df[cols].copy()
    out = out.sort_values("ep_len_mean", ascending=False, na_position="last")
    return out.reset_index(drop=True)


# ===========================================================================
# Sidebar
# ===========================================================================
st.sidebar.title("Block Blast RL")
st.sidebar.markdown(f"**Champion**: `{CHAMPION}`")
st.sidebar.markdown(f"Eval kayıtları: **{len(EVAL_DF)}**")

# ===========================================================================
# Tabs
# ===========================================================================
tabs = st.tabs([
    "Overview",
    "Training Curves",
    "Policy Comparison",
    "Scaling Ablation",
    "Diagnostic",
    "Live Monitor",
])

# ---------- Tab 1: Overview ----------
with tabs[0]:
    st.header("Tüm Policies — Eval Tablosu")
    if EVAL_DF.empty:
        st.warning("eval_results/ boş. `python scripts/populate_eval_jsons.py` çalıştır.")
    else:
        formatted = _format_eval_table(EVAL_DF)
        # Champion + Greedy B yatay highlight (görsel marker)
        def _highlight(row):
            if row["run_name"] == CHAMPION:
                return ["background-color: #d4edda"] * len(row)
            if row["run_name"] == "baselines_greedy_b":
                return ["background-color: #fff3cd"] * len(row)
            if row["run_name"] == "baselines_greedy_c":
                return ["background-color: #cfe2ff"] * len(row)
            return [""] * len(row)
        st.dataframe(formatted.style.apply(_highlight, axis=1), use_container_width=True)

        st.subheader("ep_len mean — bar chart")
        bar_df = formatted.dropna(subset=["ep_len_mean"]).copy()
        fig = px.bar(
            bar_df, x="run_name", y="ep_len_mean", color="category",
            text=bar_df["ep_len_mean"].round(1),
            title="Tüm policies — ep_len mean (1000 ep, seed=12345)",
        )
        fig.update_layout(xaxis_tickangle=-45, height=500)
        # Greedy B yatay referans
        if "baselines_greedy_b" in bar_df["run_name"].values:
            fig.add_hline(y=42.7, line_dash="dash", line_color="orange",
                          annotation_text="Greedy B 42.7", annotation_position="top right")
        if "baselines_greedy_c" in bar_df["run_name"].values:
            fig.add_hline(y=75.3, line_dash="dash", line_color="blue",
                          annotation_text="Greedy C 75.3", annotation_position="top left")
        st.plotly_chart(fig, use_container_width=True)


# ---------- Tab 2: Training Curves ----------
with tabs[1]:
    st.header("Training Curves")
    runs_avail = sorted([p.name for p in RUNS_DIR.iterdir() if p.is_dir()]) if RUNS_DIR.exists() else []
    if not runs_avail:
        st.warning(f"TB run dir boş: {RUNS_DIR}")
    else:
        sel_runs = st.multiselect("Runs", runs_avail, default=runs_avail[:3])
        smoothing = st.slider("Smoothing (EMA factor)", 0.0, 0.95,
                              float(CFG.get("default_smoothing", 0.6)), 0.05)
        if sel_runs:
            df = load_tb_scalars(RUNS_DIR, run_filter=sel_runs)
            if df.empty:
                st.info("Seçilen run'larda scalar yok.")
            else:
                tags_avail = sorted(df["tag"].unique().tolist())
                default_tags = [t for t in [
                    "rollout/ep_len_mean", "rollout/ep_rew_mean",
                    "train/explained_variance", "train/value_loss",
                    "train/approx_kl", "train/clip_fraction",
                ] if t in tags_avail]
                sel_tags = st.multiselect("Tags", tags_avail, default=default_tags)

                if sel_tags:
                    sub = df[df["tag"].isin(sel_tags)].copy()
                    if smoothing > 0:
                        # EMA per (run, tag)
                        sub = sub.sort_values(["run_name", "tag", "step"])
                        sub["value"] = sub.groupby(["run_name", "tag"])["value"].transform(
                            lambda s: s.ewm(alpha=1 - smoothing, adjust=False).mean()
                        )
                    fig = px.line(
                        sub, x="step", y="value", color="run_name",
                        facet_row="tag", height=200 * len(sel_tags),
                        title="TB scalars",
                    )
                    fig.update_yaxes(matches=None)
                    # ep_len yatay referans
                    for i, t in enumerate(sel_tags):
                        if t == "rollout/ep_len_mean":
                            fig.add_hline(y=42.7, line_dash="dash", line_color="orange",
                                          row=len(sel_tags) - i, col=1,
                                          annotation_text="Greedy B")
                            fig.add_hline(y=75.3, line_dash="dash", line_color="blue",
                                          row=len(sel_tags) - i, col=1,
                                          annotation_text="Greedy C")
                    st.plotly_chart(fig, use_container_width=True)


# ---------- Tab 3: Policy Comparison ----------
with tabs[2]:
    st.header("Policy Comparison")
    if EVAL_DF.empty:
        st.warning("eval_results/ boş.")
    else:
        names = EVAL_DF["run_name"].tolist()
        sel = st.multiselect("Policy seç (2+)", names,
                             default=[CHAMPION, "baselines_greedy_b"])
        if len(sel) >= 2:
            sub = EVAL_DF[EVAL_DF["run_name"].isin(sel)].copy()
            cols = ["run_name", "ep_len_mean", "ep_len_median", "ep_len_max",
                    "score_mean", "clears_per_ep_mean", "clears_per_move"]
            cols = [c for c in cols if c in sub.columns]
            st.dataframe(sub[cols].reset_index(drop=True), use_container_width=True)

            # Radar chart — normalize
            metrics = ["ep_len_mean", "score_mean", "clears_per_ep_mean", "clears_per_move"]
            metrics = [m for m in metrics if m in sub.columns and sub[m].notna().any()]
            if metrics:
                # Normalize to max across selected
                norm = sub[metrics].copy().fillna(0)
                for m in metrics:
                    mx = norm[m].max()
                    if mx > 0:
                        norm[m] = norm[m] / mx
                fig = go.Figure()
                for _, row in sub.iterrows():
                    fig.add_trace(go.Scatterpolar(
                        r=[norm.loc[row.name, m] for m in metrics],
                        theta=metrics,
                        fill="toself",
                        name=row["run_name"],
                    ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    height=500, title="Normalize edilmiş metrik karşılaştırma",
                )
                st.plotly_chart(fig, use_container_width=True)


# ---------- Tab 4: Scaling Ablation ----------
with tabs[3]:
    st.header("Scaling Ablation — v14_v3 BC Greedy C JAX")
    scaling_runs = ["v14_v3_bc_5k", "v14_v3_bc_25k", "v14_v3_bc_50k", "v14_v3_bc_100k"]
    sub = EVAL_DF[EVAL_DF["run_name"].isin(scaling_runs)].copy() if not EVAL_DF.empty else pd.DataFrame()
    if sub.empty:
        st.info("v14_v3 BC eval kayıtları henüz yok. 100K gen + 4 BC training tamamlanınca dolar.")
    else:
        sub["dataset_size"] = sub["run_name"].str.extract(r"_bc_(\d+)k").astype(int) * 1000
        sub = sub.sort_values("dataset_size")
        st.dataframe(sub[["run_name", "dataset_size", "ep_len_mean",
                          "ep_len_median", "ep_len_max", "score_mean"]],
                     use_container_width=True)
        fig = px.line(sub, x="dataset_size", y="ep_len_mean",
                      markers=True, log_x=True,
                      title="Dataset size (log) vs BC ep_len mean")
        fig.add_hline(y=27.0, line_dash="dash", line_color="green",
                      annotation_text="v12 BC champion")
        fig.add_hline(y=75.3, line_dash="dash", line_color="blue",
                      annotation_text="Greedy C")
        st.plotly_chart(fig, use_container_width=True)


# ---------- Tab 5: Diagnostic ----------
with tabs[4]:
    st.header("Diagnostic")
    if not EVAL_DF.empty:
        chrono = CFG.get("chronological_order", [])
        sub = EVAL_DF.copy()
        # Chronological order
        order_map = {n: i for i, n in enumerate(chrono)}
        sub["_order"] = sub["run_name"].map(lambda n: order_map.get(n, 999))
        sub = sub.sort_values("_order")
        fig = px.bar(sub, x="run_name", y="ep_len_mean", color="category",
                     title="Kronolojik ep_len mean — deney sırası",
                     text=sub["ep_len_mean"].round(1))
        fig.update_layout(xaxis_tickangle=-45, height=450)
        st.plotly_chart(fig, use_container_width=True)

    # Final 1M training metrics — TB son değerler
    if RUNS_DIR.exists():
        st.subheader("Son TB training metrikleri (last value per run/tag)")
        rl_runs = ["v6b_jax_512x64_1", "v7_v5reward_1", "v8_gamma_anneal_1",
                   "v9_capacity_1", "v11_clear_pressure_1", "v12_bc_ppo_1",
                   "v13_bc_value_ppo_2"]
        avail = [r for r in rl_runs if (RUNS_DIR / r).exists()]
        if avail:
            df = load_tb_scalars(RUNS_DIR, run_filter=avail)
            if not df.empty:
                key_tags = ["train/explained_variance", "train/value_loss",
                            "train/approx_kl", "train/clip_fraction",
                            "rollout/ep_len_mean"]
                last = (df[df["tag"].isin(key_tags)]
                        .sort_values("step")
                        .groupby(["run_name", "tag"])
                        .tail(1))
                pivot = last.pivot(index="run_name", columns="tag", values="value")
                st.dataframe(pivot.round(4), use_container_width=True)


# ---------- Tab 6: Live Monitor ----------
with tabs[5]:
    st.header("Live Monitor")
    auto_refresh = st.checkbox("Auto-refresh", value=False)
    if auto_refresh:
        interval = int(CFG.get("auto_refresh_interval", 30))
        st.caption(f"Her {interval}s yeniden yükle. CPU dostu olması için default OFF.")
        # streamlit auto-refresh trick
        st.markdown(f"<meta http-equiv='refresh' content='{interval}'>", unsafe_allow_html=True)

    if RUNS_DIR.exists():
        runs = sorted([p.name for p in RUNS_DIR.iterdir() if p.is_dir()])
        rows = []
        for r in runs:
            step = latest_step_for_run(RUNS_DIR, r)
            rows.append({"run_name": r, "latest_step": step})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

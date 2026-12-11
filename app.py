from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="BioBid | Biomechanical Vision-to-Valuation", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parent
processed_dir = PROJECT_ROOT / "data/processed"

@st.cache_data
def load_biobid_assets():
    scouting_df = pd.read_parquet(processed_dir / "biobid_scouting_recommendations.parquet")
    clips_df = pd.read_parquet(processed_dir / "clip_biomechanics_scores.parquet")
    sn_2d = np.load(processed_dir / "player_action_skeletons.npz")["skeletons"]
    sn_3d = np.load(processed_dir / "soccernet_lifted_3d_skeletons.npz")["skeletons_3d"]
    ablation_df = pd.read_csv(processed_dir / "ablation_benchmark_results.csv")
    return scouting_df, clips_df, sn_2d, sn_3d, ablation_df

scouting_df, clips_df, sn_2d, sn_3d, ablation_df = load_biobid_assets()

# Header
st.title("BioBid: Biomechanical Vision-to-Valuation Scouting Dossier")
st.caption("Explainable Player Technique Scoring (2D ST-GCN + AthletePose3D 3D Lifting) & Threshold-Gated Auction Valuation")

# Sidebar Filters
st.sidebar.header("Scouting Threshold Gate")
only_gated = st.sidebar.checkbox("Enforce Threshold Gate (S_tech >= 62.68)", value=True)
pool_df = scouting_df[scouting_df["passes_threshold_gate"]].copy() if only_gated else scouting_df.copy()
pool_df = pool_df.sort_values(by="valuation_surplus_eur", ascending=False)

selected_player = st.sidebar.selectbox("Select Scouting Target", pool_df["player_name"].tolist())
player_row = pool_df[pool_df["player_name"] == selected_player].iloc[0]

# Top KPI Cards (Slide 8 Layout)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Technique Score (S_tech)", f"{player_row['player_s_tech']:.1f} / 100", "PASSED HURDLE" if player_row["passes_threshold_gate"] else "BELOW HURDLE")
col2.metric("Pre-Match Market Value", f"€{player_row['pre_match_value_eur']:,.0f}")
col3.metric("Recommended BioBid Value", f"€{player_row['recommended_auction_value_eur']:,.0f}", f"€{player_row['valuation_surplus_eur']:+,.0f} Surplus")
col4.metric("Position & Age", f"{player_row['position']} ({int(player_row['age_at_match'])} yrs)")

st.divider()

# Middle Section: Tactical Dossier + 2D vs 3D Pose Visualization
left_col, right_col = st.columns([1.1, 1.3])

with left_col:
    st.subheader("Automated Biomechanical Dossier")
    st.success(f"**Top Strength:** {player_row['primary_strength']}")
    st.warning(f"**Technical Weakness:** {player_row['primary_weakness']}")
    st.info(f"**Tactical Role Fit:** {player_row.get('role_fit', 'Box-to-Box Midfielder')}")

    st.markdown("**Motor-Class Breakdown ($S_{\\text{tech}}$):**")
    motor_metrics = pd.DataFrame({
        "Motor Pillar": ["Striking / Shooting", "Contact Duels", "Set-Piece Delivery", "Torso Stability"],
        "Score (0-100)": [
            round(player_row["striking_s_tech"], 1),
            round(player_row["duel_s_tech"], 1),
            round(player_row["set_piece_s_tech"], 1),
            round(player_row["team_torso_stability"], 1),
        ],
    })
    st.dataframe(motor_metrics, hide_index=True, use_container_width=True)

with right_col:
    st.subheader("2D Broadcast vs. Lifted 3D Kinematics")
    team_clips = clips_df[(clips_df["game_id"] == player_row["game_id"]) & (clips_df["team_side"] == player_row["team_side"])]
    best_clip_idx = team_clips["s_tech_score"].idxmax() if len(team_clips) > 0 else 0
    frame_idx = st.slider("Playback Frame (0–74)", min_value=0, max_value=74, value=37)

    COCO_SHARED_IDX = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    LIMB_EDGES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7), (6, 8), (8, 10), (7, 9), (9, 11)]
    p2d = sn_2d[best_clip_idx, frame_idx, COCO_SHARED_IDX, :]
    p3d = sn_3d[best_clip_idx, frame_idx, :, :]

    # Center both views on the pelvis so the visualization emphasizes posture,
    # not each model's coordinate origin.
    p2d_centered = p2d - p2d[[6, 7]].mean(axis=0)
    p3d_display = np.column_stack((p3d[:, 0], p3d[:, 2], -p3d[:, 1]))
    p3d_centered = p3d_display - p3d_display[[6, 7]].mean(axis=0)

    fig = plt.figure(figsize=(9, 4.8))
    ax1 = fig.add_subplot(1, 2, 1)
    for u, v in LIMB_EDGES:
        ax1.plot(
            [p2d_centered[u, 0], p2d_centered[v, 0]],
            [-p2d_centered[u, 1], -p2d_centered[v, 1]],
            color="#2878b5",
            lw=2.8,
            solid_capstyle="round",
        )
    ax1.scatter(
        p2d_centered[:, 0], -p2d_centered[:, 1],
        color="#f28e2b", edgecolors="white", linewidths=0.8, s=52, zorder=3,
    )
    ax1.set_title("2D Broadcast Pose", fontsize=11)
    radius_2d = max(float(np.max(np.abs(p2d_centered))) * 1.15, 0.5)
    ax1.set_xlim(-radius_2d, radius_2d)
    ax1.set_ylim(-radius_2d, radius_2d)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("Image horizontal")
    ax1.set_ylabel("Image vertical")
    ax1.grid(True, alpha=0.2)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    for u, v in LIMB_EDGES:
        ax2.plot(
            [p3d_centered[u, 0], p3d_centered[v, 0]],
            [p3d_centered[u, 1], p3d_centered[v, 1]],
            [p3d_centered[u, 2], p3d_centered[v, 2]],
            color="#2878b5",
            lw=2.8,
            solid_capstyle="round",
        )
    ax2.scatter(
        p3d_centered[:, 0], p3d_centered[:, 1], p3d_centered[:, 2],
        color="#f28e2b", edgecolors="white", linewidths=0.8, s=52, depthshade=True,
    )
    ax2.set_title("Lifted 3D Pose (pelvis-centered)", fontsize=11)
    radius_3d = max(float(np.max(np.abs(p3d_centered))) * 1.15, 0.5)
    ax2.set_xlim(-radius_3d, radius_3d)
    ax2.set_ylim(-radius_3d, radius_3d)
    ax2.set_zlim(-radius_3d, radius_3d)
    ax2.set_box_aspect((1, 1, 1))
    ax2.set_proj_type("ortho")
    ax2.view_init(elev=15, azim=-65)
    ax2.set_xlabel("X")
    ax2.set_ylabel("Depth")
    ax2.set_zlabel("Up / down")
    ax2.grid(True, alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        "Both poses are centered on the hips and the 3D axes use equal scale. "
        "Lifted depth is an estimate; a single broadcast view cannot recover "
        "occluded body parts reliably."
    )

st.divider()

# Bottom Section: Shortlist Table, SHAP Attribution & Ablation Study
tab1, tab2, tab3 = st.tabs(["Ranked Scouting Shortlist", "SHAP Valuation Drivers", "Ablation Benchmark"])

with tab1:
    display_cols = [
        "player_name", "position", "age_at_match", "player_s_tech",
        "pre_match_value_eur", "recommended_auction_value_eur", "valuation_surplus_eur", "role_fit"
    ]
    st.dataframe(pool_df[display_cols].head(15), hide_index=True, use_container_width=True)

with tab2:
    shap_img = processed_dir / "biobid_shap_summary.png"
    if shap_img.exists():
        st.image(str(shap_img), caption="Global SHAP Feature Attributions Driving Recommended Market Valuations", use_container_width=True)

with tab3:
    st.dataframe(ablation_df, hide_index=True, use_container_width=True)
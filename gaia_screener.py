import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def screen_cluster_anomalies(
    df_raw,
    target_name="Cluster",
    plx_range=None,
    pm_diff_max=1.0,
    fit_bp_rp_min=0.7,
    poly_deg=2,
    sigma_thresh=3.0,
    ruwe_max=1.4,
    plx_oe_min=10.0,
    giant_bp_rp_min=1.0,    # 赤色巨星・準巨星とみなす色の下限
    giant_abs_mag_max=3.5,  # 赤色巨星・準巨星とみなす絶対等級の上限
    high_pm_min=None,       # None ならデータ分布から自動算出（数値指定も可）
    high_pm_mad_k=5.0,      # 自動算出時のしきい値倍率（MADの何倍以上を異常とするか）
    high_pm_top_n=5         # 上位何件まで拾うか
):
    df = df_raw.copy()

    # --- 0. 絶対等級（abs_mag）をフィルタ前に1回だけ算出（log10エラー防止）---
    m_plx_pos = df["parallax"] > 0
    df["abs_mag"] = np.where(
        m_plx_pos & df["phot_g_mean_mag"].notna(),
        df["phot_g_mean_mag"] + 5 * np.log10(df["parallax"].where(m_plx_pos) / 100.0),
        np.nan
    )

    # --- 1. 品質フィルタの内訳ログ（Audit Log）---
    m_ruwe = df["ruwe"] <= ruwe_max
    m_plx_oe = df["parallax_over_error"] >= plx_oe_min
    m_phot = df["bp_rp"].notna() & df["phot_g_mean_mag"].notna()

    mask_valid = m_ruwe & m_plx_oe & m_plx_pos & m_phot
    if plx_range is not None:
        m_plx_range = df["parallax"].between(plx_range[0], plx_range[1])
        mask_valid &= m_plx_range
    else:
        m_plx_range = pd.Series(True, index=df.index)

    print("=== データ品質・除外ログ ===")
    print(f"入力総数: {len(df)}件")
    print(f" - RUWE超過 (>{ruwe_max}): {(~m_ruwe).sum()}件")
    print(f" - 視差精度不足 (<{plx_oe_min}): {(~m_plx_oe).sum()}件")
    print(f" - 視差異常 (<=0 / NaN): {(~m_plx_pos).sum()}件")
    print(f" - 等級・色欠損 (NaN): {(~m_phot).sum()}件")
    if plx_range is not None:
        print(f" - 視差範囲外: {(~m_plx_range).sum()}件")

    df_rejected = df[~mask_valid].copy()
    df = df[mask_valid].copy()

    # --- 2. 固有運動のズレ（pm_diff）---
    pmra_med, pmdec_med = df["pmra"].median(), df["pmdec"].median()
    df["pm_diff"] = np.hypot(df["pmra"] - pmra_med, df["pmdec"] - pmdec_med)

    # --- 3. 背景星とメンバーの分離 ---
    df_field = df[df["pm_diff"] > pm_diff_max].copy()
    df_mem = df[df["pm_diff"] <= pm_diff_max].copy()

    # --- 4. 主系列（MS）基準曲線のフィットとσ算出 ---
    df_fit = df_mem[df_mem["bp_rp"] >= fit_bp_rp_min] if fit_bp_rp_min is not None else df_mem
    if len(df_fit) <= poly_deg:
        raise ValueError(f"フィット用データ不足です（必要: {poly_deg + 1}件以上, 実際: {len(df_fit)}件）")

    coeffs = np.polyfit(df_fit["bp_rp"], df_fit["abs_mag"], deg=poly_deg)

    for target_df in (df_mem, df_field):
        target_df["expected_mag"] = np.polyval(coeffs, target_df["bp_rp"])
        target_df["residual"] = target_df["abs_mag"] - target_df["expected_mag"]

    std_res = df_mem.loc[df_fit.index, "residual"].std()
    if std_res and std_res > 0:
        df_mem["sigma_dev"] = df_mem["residual"] / std_res
        df_field["sigma_dev"] = df_field["residual"] / std_res
    else:
        df_mem["sigma_dev"] = 0.0
        df_field["sigma_dev"] = 0.0

    # --- 5. 天体カテゴリ分類（メンバー星）---
    is_outlier = df_mem["sigma_dev"].abs() >= sigma_thresh
    is_blue_straggler = (
        (fit_bp_rp_min is not None) &
        (df_mem["bp_rp"] < fit_bp_rp_min - 0.15) &
        (df_mem["abs_mag"] < 2.5)
    )
    is_giant = (
        is_outlier &
        (df_mem["bp_rp"] >= giant_bp_rp_min) &
        (df_mem["abs_mag"] <= giant_abs_mag_max)
    )

    df_mem["category"] = "Main Sequence"
    df_mem.loc[is_outlier & ~is_giant, "category"] = "Other Outlier"
    df_mem.loc[is_giant, "category"] = "Giant / Subgiant"
    df_mem.loc[is_blue_straggler, "category"] = "Blue Straggler"

    # --- 5b. 高固有運動アノマリー（動的しきい値 or 固定値 ＋ 上位N件）---
    if high_pm_min is None and not df_field.empty:
        pm_med = df_field["pm_diff"].median()
        pm_mad = (df_field["pm_diff"] - pm_med).abs().median()
        pm_sigma_equiv = 1.4826 * pm_mad  # 正規分布の標準偏差(σ)相当
        effective_pm_min = pm_med + high_pm_mad_k * pm_sigma_equiv
        print(f" - High-PM 動的しきい値: {effective_pm_min:.2f} mas/yr (Field中央値={pm_med:.2f}, MAD換算σ={pm_sigma_equiv:.2f})")
    else:
        effective_pm_min = high_pm_min if high_pm_min is not None else np.inf

    df_high_pm = (
        df_field[df_field["pm_diff"] >= effective_pm_min]
        .sort_values("pm_diff", ascending=False)
        .head(high_pm_top_n)
        .copy()
    )
    df_high_pm["category"] = "High-PM Outlier"
    df_field_rest = df_field.drop(index=df_high_pm.index)

    # 候補テーブルを統合
    df_candidates = pd.concat([
        df_mem[df_mem["category"] != "Main Sequence"],
        df_high_pm
    ]).sort_values(["category", "sigma_dev"])

    # 除外データのプロット用（abs_magは算出済みなのでそのまま絞るだけ）
    df_rej_plot = df_rejected[df_rejected["abs_mag"].notna() & df_rejected["bp_rp"].notna()]

    style_map = {
        "Main Sequence":    {"color": "#1f77b4", "s": 18,  "alpha": 0.5,  "marker": "o", "zorder": 2},
        "Giant / Subgiant": {"color": "#e74c3c", "s": 45,  "alpha": 0.85, "marker": "o", "zorder": 4}, # 赤丸
        "Blue Straggler":   {"color": "#ffd700", "s": 180, "alpha": 1.0,  "marker": "*", "zorder": 6}, # ゴールド★
        "Other Outlier":    {"color": "#00e5ff", "s": 140, "alpha": 1.0,  "marker": "*", "zorder": 5}, # シアン★
        "High-PM Outlier":  {"color": "#ff00ff", "s": 90,  "alpha": 1.0,  "marker": "D", "zorder": 7}, # マゼンタひし形
    }

    # --- 6. 可視化（左：全体図 / 右：拡大図）---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    def plot_common(ax, show_background=True, xlim=None, ylim=None, curve_label=None):
        if show_background:
            if not df_rej_plot.empty:
                ax.scatter(df_rej_plot["bp_rp"], df_rej_plot["abs_mag"],
                           s=8, color="#aaaaaa", alpha=0.25, marker="x", zorder=1,
                           label=f"Rejected QA ({len(df_rej_plot)})")
            ax.scatter(df_field_rest["bp_rp"], df_field_rest["abs_mag"],
                       s=14, color="#555555", alpha=0.6, marker="o", zorder=1,
                       label=f"Field ({len(df_field_rest)})")

        for cat, st in style_map.items():
            src = df_high_pm if cat == "High-PM Outlier" else df_mem[df_mem["category"] == cat]
            if not src.empty:
                ax.scatter(src["bp_rp"], src["abs_mag"],
                           edgecolor="black" if cat != "Main Sequence" else "none",
                           label=f"{cat} ({len(src)})", **st)

        # 範囲取得・固定と MS Curve fit（端から端まで描画）
        x_min, x_max = xlim if xlim is not None else ax.get_xlim()
        y_min, y_max = ylim if ylim is not None else ax.get_ylim()
        x_line = np.linspace(x_min, x_max, 200)
        ax.plot(x_line, np.polyval(coeffs, x_line), color="orange", linestyle="--", linewidth=2,
                label=curve_label or f"MS Curve fit (deg={poly_deg})")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_max, y_min)  # 逆順で反転（等級が小さいほど上）

        ax.set_xlabel("Color (BP - RP)")
        ax.set_ylabel("Absolute Magnitude (G)")
        ax.grid(alpha=0.3)

    # 【左図】全体図
    ax_full = axes[0]
    plot_common(
        ax_full,
        show_background=True,
        curve_label=f"MS Curve fit (deg={poly_deg}, bp_rp>={fit_bp_rp_min})"
    )
    ax_full.set_title(f"{target_name} — Full Overview (All Data)")
    ax_full.legend(loc="best", fontsize=9)

    # 【右図】拡大図（メンバー＋High-PM Outlier が収まるように自動拡縮）
    ax_zoom = axes[1]
    df_zoom_ref = pd.concat([df_mem, df_high_pm]) if not df_high_pm.empty else df_mem
    bp_pad = max(0.15, (df_zoom_ref["bp_rp"].max() - df_zoom_ref["bp_rp"].min()) * 0.08)
    mag_pad = max(0.5, (df_zoom_ref["abs_mag"].max() - df_zoom_ref["abs_mag"].min()) * 0.08)
    plot_common(
        ax_zoom,
        show_background=False,
        xlim=(df_zoom_ref["bp_rp"].min() - bp_pad, df_zoom_ref["bp_rp"].max() + bp_pad),
        ylim=(df_zoom_ref["abs_mag"].min() - mag_pad, df_zoom_ref["abs_mag"].max() + mag_pad),
    )

    # アノマリーに表の行番号（ID）を表示
    anomalies = df_candidates[df_candidates["category"].isin(["Blue Straggler", "Other Outlier", "High-PM Outlier"])]
    for idx, row in anomalies.iterrows():
        ax_zoom.annotate(
            str(idx),
            (row["bp_rp"], row["abs_mag"]),
            textcoords="offset points",
            xytext=(8, -4),
            fontsize=9,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            zorder=8
        )

    ax_zoom.set_title(f"{target_name} — Zoomed Members & Anomalies")
    ax_zoom.legend(loc="best", fontsize=9)

    plt.tight_layout()
    plt.show()

    counts = df_candidates["category"].value_counts().to_dict()
    print(f"【{target_name} v6】 背景星除外: {len(df_field_rest)}件 / メンバー: {len(df_mem)}件 / 候補内訳: {counts}")
    return df_mem, df_candidates

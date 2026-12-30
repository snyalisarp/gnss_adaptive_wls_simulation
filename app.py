import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy import stats

st.set_page_config(
    page_title="GNSS ML-WLS Simülasyonu",
    layout="wide",
    initial_sidebar_state="expanded",
)

def render_footer():
    st.markdown(
        """
        <style>
        .app-footer {
            margin-top: 3rem;
            padding: 1.2rem 1.5rem;
            border-top: 1px solid rgba(128, 128, 128, 0.3);
            background-color: var(--secondary-background-color);
            color: var(--text-color);
            border-radius: 8px;
            font-size: 0.85rem;
            line-height: 1.55;
        }
        .app-footer h4 {
            margin: 0 0 0.75rem 0;
            font-size: 0.95rem;
            font-weight: 700;
        }
        .app-footer ol {
            margin: 0;
            padding-left: 1.25rem;
        }
        .app-footer li {
            margin-bottom: 0.45rem;
        }
        .app-footer a {
            color: #4da3ff;
            text-decoration: none;
            word-break: break-all;
        }
        .app-footer a:hover {
            text-decoration: underline;
        }
        </style>
        <div class="app-footer">
            <h4>Kaynakça</h4>
            <ol>
                <li>Kamal Parvazi, Saeed Farzaneh, Abdolreza Safari. The mathematical weighting of GNSS observations based on different types of receivers/antennas and environmental conditions. <em>Geodesy and Geodynamics</em>, Volume 14, Issue 5, 2023, Pages 521–540, ISSN 1674-9847. <a href="https://doi.org/10.1016/j.geog.2023.04.001" target="_blank">https://doi.org/10.1016/j.geog.2023.04.001</a></li>
                <li>Mohanty, A., Gao, G. A survey of machine learning techniques for improving Global Navigation Satellite Systems. <em>EURASIP Journal on Advances in Signal Processing</em>, 2024, 73 (2024). <a href="https://doi.org/10.1186/s13634-024-01167-7" target="_blank">https://doi.org/10.1186/s13634-024-01167-7</a></li>
                <li>Penghui Xu, Guohao Zhang, Bo Yang, Li-Ta Hsu. PositionNet: CNN-based GNSS positioning in urban areas with residual maps. <em>Applied Soft Computing</em>, Volume 148, 2023, 110882, ISSN 1568-4946. <a href="https://doi.org/10.1016/j.asoc.2023.110882" target="_blank">https://doi.org/10.1016/j.asoc.2023.110882</a></li>
                <li>Prochniewicz, D., Wezka, K., &amp; Kozuchowska, J. (2021). Empirical Stochastic Model of Multi-GNSS Measurements. <em>Sensors (Basel, Switzerland)</em>, 21(13), 4566. <a href="https://doi.org/10.3390/s21134566" target="_blank">https://doi.org/10.3390/s21134566</a></li>
                <li>Qi, X., Xu, B., Wang, Z. et al. Random forest-based multipath parameter estimation. <em>GPS Solutions</em>, 28, 126 (2024). <a href="https://doi.org/10.1007/s10291-024-01667-x" target="_blank">https://doi.org/10.1007/s10291-024-01667-x</a></li>
                <li>Yin, J., Li, W., Fan, R., Yuan, Y., Zhao, Z., Xu, D., Yang, Z., &amp; Shen, F. (2026). Residual-Guided Hybrid Stochastic Modeling: A Two-Stage Learning Framework for Urban GNSS Positioning Enhancement. <em>Sensors (Basel, Switzerland)</em>, 26(17), 5622. <a href="https://doi.org/10.3390/s26175622" target="_blank">https://doi.org/10.3390/s26175622</a></li>
                <li>Zhang, H., Shen, S., Li, L., Zhang, J., Li, H., Liu, D., Li, Z., Zhang, Z., &amp; Wang, X. (2026). Deep Learning-Driven Adaptive-Weight Kalman Filtering for Low-Cost GNSS in Challenging Environments. <em>Sensors</em>, 26(9), 2694. <a href="https://doi.org/10.3390/s26092694" target="_blank">https://doi.org/10.3390/s26092694</a></li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# 1. GNSS SİMÜLASYON MODÜLÜ
# ---------------------------------------------------------
def generate_satellite_geometry(n_sats: int, geometry_type: str, rng: np.random.Generator):
    """Uydu konumları (yerel ENU düzleminde), yükseklik açısı (el) ve azimut (az) üretir."""
    orbit_r = 20_200_000.0  # ~20.200 km

    if geometry_type == "İyi Geometri":
        az = np.linspace(0, 2 * np.pi, n_sats, endpoint=False) + rng.uniform(-0.15, 0.15, n_sats)
        el_deg = rng.uniform(20, 82, n_sats)
    else:  # Elverişsiz Geometri
        az = rng.uniform(0.0, np.pi * 0.75, n_sats)
        el_deg = rng.uniform(8, 35, n_sats)

    el = np.deg2rad(el_deg)
    sx = orbit_r * np.cos(el) * np.sin(az)
    sy = orbit_r * np.cos(el) * np.cos(az)
    sz = orbit_r * np.sin(el)
    sat_pos = np.column_stack([sx, sy, sz])
    return sat_pos, el_deg, np.rad2deg(az)


def solve_wls(sat_pos: np.ndarray, pr: np.ndarray, weights: np.ndarray, max_iter: int = 8):
    """Doğrusallaştırılmış iteratif WLS konum çözümü: [x, y, z, c*dt_r]."""
    x = np.array([0.0, 0.0, 0.0, 0.0])
    w = np.maximum(np.asarray(weights, dtype=float), 1e-6)
    W = np.diag(w)
    iters_used = 0

    for it in range(1, max_iter + 1):
        iters_used = it
        diff = x[:3] - sat_pos
        r = np.linalg.norm(diff, axis=1)
        r = np.maximum(r, 1e-6)
        H = np.column_stack([diff / r[:, None], np.ones(len(pr))])
        pred = r + x[3]
        res = pr - pred

        HTWH = H.T @ W @ H
        try:
            dx = np.linalg.solve(HTWH, H.T @ W @ res)
        except np.linalg.LinAlgError:
            return None, None, iters_used
        x = x + dx
        if np.linalg.norm(dx[:3]) < 1e-4:
            break

    final_res = pr - (np.linalg.norm(x[:3] - sat_pos, axis=1) + x[3])
    return x, final_res, iters_used


def simulate_gnss_dataset(
    n_epochs: int,
    n_sats: int,
    noise_level: str,
    multipath_level: str,
    geometry_type: str,
    seed: int,
):
    rng = np.random.default_rng(seed)

    noise_map = {"Düşük": 1.0, "Orta": 3.0, "Yüksek": 7.0}
    mp_map = {"Yok": 0.0, "Orta": 4.0, "Yüksek": 10.0}
    base_sigma = noise_map[noise_level]
    mp_amp = mp_map[multipath_level]

    true_rx = np.array([0.0, 0.0, 0.0])
    rows = []
    epochs_data = []

    for ep in range(n_epochs):
        sat_pos, el_deg, az_deg = generate_satellite_geometry(n_sats, geometry_type, rng)
        rx_clk_m = rng.normal(0.0, 50.0)

        geom_dist = np.linalg.norm(sat_pos - true_rx, axis=1)
        sat_clk_m = rng.normal(0.0, 1.5, n_sats)
        el_rad = np.deg2rad(np.maximum(el_deg, 5.0))
        iono = (2.5 / np.sin(el_rad)) * rng.uniform(0.8, 1.2, n_sats)
        tropo = (2.0 / np.sin(el_rad)) * rng.uniform(0.9, 1.1, n_sats)

        cn0 = 28.0 + 0.30 * el_deg + rng.normal(0.0, 3.0, n_sats)
        cn0 = np.clip(cn0, 15.0, 52.0)

        if mp_amp > 0:
            mp_prob = np.clip((45.0 - el_deg) / 45.0, 0.05, 1.0)
            mp_mask = rng.random(n_sats) < mp_prob
            multipath = mp_mask * rng.exponential(mp_amp, n_sats) * (35.0 / np.maximum(cn0, 15.0))
        else:
            multipath = np.zeros(n_sats)

        sat_sigma = base_sigma * (1.0 / np.sin(el_rad)) * (40.0 / np.maximum(cn0, 18.0))
        noise = rng.normal(0.0, sat_sigma)

        total_err_true = iono + tropo + multipath - sat_clk_m + noise
        bias_target = iono + tropo + multipath - sat_clk_m
        var_target = sat_sigma**2
        pseudorange = geom_dist + rx_clk_m + total_err_true

        est_init, pre_res, _ = solve_wls(sat_pos, pseudorange, np.ones(n_sats))
        if est_init is None:
            pre_res = np.zeros(n_sats)

        ep_rows = []
        for i in range(n_sats):
            rec = {
                "epoch": ep,
                "sat_id": i,
                "el_deg": el_deg[i],
                "az_deg": az_deg[i],
                "cn0": cn0[i],
                "pre_residual": pre_res[i],
                "bias_target": bias_target[i],
                "var_target": var_target[i],
                "pseudorange": pseudorange[i],
            }
            rows.append(rec)
            ep_rows.append(rec)

        epochs_data.append(
            {
                "epoch": ep,
                "sat_pos": sat_pos,
                "pseudorange": pseudorange,
                "el_deg": el_deg,
                "az_deg": az_deg,
                "cn0": cn0,
                "true_pos": true_rx,
                "features": pd.DataFrame(ep_rows)[["el_deg", "cn0", "pre_residual", "az_deg"]].values,
            }
        )

    return pd.DataFrame(rows), epochs_data


def compute_metrics(errors_xyz: np.ndarray):
    horiz = np.sqrt(errors_xyz[:, 0] ** 2 + errors_xyz[:, 1] ** 2)
    vert = np.abs(errors_xyz[:, 2])
    err3d = np.linalg.norm(errors_xyz, axis=1)
    return {
        "Yatay RMSE (m)": float(np.sqrt(np.mean(horiz**2))),
        "Düşey RMSE (m)": float(np.sqrt(np.mean(vert**2))),
        "3B RMSE (m)": float(np.sqrt(np.mean(err3d**2))),
        "3B MAE (m)": float(np.mean(err3d)),
        "3B P95 (m)": float(np.percentile(err3d, 95)),
    }


def style_best_min_accessible(df: pd.DataFrame, subset: list[str]):
    """Açık ve karanlık temada yüksek kontrastlı en iyi (en düşük) değer vurgusu."""
    styles = pd.DataFrame("", index=df.index, columns=df.columns)
    for col in subset:
        if col in df.columns and len(df) > 0:
            min_idx = df[col].idxmin()
            styles.loc[min_idx, col] = (
                "background-color: #1b5e20; color: #ffffff; font-weight: 700; border: 1px solid #81c784;"
            )
    return styles


# ---------------------------------------------------------
# 2. ARAYÜZ - SOL PANEL
# ---------------------------------------------------------
st.title("GNSS Hata Tahmini ve Adaptif Stokastik Ağırlıklandırma Simülatörü")
st.caption("LS, WLS, Karar Ağacı (DT) ve Epoch Tabanlı MLP modellerinin karşılaştırmalı deney ortamı")

with st.sidebar:
    st.header("1. Simülasyon Senaryosu")
    n_sats = st.select_slider("Uydu Sayısı", options=[4, 6, 8, 10, 12], value=8)
    noise_level = st.selectbox("Ölçüm Gürültüsü", ["Düşük", "Orta", "Yüksek"], index=1)
    multipath_level = st.selectbox("Multipath Seviyesi", ["Yok", "Orta", "Yüksek"], index=1)
    geometry_type = st.selectbox("Uydu Geometrisi", ["İyi Geometri", "Elverişsiz Geometri"], index=0)
    n_epochs = st.slider("Toplam Simülasyon Epoch Sayısı", min_value=60, max_value=400, value=160, step=20)
    train_ratio = st.slider("Eğitim Verisi Oranı", min_value=0.5, max_value=0.8, value=0.7, step=0.05)
    seed = st.number_input("Rastgelelik Tohumu (Seed)", value=42, step=1)

    st.divider()
    st.header("2. Çalıştırılacak Modeller")
    ALL_MODELS = [
        "LS (Eşit Ağırlıklı)",
        "WLS (Yükseklik Açısı)",
        "WLS (C/N₀)",
        "ML-Correction (DT)",
        "ML-Weighting (DT)",
        "Hybrid ML-WLS (DT)",
        "Hybrid ML-WLS (MLP - Epoch)",
    ]
    selected_models = st.multiselect(
        "Rapora dahil edilecek modelleri seçin:",
        options=ALL_MODELS,
        default=["LS (Eşit Ağırlıklı)", "WLS (Yükseklik Açısı)", "Hybrid ML-WLS (DT)"],
    )

    dt_selected = any("(DT)" in m for m in selected_models)
    mlp_selected = any("(MLP - Epoch)" in m for m in selected_models)

    dt_params = {}
    if dt_selected:
        with st.expander("Karar Ağacı (DT) Hiperparametreleri", expanded=True):
            dt_params["max_depth"] = st.slider("Maksimum Derinlik (max_depth)", 2, 12, 4)
            dt_params["min_samples_leaf"] = st.slider("Minimum Yaprak Örnek Sayısı", 1, 20, 5)
            dt_params["min_samples_split"] = st.slider("Bölünme İçin Min. Örnek", 2, 30, 8)
            dt_params["vis_depth"] = st.slider("Ağaç Görselleştirme Derinliği", 2, 5, 3)

    mlp_params = {}
    if mlp_selected:
        with st.expander("MLP (Epoch Tabanlı) Hiperparametreleri", expanded=True):
            mlp_params["epochs"] = st.slider("Epoch Sayısı", 10, 150, 40, step=5)
            mlp_params["hidden_layer"] = st.selectbox("Gizli Katman Boyutu", [(32,), (64,), (32, 16), (64, 32)], index=2)
            mlp_params["learning_rate"] = st.select_slider(
                "Öğrenme Oranı (lr)", options=[0.0005, 0.001, 0.005, 0.01, 0.05], value=0.005
            )

    run_btn = st.button("Simülasyonu Başlat", type="primary", width='content')
    if st.session_state.get("sim_results") is not None:
        if st.button("Sonuçları Temizle", width='content'):
            st.session_state.pop("sim_results", None)
            st.rerun()

if not selected_models:
    st.warning("Lütfen sol panelden en az bir model seçin.")
    st.stop()

# ---------------------------------------------------------
# 3. DENEY ÇALIŞTIRMA (SESSION_STATE İLE KALICI)
# ---------------------------------------------------------
if run_btn:
    df, epochs_data = simulate_gnss_dataset(
        n_epochs=n_epochs,
        n_sats=n_sats,
        noise_level=noise_level,
        multipath_level=multipath_level,
        geometry_type=geometry_type,
        seed=int(seed),
    )

    split_ep = int(n_epochs * train_ratio)
    train_df = df[df["epoch"] < split_ep].copy()
    test_df = df[df["epoch"] >= split_ep].copy()
    test_epochs = epochs_data[split_ep:]

    feature_cols = ["el_deg", "cn0", "pre_residual", "az_deg"]
    X_train = train_df[feature_cols].values
    y_bias_train = train_df["bias_target"].values
    y_var_train = train_df["var_target"].values

    X_test = test_df[feature_cols].values
    y_bias_test = test_df["bias_target"].values
    y_var_test = test_df["var_target"].values

    trained_dt_bias = None
    trained_dt_var = None
    dt_train_time = 0.0

    if dt_selected:
        t0 = time.perf_counter()
        trained_dt_bias = DecisionTreeRegressor(
            max_depth=dt_params["max_depth"],
            min_samples_leaf=dt_params["min_samples_leaf"],
            min_samples_split=dt_params["min_samples_split"],
            random_state=int(seed),
        ).fit(X_train, y_bias_train)

        trained_dt_var = DecisionTreeRegressor(
            max_depth=dt_params["max_depth"],
            min_samples_leaf=dt_params["min_samples_leaf"],
            min_samples_split=dt_params["min_samples_split"],
            random_state=int(seed),
        ).fit(X_train, y_var_train)
        dt_train_time = time.perf_counter() - t0

    trained_mlp_bias = None
    trained_mlp_var = None
    mlp_scaler = None
    mlp_train_time = 0.0
    epoch_logs = []

    if mlp_selected:
        st.subheader("Canlı Epoch Eğitim Akışı (MLP)")
        prog = st.progress(0)
        live_status = st.empty()
        live_log_box = st.empty()

        t0 = time.perf_counter()
        mlp_scaler = StandardScaler()
        X_train_s = mlp_scaler.fit_transform(X_train)
        X_test_s = mlp_scaler.transform(X_test)

        trained_mlp_bias = MLPRegressor(
            hidden_layer_sizes=mlp_params["hidden_layer"],
            learning_rate_init=mlp_params["learning_rate"],
            max_iter=1,
            warm_start=True,
            random_state=int(seed),
        )
        trained_mlp_var = MLPRegressor(
            hidden_layer_sizes=mlp_params["hidden_layer"],
            learning_rate_init=mlp_params["learning_rate"],
            max_iter=1,
            warm_start=True,
            random_state=int(seed),
        )

        total_ep = mlp_params["epochs"]
        for ep_i in range(1, total_ep + 1):
            trained_mlp_bias.partial_fit(X_train_s, y_bias_train)
            trained_mlp_var.partial_fit(X_train_s, y_var_train)

            pb_tr = trained_mlp_bias.predict(X_train_s)
            pb_te = trained_mlp_bias.predict(X_test_s)
            pv_tr = np.maximum(trained_mlp_var.predict(X_train_s), 1e-3)
            pv_te = np.maximum(trained_mlp_var.predict(X_test_s), 1e-3)

            tr_rmse_b = float(np.sqrt(mean_squared_error(y_bias_train, pb_tr)))
            te_rmse_b = float(np.sqrt(mean_squared_error(y_bias_test, pb_te)))
            tr_rmse_v = float(np.sqrt(mean_squared_error(y_var_train, pv_tr)))
            te_rmse_v = float(np.sqrt(mean_squared_error(y_var_test, pv_te)))

            epoch_logs.append(
                {
                    "Epoch": ep_i,
                    "Bias Train RMSE": round(tr_rmse_b, 4),
                    "Bias Val RMSE": round(te_rmse_b, 4),
                    "Var Train RMSE": round(tr_rmse_v, 4),
                    "Var Val RMSE": round(te_rmse_v, 4),
                }
            )

            prog.progress(ep_i / total_ep)
            live_status.markdown(
                f"**Epoch {ep_i}/{total_ep}** — "
                f"Bias Train RMSE: `{tr_rmse_b:.3f} m` | Bias Val RMSE: `{te_rmse_b:.3f} m` | "
                f"Var Val RMSE: `{te_rmse_v:.3f}`"
            )
            live_log_box.dataframe(pd.DataFrame(epoch_logs[-6:]), width='content', hide_index=True)
            time.sleep(0.03)

        mlp_train_time = time.perf_counter() - t0
        live_status.success(f"MLP eğitimi {total_ep} epoch'ta tamamlandı ({mlp_train_time:.3f} sn).")

    results_rows = []
    error_distributions = {}
    classical_epoch_logs = {}

    for model_name in selected_models:
        t_eval_start = time.perf_counter()
        errs = []
        ep_logs = []
        train_t = 0.0

        for ep in test_epochs:
            t_ep_start = time.perf_counter()
            pr = ep["pseudorange"].copy()
            sat_pos = ep["sat_pos"]
            feats = ep["features"]

            if model_name == "LS (Eşit Ağırlıklı)":
                w = np.ones(len(pr))
            elif model_name == "WLS (Yükseklik Açısı)":
                el_rad = np.deg2rad(np.maximum(ep["el_deg"], 5.0))
                w = np.sin(el_rad) ** 2
            elif model_name == "WLS (C/N₀)":
                w = 10 ** (ep["cn0"] / 10.0)
                w = w / np.max(w)
            elif model_name == "ML-Correction (DT)":
                train_t = dt_train_time / 2.0
                pr = pr - trained_dt_bias.predict(feats)
                w = np.ones(len(pr))
            elif model_name == "ML-Weighting (DT)":
                train_t = dt_train_time / 2.0
                pred_var = np.maximum(trained_dt_var.predict(feats), 0.1)
                w = 1.0 / pred_var
            elif model_name == "Hybrid ML-WLS (DT)":
                train_t = dt_train_time
                pr = pr - trained_dt_bias.predict(feats)
                pred_var = np.maximum(trained_dt_var.predict(feats), 0.1)
                w = 1.0 / pred_var
            elif model_name == "Hybrid ML-WLS (MLP - Epoch)":
                train_t = mlp_train_time
                feats_s = mlp_scaler.transform(feats)
                pr = pr - trained_mlp_bias.predict(feats_s)
                pred_var = np.maximum(trained_mlp_var.predict(feats_s), 0.1)
                w = 1.0 / pred_var

            sol, res_vec, iters_used = solve_wls(sat_pos, pr, w)
            ep_dur_ms = (time.perf_counter() - t_ep_start) * 1000.0
            if sol is not None:
                err_vec = sol[:3] - ep["true_pos"]
                errs.append(err_vec)
                ep_logs.append(
                    {
                       "Epoch": ep["epoch"],
                        "İterasyon": iters_used,
                        "Çözüm Süresi (ms)": round(ep_dur_ms, 4),
                        "E (m)": round(float(sol[0]), 3),
                        "N (m)": round(float(sol[1]), 3),
                        "U (m)": round(float(sol[2]), 3),
                        "Saat (m)": round(float(sol[3]), 3),
                        "3B Hata (m)": round(float(np.linalg.norm(err_vec)), 3),
                        "RMS Residual (m)": round(float(np.sqrt(np.mean(res_vec**2))), 3),
                        "Min Ağırlık": round(float(np.min(w)), 4),
                        "Max Ağırlık": round(float(np.max(w)), 4), 
                    }
                )
            else:
                ep_logs.append(
                    {
                        "Epoch": ep["epoch"],
                        "İterasyon": iters_used,
                        "Çözüm Süresi (ms)": round(ep_dur_ms, 4),
                        "E (m)": np.nan,
                        "N (m)": np.nan,
                        "U (m)": np.nan,
                        "Saat (m)": np.nan,
                        "3B Hata (m)": np.nan,
                        "RMS Residual (m)": np.nan,
                        "Min Ağırlık": round(float(np.min(w)), 4),
                        "Max Ağırlık": round(float(np.max(w)), 4),
                    }
                )

        eval_t = time.perf_counter() - t_eval_start
        errs = np.array(errs)
        m = compute_metrics(errs)
        m["Model"] = model_name
        m["Eğitim Süresi (sn)"] = round(train_t, 4)
        m["Hesaplama Süresi (sn)"] = round(eval_t, 4)
        results_rows.append(m)
        error_distributions[model_name] = np.linalg.norm(errs, axis=1)
        classical_epoch_logs[model_name] = ep_logs

    res_df = pd.DataFrame(results_rows)[
        [
            "Model",
            "Yatay RMSE (m)",
            "Düşey RMSE (m)",
            "3B RMSE (m)",
            "3B MAE (m)",
            "3B P95 (m)",
            "Eğitim Süresi (sn)",
            "Hesaplama Süresi (sn)",
        ]
    ]

    st.session_state["sim_results"] = {
        "selected_models": selected_models,
        "res_df": res_df,
        "error_distributions": error_distributions,
        "test_epochs": test_epochs,
        "dt_selected": dt_selected,
        "dt_params": dt_params,
        "trained_dt_bias": trained_dt_bias,
        "trained_dt_var": trained_dt_var,
        "mlp_selected": mlp_selected,
        "epoch_logs": epoch_logs,
        "classical_epoch_logs": classical_epoch_logs,
    }

# ---------------------------------------------------------
# 4. SEKMELİ RAPOR ALANI (STATE'TEN OKUMA)
# ---------------------------------------------------------
sim = st.session_state.get("sim_results")
if sim is None:
    st.info("Sol panelden simülasyon parametrelerini ve modelleri seçip **Simülasyonu Başlat** butonuna tıklayın.")
    render_footer()
    st.stop()

res_df = sim["res_df"]
error_distributions = sim["error_distributions"]
test_epochs = sim["test_epochs"]
active_models = [m for m in sim["selected_models"] if m in error_distributions]
dt_active = sim["dt_selected"] and sim["trained_dt_bias"] is not None
mlp_active = sim["mlp_selected"] and len(sim["epoch_logs"]) > 0

metric_cols = ["Yatay RMSE (m)", "Düşey RMSE (m)", "3B RMSE (m)", "3B MAE (m)", "3B P95 (m)"]

tab_names = [
    "Performans & Süre Raporu",
    "Uydu Geometrisi (Skyplot & 3B)",
    "Hata Dağılımı & İstatistik",
    "Simülasyon Epoch Logları",
    "Matematiksel Formüller",
]
if dt_active:
    tab_names.append("Karar Ağacı Görselleştirmesi")
if mlp_active:
    tab_names.append("Epoch Logları & Grafikleri")

tabs = st.tabs(tab_names)
t_idx = 0

# Tab 1: Performans & Süre
with tabs[t_idx]:
    st.subheader("Seçili Modellerin Performans ve Hesaplama Süresi Tablosu")
    st.caption("Yeşil vurgulu hücreler ilgili metrikte en düşük (en iyi) değeri gösterir.")
    st.dataframe(
        res_df.style.apply(lambda d: style_best_min_accessible(d, metric_cols), axis=None),
        width='content',
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(res_df["Model"], res_df["3B RMSE (m)"])
        ax.set_xlabel("3B RMSE (m)")
        ax.set_title("3B Konum Hatası Karşılaştırması")
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(len(res_df))
        w_bar = 0.35
        ax.bar(x - w_bar / 2, res_df["Eğitim Süresi (sn)"], w_bar, label="Eğitim Süresi")
        ax.bar(x + w_bar / 2, res_df["Hesaplama Süresi (sn)"], w_bar, label="Hesaplama Süresi")
        ax.set_xticks(x)
        ax.set_xticklabels(res_df["Model"], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Süre (sn)")
        ax.set_title("Eğitim ve Hesaplama Süreleri")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        st.pyplot(fig)
        plt.close(fig)
t_idx += 1

# Tab 2: Uydu Geometrisi
with tabs[t_idx]:
    st.subheader("Uydu Geometrisi Görselleştirmesi")
    ep_ids = [e["epoch"] for e in test_epochs]
    chosen_ep_id = st.selectbox("İncelenecek Test Epoch'u", options=ep_ids, key="skyplot_epoch_select")
    ep_obj = next(e for e in test_epochs if e["epoch"] == chosen_ep_id)

    c_sky, c_3d = st.columns(2)

    with c_sky:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, polar=True)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_rlim(0, 90)
        ax.set_rticks([15, 30, 45, 60, 75])
        ax.set_yticklabels(["75°", "60°", "45°", "30°", "15°"], fontsize=8)

        az_rad = np.deg2rad(ep_obj["az_deg"])
        r_plot = 90.0 - ep_obj["el_deg"]  # Zenith merkezde (0), ufuk dış çemberde (90)
        sc = ax.scatter(az_rad, r_plot, c=ep_obj["cn0"], cmap="viridis", s=160, edgecolors="black", vmin=15, vmax=52)
        for i in range(len(az_rad)):
            ax.annotate(f"S{i}\n({ep_obj['el_deg'][i]:.0f}°)", (az_rad[i], r_plot[i]), fontsize=8, ha="center", va="bottom")
        cbar = plt.colorbar(sc, ax=ax, pad=0.12, shrink=0.8)
        cbar.set_label("C/N₀ (dB-Hz)")
        ax.set_title(f"Gökyüzü Haritası (Skyplot) — Epoch {chosen_ep_id}", pad=18)
        st.pyplot(fig)
        plt.close(fig)

    with c_3d:
        fig = plt.figure(figsize=(6, 6))
        ax3 = fig.add_subplot(111, projection="3d")
        sat_km = ep_obj["sat_pos"] / 1000.0
        ax3.scatter(sat_km[:, 0], sat_km[:, 1], sat_km[:, 2], c="tab:blue", s=50, label="Uydular (km)")
        ax3.scatter([0], [0], [0], c="tab:red", s=90, marker="^", label="Alıcı (ENU 0,0,0)")
        for i in range(len(sat_km)):
            ax3.plot([0, sat_km[i, 0]], [0, sat_km[i, 1]], [0, sat_km[i, 2]], linestyle=":", alpha=0.45)
        ax3.set_xlabel("Doğu (km)")
        ax3.set_ylabel("Kuzey (km)")
        ax3.set_zlabel("Yükseklik (km)")
        ax3.set_title(f"3B Uydu-Alıcı Geometrisi — Epoch {chosen_ep_id}")
        ax3.legend(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
t_idx += 1

# Tab 3: Hata Dağılımı & İstatistik
with tabs[t_idx]:
    st.subheader("Test Epoch'larında 3B Konum Hatası Dağılımı")
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, e_arr in error_distributions.items():
        ax.plot(e_arr, label=name, alpha=0.85)
    ax.set_xlabel("Test Epoch İndeksi")
    ax.set_ylabel("3B Konum Hatası (m)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.5)
    st.pyplot(fig)
    plt.close(fig)

    if len(active_models) >= 2:
        st.subheader("Wilcoxon İşaretli Sıralar Testi")
        m1 = st.selectbox("Model 1", active_models, index=0, key="wilcox_m1")
        m2 = st.selectbox("Model 2", active_models, index=1, key="wilcox_m2")
        if m1 != m2:
            stat_val, p_val = stats.wilcoxon(error_distributions[m1], error_distributions[m2])
            st.write(
                f"**{m1}** vs **{m2}** — Wilcoxon: `{stat_val:.2f}`, p-değeri: `{p_val:.5f}` "
                f"({'Anlamlı fark var (p < 0.05)' if p_val < 0.05 else 'Anlamlı fark yok (p >= 0.05)'})"
            )
t_idx += 1

# Tab 4: Klasik Yontem Log Kayitlari
with tabs[t_idx]:
    st.subheader("Test Epoch'u Bazlı Çözüm ve Ağırlık Logları (LS / WLS / Seçili Modeller)")
    log_models = [m for m in active_models if m in sim.get("classical_epoch_logs", {})]
    if log_models:
        chosen_log_model = st.selectbox("Logu görüntülenecek model", log_models, key="epoch_log_model_select")
        ep_log_df = pd.DataFrame(sim["classical_epoch_logs"][chosen_log_model])

        if "Çözüm Süresi (ms)" in ep_log_df.columns:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Ortalama Süre", f"{ep_log_df['Çözüm Süresi (ms)'].mean():.4f} ms")
            m2.metric("Medyan Süre", f"{ep_log_df['Çözüm Süresi (ms)'].median():.4f} ms")
            m3.metric("Maksimum Süre", f"{ep_log_df['Çözüm Süresi (ms)'].max():.4f} ms")
            m4.metric("Toplam Süre", f"{ep_log_df['Çözüm Süresi (ms)'].sum():.3f} ms")

            c_t1, c_t2 = st.columns(2)
            with c_t1:
                fig, ax = plt.subplots(figsize=(6, 3.8))
                ax.plot(ep_log_df["Epoch"], ep_log_df["Çözüm Süresi (ms)"], marker="o", markersize=3, linewidth=1.2)
                ax.axhline(
                    ep_log_df["Çözüm Süresi (ms)"].mean(),
                    color="tab:orange",
                    linestyle="--",
                    linewidth=1.2,
                    label=f"Ortalama ({ep_log_df['Çözüm Süresi (ms)'].mean():.3f} ms)",
                )
                ax.set_title(f"{chosen_log_model} — Epoch Bazlı Çözüm Süresi")
                ax.set_xlabel("Test Epoch")
                ax.set_ylabel("Çözüm Süresi (ms)")
                ax.legend(fontsize=8)
                ax.grid(True, linestyle="--", alpha=0.5)
                st.pyplot(fig)
                plt.close(fig)

            with c_t2:
                fig, ax = plt.subplots(figsize=(6, 3.8))
                ax.hist(ep_log_df["Çözüm Süresi (ms)"].dropna(), bins=15, edgecolor="black", alpha=0.75)
                ax.set_title(f"{chosen_log_model} — Çözüm Süresi Dağılımı")
                ax.set_xlabel("Çözüm Süresi (ms)")
                ax.set_ylabel("Frekans (Epoch Sayısı)")
                ax.grid(axis="y", linestyle="--", alpha=0.5)
                st.pyplot(fig)
                plt.close(fig)

            fig, ax = plt.subplots(figsize=(9, 3.2))
            cum_ms = ep_log_df["Çözüm Süresi (ms)"].cumsum()
            ax.plot(ep_log_df["Epoch"], cum_ms, color="tab:green", linewidth=1.5)
            ax.set_title(f"{chosen_log_model} — Kümülatif Hesaplama Süresi")
            ax.set_xlabel("Test Epoch")
            ax.set_ylabel("Toplam Süre (ms)")
            ax.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig)
            plt.close(fig)

        st.dataframe(ep_log_df, width='stretch', hide_index=True)
        st.download_button(
            label="Epoch Logunu CSV İndir",
            data=ep_log_df.to_csv(index=False).encode("utf-8"),
            file_name=f"epoch_log_{chosen_log_model.replace(' ', '_')}.csv",
            mime="text/csv",
        )
    else:
        st.info("Görüntülenecek epoch logu bulunamadı.")
t_idx += 1

with tabs[t_idx]:
    st.subheader("Uygulamada Kullanılan Modellerin Matematiksel Formülleri")

    st.markdown("#### 1. GNSS Sözde Mesafe (Pseudorange) Ölçüm Modeli")
    st.latex(r"\rho_i = r_i + c(\delta t_r - \delta t_i) + I_i + T_i + M_i + \epsilon_i")
    st.latex(r"r_i = \sqrt{(x_i - x_r)^2 + (y_i - y_r)^2 + (z_i - z_r)^2}")

    st.markdown("#### 2. En Küçük Kareler (LS)")
    st.latex(r"\Delta \mathbf{x} = \left(\mathbf{H}^T \mathbf{H}\right)^{-1} \mathbf{H}^T \mathbf{y}")
    st.latex(r"\mathbf{x}^{(k+1)} = \mathbf{x}^{(k)} + \Delta \mathbf{x}, \quad \mathbf{x} = [x_r,\; y_r,\; z_r,\; c\,\delta t_r]^T")

    st.markdown("#### 3. Ağırlıklı En Küçük Kareler (WLS)")
    st.latex(r"\Delta \mathbf{x} = \left(\mathbf{H}^T \mathbf{W} \mathbf{H}\right)^{-1} \mathbf{H}^T \mathbf{W} \mathbf{y}, \quad \mathbf{W} = \operatorname{diag}(w_1, w_2, \dots, w_n)")

    st.markdown("#### 4. Geleneksel Stokastik Ağırlık Modelleri")
    st.latex(r"w_i^{(\text{el})} = \sin^2(\theta_i) \qquad \text{(Yükseklik Açısı Tabanlı WLS)}")
    st.latex(r"w_i^{(C/N_0)} = \frac{10^{(C/N_0)_i / 10}}{\max_j 10^{(C/N_0)_j / 10}} \qquad \text{(}C/N_0\text{ Tabanlı WLS)}")

    st.markdown("#### 5. Makine Öğrenmesi Tabanlı Hata Düzeltme ve Varyans Tahmini")
    st.latex(r"\hat{e}_i = f(\mathbf{X}_i), \qquad \rho_i^{\text{düzeltilmiş}} = \rho_i - \hat{e}_i")
    st.latex(r"\hat{\sigma}_i^2 = g(\mathbf{X}_i), \qquad w_i^{(\text{ML})} = \frac{1}{\max(\hat{\sigma}_i^2,\; \epsilon)}")
    st.caption("Burada $\\mathbf{X}_i = [\\theta_i,\\; (C/N_0)_i,\\; r_i^{\\text{pre}},\\; \\psi_i]$ öznitelik vektörüdür (yükseklik açısı, $C/N_0$, ön-çözüm residual ve azimut).")

    st.markdown("#### 6. Hibrit ML-WLS Konum Çözümü")
    st.latex(r"\Delta \mathbf{x}_{\text{hibrit}} = \left(\mathbf{H}^T \mathbf{W}_{\text{ML}} \mathbf{H}\right)^{-1} \mathbf{H}^T \mathbf{W}_{\text{ML}} \mathbf{y}_{\text{düzeltilmiş}}")

    st.markdown("#### 7. Performans Değerlendirme Metrikleri")
    st.latex(r"E_i^{(3\text{B})} = \sqrt{(\hat{x}_i - x_i)^2 + (\hat{y}_i - y_i)^2 + (\hat{z}_i - z_i)^2}")
    st.latex(r"\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \left(E_i^{(3\text{B})}\right)^2}, \qquad \text{MAE} = \frac{1}{N} \sum_{i=1}^{N} \left|E_i^{(3\text{B})}\right|")
t_idx += 1

# Tab 4: Karar Ağacı Görselleştirmesi
if dt_active:
    with tabs[t_idx]:
        st.subheader("Karar Ağacı (Decision Tree) Model Görselleştirmesi")
        tree_choice = st.radio(
            "Görüntülenecek ağacı seçin:",
            ["Hata Tahmin Ağacı (Bias Modeli)", "Varyans Tahmin Ağacı (Ağırlık Modeli)"],
            horizontal=True,
            key="dt_tree_radio",
        )
        chosen_tree = sim["trained_dt_bias"] if "Bias" in tree_choice else sim["trained_dt_var"]
        vis_depth = sim["dt_params"].get("vis_depth", 3)

        fig, ax = plt.subplots(figsize=(16, 7))
        plot_tree(
            chosen_tree,
            max_depth=vis_depth,
            feature_names=["Yükseklik Açısı", "C/N0", "Pre-Residual", "Azimut"],
            filled=True,
            rounded=True,
            fontsize=8,
            ax=ax,
        )
        ax.set_title(f"{tree_choice} (Gösterilen maks. derinlik: {vis_depth})")
        st.pyplot(fig)
        plt.close(fig)
    t_idx += 1

# Tab 5: Epoch Logları & Grafikleri
if mlp_active:
    with tabs[t_idx]:
        log_df = pd.DataFrame(sim["epoch_logs"])
        st.subheader("Epoch Eğitim ve Doğrulama Performans Grafikleri")
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(log_df["Epoch"], log_df["Bias Train RMSE"], label="Train RMSE")
            ax.plot(log_df["Epoch"], log_df["Bias Val RMSE"], label="Val RMSE")
            ax.set_title("Bias Tahmin Modeli — Epoch RMSE")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("RMSE (m)")
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(log_df["Epoch"], log_df["Var Train RMSE"], label="Train RMSE")
            ax.plot(log_df["Epoch"], log_df["Var Val RMSE"], label="Val RMSE")
            ax.set_title("Varyans Tahmin Modeli — Epoch RMSE")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("RMSE")
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Tüm Epoch Logları")
        st.dataframe(log_df, width='content', hide_index=True)


render_footer()


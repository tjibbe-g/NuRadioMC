import pandas as pd
import numpy as np
import pipeline
import pickle as pkl

from NuRadioReco.framework.parameters import showerParameters as shp
from pathlib import Path
from scipy.optimize import curve_fit
from scipy import stats


def lin(x, a, b):
    return a * x + b


def rev_lin(y, a, b):
    return (y - b) / a


def theil_sen_conversion(x_max, x_rit):
    """
    Theil-Sen fit of X_rit = a * X_max + b (scipy.stats.theilslopes, method "joint": b = median(X_rit - a X_max)).

    Returns a dict with the slope "a", intercept "b", the 95 % slope interval "a_lo", "a_hi", the residuals
    X_rit - (a X_max + b) and "slope_guard" (True if a_lo <= 0, i.e. a positive slope is not established);
    None if fewer than 3 points are given.
    """
    x_max, x_rit = np.asarray(x_max, float), np.asarray(x_rit, float)
    if len(x_max) < 3:
        return None
    res = stats.theilslopes(x_rit, x_max, alpha=0.95, method="joint")
    return dict(a=res.slope, b=res.intercept, a_lo=res.low_slope, a_hi=res.high_slope,
                residuals=x_rit - lin(x_max, res.slope, res.intercept), slope_guard=bool(res.low_slope <= 0))


def leave_one_out_predictions(x_max, x_rit):
    """
    X_max predicted for each simulation from the Theil-Sen conversion of the event's other simulations
    (same fit as theil_sen_conversion). NaN for every sim if fewer than 4 sims are given (fewer than 3
    left for the fit) and for a sim whose conversion has slope 0.
    """
    x_max, x_rit = np.asarray(x_max, float), np.asarray(x_rit, float)
    out = np.full(len(x_max), np.nan)
    if len(x_max) < 4:
        return out
    for k in range(len(x_max)):
        keep = np.arange(len(x_max)) != k
        res = stats.theilslopes(x_rit[keep], x_max[keep], alpha=0.95, method="joint")
        if res.slope != 0:
            out[k] = rev_lin(x_rit[k], res.slope, res.intercept)
    return out


def bootstrap_conversion_error(x_max, x_rit, x_rit_data, n_boot=200, seed=0):
    """
    Statistical uncertainty of a data X_max_if from the conversion alone: the standard deviation of
    rev_lin(x_rit_data) over Theil-Sen conversions fitted to n_boot bootstrap resamples of the training
    sims (resamples with fewer than 2 distinct X_max or a zero slope are skipped). NaN with fewer than
    3 sims, a non-finite x_rit_data or fewer than 10 usable resamples.
    """
    x_max, x_rit = np.asarray(x_max, float), np.asarray(x_rit, float)
    if len(x_max) < 3 or not np.isfinite(x_rit_data):
        return np.nan
    rng = np.random.default_rng(seed)
    preds = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x_max), len(x_max))
        if np.unique(x_max[idx]).size < 2:
            continue
        res = stats.theilslopes(x_rit[idx], x_max[idx], alpha=0.95, method="joint")
        if res.slope != 0:
            preds.append(rev_lin(x_rit_data, res.slope, res.intercept))
    return float(np.std(preds, ddof=1)) if len(preds) >= 10 else np.nan


def cartesian_to_spherical(arr):
    x, y, z = arr[0], arr[1], arr[2]
    # normlize vector
    norm = (x**2 + y**2 + z**2) ** 0.5
    x2 = x / norm
    y2 = y / norm
    z2 = z / norm
    theta = 0
    if hasattr(x, "__len__") and hasattr(y, "__len__") and hasattr(z, "__len__"):
        theta = np.zeros_like(x)
        theta[z2 < 1] = np.arccos(z2[z2 < 1])
        phi = np.arctan2(y2, x2)
        return theta, phi
    else:
        if z2 < 1:
            theta = np.arccos(z2)
        phi = np.arctan2(y2, x2)
        return theta, phi


def combine_dfs(run_name: str, xmax_window=(400.0, 800.0), n_boot: int = 200) -> pd.DataFrame:
    """
    Data and simulations of a run in one table, with the X_rit -> X_max conversion per event.

    Conversion (per event): Theil-Sen fit X_rit = a X_max + b to the event's training sims, i.e. the
    sims with xmax_window[0] < X_max < xmax_window[1] and finite X_rit and depth-fit error.

    Data rows: X_max_if = (X_rit - b) / a; corr_diff = X_max_if - X_max (best known); conv_a, conv_b,
    conv_a_lo, conv_a_hi (95 % slope interval), conv_n_train, slope_guard (conv_a_lo <= 0, flag only);
    loo_S (1.4826 MAD), loo_rms and loo_n of the sims' leave-one-out residuals; X_max_if_err_conv, the
    bootstrap (n_boot resamples of the training sims) standard deviation of the data's X_max_if.

    Sim rows: X_max_if and corr_diff = X_max_if - X_max for every sim with a finite X_rit. Training sims
    get a leave-one-out prediction (conversion fitted without them, conv_kind "loo"); the other sims
    (outside the window or with a non-finite depth error) get the event's full conversion (conv_kind "full").
    """
    df_ift = pd.read_table("old_analysis/reconstructed_events_RIA.txt", sep=" ").add_suffix(
        "_ift", axis="columns"
    )
    lofar_df = pipeline.read_events_from_pkl(
        Path(f"analysis/{run_name}/data/pickle"), "single"
    )
    sim_df = pipeline.read_events_from_pkl(
        Path(f"analysis/{run_name}/sim/data/LOFAR"), "multiple"
    )

    lofar_df["type"] = "data"
    sim_df["type"] = "sim"
    lofar_df = lofar_df.merge(df_ift, left_on="event_id", right_on="id_ift", how="left")
    sim_df = sim_df.reset_index()
    df = pd.concat([lofar_df, sim_df], ignore_index=True)
    df = df.dropna(subset=[shp.interferometric_core, "depth_err", "X_rit"]).reset_index(
        drop=True
    )  # Drop all events that errored during analysis

    # Splitting array type cols into seperate columns and attaching them to original df
    core_coords = pd.DataFrame(
        df[shp.core].tolist(), columns=["core_x", "core_y", "core_z"]
    )
    if_core = pd.DataFrame(
        df[shp.interferometric_core].tolist(), columns=["if_x", "if_y", "if_z"]
    )
    if_ax = pd.DataFrame(
        df[shp.interferometric_shower_axis].tolist(),
        columns=["if_ax_x", "if_ax_y", "if_ax_z"],
    )
    if_polar_ax = pd.DataFrame(
        np.apply_along_axis(cartesian_to_spherical, axis=1, arr=if_ax),
        columns=["if_zenith", "if_azimuth"],
    )
    ax_err = pd.DataFrame(
        df["ax_err"].tolist(),
        columns=["if_err_theta", "if_err_phi", "if_err_core_x", "if_err_core_y"],
    )
    depth_err = pd.DataFrame(
        df["depth_err"].tolist(), columns=["if_err_amp", "if_err_x_rit", "if_err_sigma"]
    )
    df = pd.concat([df, core_coords, if_core, if_polar_ax, ax_err, depth_err], axis=1)

    # Correcting dtypes
    df["event_id"] = pd.to_numeric(df["event_id"]).astype(int)

    # Adding columns
    df["core_distance"] = np.sqrt(
        (df["core_x"] - df["if_x"]) ** 2 + (df["core_y"] - df["if_y"]) ** 2
    )
    df["x_diff"] = df["core_x"] - df["if_x"]
    df["y_diff"] = df["core_y"] - df["if_y"]
    df[shp.azimuth] = df[shp.azimuth] % (2 * np.pi)
    df["azimuth_deg"] = np.rad2deg(df[shp.azimuth])
    df["if_azimuth_deg"] = np.rad2deg(df["if_azimuth"]) % 360
    df["if_zenith_deg"] = np.rad2deg(df["if_zenith"])
    df["zenith_acc"] = df["zenith_deg"] - df["if_zenith_deg"]
    df["azimuth_acc"] = df["azimuth_deg"] - df["if_azimuth_deg"]

    data_df = df.loc[df["type"] == "data"]
    sim_df = df.loc[df["type"] == "sim"]
    event_ids = data_df["event_id"].drop_duplicates()

    # Add event specific columns
    df["corr_diff"] = np.nan
    df["X_max_if"] = np.nan
    df["avg_if_core_x"] = np.nan
    df["avg_if_core_y"] = np.nan
    df["avg_if_core_dis"] = np.nan
    df["cum_corr_res"] = np.nan
    df["avg_corr_res"] = np.nan
    df["ift_diff_rit"] = np.nan
    df["ift_diff_X_max"] = np.nan
    df["conv_a"] = np.nan  # Theil-Sen X_rit = a X_max + b of the event's training sims
    df["conv_b"] = np.nan
    df["conv_a_lo"] = np.nan  # 95 % slope interval
    df["conv_a_hi"] = np.nan
    df["conv_n_train"] = np.nan
    df["slope_guard"] = False  # True: conv_a_lo <= 0 (flag only, X_max_if is kept)
    df["conv_kind"] = None  # sims: "loo" (training sim, leave-one-out) or "full" (event's full fit)
    df["loo_S"] = np.nan  # data rows: 1.4826 MAD of the training sims' leave-one-out residuals
    df["loo_rms"] = np.nan
    df["loo_n"] = np.nan
    df["X_max_if_err_conv"] = np.nan  # data rows: bootstrap SD of X_max_if from the conversion

    for event in event_ids:

        sub_df = df.loc[df["event_id"] == event].copy()
        data_event = sub_df.loc[sub_df["type"] == "data"]
        sub_sim_df = (
            sub_df.loc[
                (sub_df["type"] == "sim")
                & (sub_df["X_max"] < xmax_window[1])
                & (sub_df["X_max"] > xmax_window[0])
            ]
            .dropna(subset="X_rit")
            .copy()
        )
        # quality flags: finite X_rit and finite depth-fit error
        sub_sim_df = sub_sim_df.loc[
            np.isfinite(sub_sim_df["X_rit"]) & np.isfinite(sub_sim_df["if_err_x_rit"])
        ]

        conv = theil_sen_conversion(sub_sim_df["X_max"], sub_sim_df["X_rit"])
        if conv is None:
            print(f"no x_max found for {event}")
            continue
        popt = (conv["a"], conv["b"])

        x_sim_core = sub_sim_df["if_x"].mean()
        y_sim_core = sub_sim_df["if_y"].mean()
        dist = np.sqrt(
            (x_sim_core - data_event["if_x"]) ** 2
            + (y_sim_core - data_event["if_y"]) ** 2
        )

        x_max_pred = rev_lin(data_event["X_rit"], *popt)
        data_fit = x_max_pred - data_event["X_max"]
        df.loc[(df["event_id"] == event) & (df["type"] == "data"), "corr_diff"] = (
            data_fit
        )
        df.loc[(df["event_id"] == event) & (df["type"] == "data"), "X_max_if"] = (
            x_max_pred
        )
        df.loc[(df["event_id"] == event) & (df["type"] == "data"), "cum_corr_res"] = (
            abs(conv["residuals"]).sum()
        )
        df.loc[(df["event_id"] == event) & (df["type"] == "data"), "avg_corr_res"] = (
            abs(conv["residuals"]).mean()
        )
        is_data = (df["event_id"] == event) & (df["type"] == "data")
        df.loc[is_data, "conv_a"] = conv["a"]
        df.loc[is_data, "conv_b"] = conv["b"]
        df.loc[is_data, "conv_a_lo"] = conv["a_lo"]
        df.loc[is_data, "conv_a_hi"] = conv["a_hi"]
        df.loc[is_data, "conv_n_train"] = len(sub_sim_df)
        df.loc[is_data, "slope_guard"] = conv["slope_guard"]
        df.loc[
            (df["event_id"] == event) & (df["type"] == "data"), "avg_if_sim_core_x"
        ] = x_sim_core
        df.loc[
            (df["event_id"] == event) & (df["type"] == "data"), "avg_if_sim_core_y"
        ] = y_sim_core
        df.loc[
            (df["event_id"] == event) & (df["type"] == "data"), "avg_if_sim_core_dis"
        ] = dist
        df.loc[(df["event_id"] == event) & (df["type"] == "data"), "ift_diff_rit"] = (
            x_max_pred - data_event["new_mean_xmax_ift"]
        )
        df.loc[(df["event_id"] == event) & (df["type"] == "data"), "ift_diff_X_max"] = (
            data_event["new_mean_xmax_ift"] - data_event["X_max"]
        )

        # Simulations: leave-one-out predictions for the training sims, the full conversion for the
        # event's other sims with a finite X_rit (outside the window or with a non-finite depth error)
        x_tr = sub_sim_df["X_max"].to_numpy(float)
        y_tr = sub_sim_df["X_rit"].to_numpy(float)
        loo = leave_one_out_predictions(x_tr, y_tr)
        df.loc[sub_sim_df.index, "X_max_if"] = loo
        df.loc[sub_sim_df.index, "corr_diff"] = loo - x_tr
        df.loc[sub_sim_df.index, "conv_kind"] = "loo"
        others = sub_df.index[(sub_df["type"] == "sim").to_numpy() & ~sub_df.index.isin(sub_sim_df.index)
                              & np.isfinite(sub_df["X_rit"].to_numpy(float))]
        if len(others):
            pred = rev_lin(df.loc[others, "X_rit"].to_numpy(float), *popt)
            df.loc[others, "X_max_if"] = pred
            df.loc[others, "corr_diff"] = pred - df.loc[others, "X_max"].to_numpy(float)
            df.loc[others, "conv_kind"] = "full"
        res_loo = (loo - x_tr)[np.isfinite(loo)]
        df.loc[is_data, "loo_n"] = len(res_loo)
        if len(res_loo):
            df.loc[is_data, "loo_S"] = 1.4826 * np.median(np.abs(res_loo - np.median(res_loo)))
            df.loc[is_data, "loo_rms"] = np.sqrt(np.mean(res_loo ** 2))
        df.loc[is_data, "X_max_if_err_conv"] = bootstrap_conversion_error(
            x_tr, y_tr, float(data_event["X_rit"].iloc[0]), n_boot=n_boot, seed=int(event)
        )

    return df


def read_arthur(fp: str) -> pd.DataFrame:
    with open(fp, "rb") as f:
        data = pkl.load(f, encoding='latin1')
    arthur_df = pd.DataFrame.from_dict(data['events_passed_all'])
    arthur_df.columns = ["event_id", 
        "zenith", 
        "azimuth",
        "core_x",
        "core_y",
        "d_ratio", 
        "p_ratio",
        "energy",
        "xreco",
        "xreco_radio_only",
        "sigma_x",
        "sigma_e",
        "sigma_logE_radio",
        "std_core",
        "sigma_x_combined",
        "sigme_e_combined",
        "std_core_combined",
        17, 18, 19,
        "p_passed",
        "r_passed",
        "q_passed",
        "combchi2",
        "radiochi2",
        "nof_stations",
        "median_SNR",
        27, 28
        ]
    filtered_df = arthur_df.loc[arthur_df["std_core"] < 10]
    return filtered_df
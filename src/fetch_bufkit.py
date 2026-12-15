import math
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests

from progress import log_progress

KNOTS_TO_MPH = 1.15077945
KNOTS_TO_MPS = 0.51444444
MPS_TO_MPH = 2.23693629
G_ACCEL = 9.80665

# San Francisco Peaks / Flagstaff elevation geometry
KFLG_ELEV_M = 2137.0
HUMPHREYS_CREST_M = 3851.0
MTN_PROMINENCE_M = HUMPHREYS_CREST_M - KFLG_ELEV_M  # 1,714 m above Colorado Plateau
NE_CROSS_BARRIER_AZ_DEG = 35.0  # NNE/NE axis perpendicular to Snowbowl lee flank

BUFKIT_FEATURE_COLS = [
    "snd_bufkit_gust_mph",
    "snd_inv_base_msl_m",
    "snd_inv_top_msl_m",
    "snd_inv_rel_crest_m",
    "snd_inv_strength_dtheta_k",
    "snd_inv_max_dtdz_k_km",
    "snd_inv_max_n2",
    "snd_inv_at_crest_score",
    # 500 m sliding-slab ridgetop stability/inversion cap (captures isothermal & frontal caps)
    "snd_slab_base_msl_m",
    "snd_slab_rel_crest_m",
    "snd_slab_dtheta_500m_k",
    "snd_slab_at_crest_score",
    # Klemp & Lilly (1975) 3-layer stability sandwich around crest
    "snd_n_below_crest",
    "snd_n_at_crest",
    "snd_n_above_crest",
    "snd_stab_crest_to_below",
    "snd_stab_crest_to_above",
    # Crest-level & mid-tropospheric winds + 4-quadrant projections
    "snd_wspd_3500m",
    "snd_wspd_3850m",
    "snd_wspd_4200m",
    "snd_wspd_5500m",
    "snd_max_wspd_3200_4400m",
    "snd_wdir_3850m_sin",
    "snd_wdir_3850m_cos",
    "snd_crest_nne_mph",
    "snd_crest_se_mph",
    "snd_crest_sw_mph",
    "snd_crest_nw_mph",
    "snd_u_ne_3500m",
    "snd_u_ne_3850m",
    "snd_u_ne_4200m",
    "snd_ne_flow_max_3200_4500m",
    # Downslope windstorm nondimensional indices & wave amplification
    "snd_vosper_fi",
    "snd_nd_mtn_height",
    "snd_scorer_ratio",
    "snd_crit_layer_rel_crest_m",
    "snd_reverse_shear_flag",
    "snd_ne_shear_5500_3850",
    "snd_veer_5500_3500_deg",
    "snd_cir",
    "snd_ne_wave_break_idx",
    "snd_ne_trapped_wave_idx",
    "snd_any_wave_amp_idx",
]

_THREAD_LOCAL = threading.local()
_TIME_RE = re.compile(r"TIME\s*=\s*(\d{6})/(\d{4})")
_SNPARM_RE = re.compile(r"SNPARM\s*=\s*([A-Z0-9;_]+)")
_ALPHA_OR_SLASH_RE = re.compile(r"[A-Za-z/]")


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "az-wind-mos/5.0 (Flagstaff wind research)"})
        _THREAD_LOCAL.session = sess
    return sess


def _circ_diff_deg(a: float, b: float) -> float:
    return float(((a - b + 180.0) % 360.0) - 180.0)


def _parse_bufkit_yymmdd_hhmm(yymmdd: str, hhmm: str) -> pd.Timestamp:
    yy = int(yymmdd[0:2])
    mm = int(yymmdd[2:4])
    dd = int(yymmdd[4:6])
    hh = int(hhmm[0:2])
    mi = int(hhmm[2:4])
    year = 2000 + yy if yy < 80 else 1900 + yy
    return pd.Timestamp(year=year, month=mm, day=dd, hour=hh, minute=mi, tz="UTC")


def _compute_sounding_metrics(
    pres_hpa: np.ndarray,
    tmpc: np.ndarray,
    drct_deg: np.ndarray,
    sknt: np.ndarray,
    hght_m: np.ndarray,
) -> dict[str, float] | None:
    """
    Compute mountain-wave, 500 m slab inversion, Klemp-Lilly stability sandwich, 4-quadrant
    crest winds, momentum-transfer gust, and wave-amplification predictors from one profile.
    """
    valid = (
        np.isfinite(pres_hpa)
        & np.isfinite(tmpc)
        & np.isfinite(drct_deg)
        & np.isfinite(sknt)
        & np.isfinite(hght_m)
        & (pres_hpa > 50.0)
        & (pres_hpa < 1100.0)
        & (tmpc > -100.0)
        & (tmpc < 65.0)
        & (sknt >= 0.0)
        & (sknt < 350.0)
        & (hght_m > 0.0)
        & (hght_m < 30000.0)
    )
    if int(np.sum(valid)) < 8:
        return None

    p = pres_hpa[valid]
    tc = tmpc[valid]
    wd = drct_deg[valid] % 360.0
    sk = sknt[valid]
    z = hght_m[valid]

    order = np.argsort(z)
    p, tc, wd, sk, z = p[order], tc[order], wd[order], sk[order], z[order]

    keep = np.concatenate(([True], np.diff(z) > 5.0))
    p, tc, wd, sk, z = p[keep], tc[keep], wd[keep], sk[keep], z[keep]
    if len(z) < 8 or z[-1] < 5600.0:
        return None

    tk = tc + 273.15
    theta = tk * np.power(1000.0 / p, 0.2854)
    wspd_mps = sk * KNOTS_TO_MPS
    wspd_mph = sk * KNOTS_TO_MPH

    rad = np.deg2rad(wd)
    u_mps = -wspd_mps * np.sin(rad)
    v_mps = -wspd_mps * np.cos(rad)

    u_ne_mph = wspd_mph * np.cos(np.deg2rad(wd - NE_CROSS_BARRIER_AZ_DEG))

    # 1. BUFKIT momentum-transfer wind gust
    z0 = float(z[0])
    th0 = float(theta[0])
    sfc_mph = float(wspd_mph[0])
    in_1500 = z <= (z0 + 1500.0)
    ml_idx = np.where(in_1500 & (theta <= th0 + 1.5))[0]
    ml_depth = float(z[ml_idx[-1]] - z0) if len(ml_idx) > 0 else 0.0
    low500_mask = z <= (z0 + 500.0)
    low500_max = float(np.max(wspd_mph[low500_mask])) if np.any(low500_mask) else sfc_mph

    if ml_depth >= 150.0:
        ml_max = float(np.max(wspd_mph[ml_idx]))
        bufkit_gust_mph = max(sfc_mph, ml_max)
    else:
        bufkit_gust_mph = max(sfc_mph, 0.85 * low500_max)

    # Layer-by-layer stability & lapse derivatives
    dz = np.diff(z)
    z_mid = 0.5 * (z[:-1] + z[1:])
    dtdz_k_km = (np.diff(tc) / dz) * 1000.0
    th_mid = 0.5 * (theta[:-1] + theta[1:])
    n2_layer = np.clip((G_ACCEL / np.maximum(200.0, th_mid)) * (np.diff(theta) / dz), 0.0, 0.005)
    u_mid_mps = 0.5 * (wspd_mps[:-1] + wspd_mps[1:])
    l2_layer = n2_layer / np.maximum(4.0, u_mid_mps * u_mid_mps)

    # 2. Elevated ridgetop inversion search in [2,600 m .. 5,500 m MSL]
    elev_mask = (z_mid >= 2600.0) & (z_mid <= 5500.0)
    elev_idx = np.where(elev_mask)[0]
    if len(elev_idx) == 0:
        return None

    max_dtdz = float(np.max(dtdz_k_km[elev_idx]))
    max_n2 = float(np.max(n2_layer[elev_idx]))

    inv_layers: list[tuple[float, float, float]] = []
    i = 0
    while i < len(elev_idx):
        k = elev_idx[i]
        if dtdz_k_km[k] > 0.0:
            j = i
            while j + 1 < len(elev_idx) and elev_idx[j + 1] == elev_idx[j] + 1 and dtdz_k_km[elev_idx[j + 1]] > 0.0:
                j += 1
            k_start = elev_idx[i]
            k_end = elev_idx[j] + 1
            base_m = float(z[k_start])
            top_m = float(z[k_end])
            dth = float(max(0.0, theta[k_end] - theta[k_start]))
            inv_layers.append((base_m, top_m, dth))
            i = j + 1
        else:
            i += 1

    if inv_layers:
        best_base, best_top, best_dth = max(
            inv_layers,
            key=lambda item: item[2] * (0.6 + 0.4 * math.exp(-(((item[0] - HUMPHREYS_CREST_M) / 1000.0) ** 2))),
        )
    else:
        peak_rel = int(np.argmax(n2_layer[elev_idx]))
        k_pk = elev_idx[peak_rel]
        n2_cut = max(1.2e-4, 0.70 * float(n2_layer[k_pk]))
        lo = k_pk
        hi = k_pk
        while lo - 1 >= elev_idx[0] and n2_layer[lo - 1] >= n2_cut and (z[hi + 1] - z[lo - 1]) <= 900.0:
            lo -= 1
        while hi + 1 <= elev_idx[-1] and n2_layer[hi + 1] >= n2_cut and (z[hi + 2] - z[lo]) <= 900.0:
            hi += 1
        best_base = float(z[lo])
        best_top = float(z[hi + 1])
        best_dth = float(max(0.0, theta[hi + 1] - theta[lo]))

    inv_rel_crest = best_base - HUMPHREYS_CREST_M
    inv_at_crest_score = math.exp(-((inv_rel_crest / 650.0) ** 2)) * max(0.0, best_dth)

    # 2b. Sliding 500 m slab potential-temperature jump across [2,800 m .. 5,200 m MSL]
    slab_bases = np.arange(2800.0, 5001.0, 200.0)
    th_slab_lo = np.interp(slab_bases, z, theta)
    th_slab_hi = np.interp(slab_bases + 500.0, z, theta)
    slab_dths = np.maximum(0.0, th_slab_hi - th_slab_lo)
    best_slab_i = int(np.argmax(slab_dths))
    slab_base_m = float(slab_bases[best_slab_i])
    slab_rel_crest_m = slab_base_m - HUMPHREYS_CREST_M
    slab_dtheta_500m = float(slab_dths[best_slab_i])
    slab_at_crest_score = float(math.exp(-((slab_rel_crest_m / 600.0) ** 2)) * slab_dtheta_500m)

    # 2c. Klemp & Lilly (1975) 3-layer Brunt-Vaisala stability sandwich around crest
    def _mean_n_in_band(z_lo: float, z_hi: float) -> float:
        m = (z_mid >= z_lo) & (z_mid <= z_hi)
        if not np.any(m):
            return 0.01
        return float(np.clip(math.sqrt(max(1e-6, float(np.mean(n2_layer[m])))), 0.002, 0.05))

    n_below = _mean_n_in_band(2400.0, 3300.0)
    n_at_crest = _mean_n_in_band(3300.0, 4300.0)
    n_above = _mean_n_in_band(4300.0, 5800.0)
    stab_crest_to_below = float(np.clip(n_at_crest / max(0.003, n_below), 0.1, 8.0))
    stab_crest_to_above = float(np.clip(n_at_crest / max(0.003, n_above), 0.1, 8.0))

    # 3. Interpolated crest-level & mid-tropospheric winds + 4-quadrant crest projections
    def _wind_at(target_z: float) -> tuple[float, float, float]:
        u_i = float(np.interp(target_z, z, u_mps))
        v_i = float(np.interp(target_z, z, v_mps))
        spd_mph = float(math.hypot(u_i, v_i) * MPS_TO_MPH)
        wdir = float((math.degrees(math.atan2(-u_i, -v_i)) + 360.0) % 360.0)
        u_ne = float(spd_mph * math.cos(math.radians(wdir - NE_CROSS_BARRIER_AZ_DEG)))
        return spd_mph, wdir, u_ne

    w3500, d3500, une3500 = _wind_at(3500.0)
    w3850, d3850, une3850 = _wind_at(3850.0)
    w4200, _, une4200 = _wind_at(4200.0)
    w5500, d5500, une5500 = _wind_at(5500.0)

    # 4-quadrant non-negative projections of 3,850 m crest wind (NNE 35°, SE 125°, SW 215°, NW 305°)
    crest_nne = float(max(0.0, w3850 * math.cos(math.radians(d3850 - 35.0))))
    crest_se = float(max(0.0, w3850 * math.cos(math.radians(d3850 - 125.0))))
    crest_sw = float(max(0.0, w3850 * math.cos(math.radians(d3850 - 215.0))))
    crest_nw = float(max(0.0, w3850 * math.cos(math.radians(d3850 - 305.0))))

    crest_grid_z = np.linspace(3200.0, 4400.0, 13)
    ug_c = np.interp(crest_grid_z, z, u_mps)
    vg_c = np.interp(crest_grid_z, z, v_mps)
    sp_c = np.hypot(ug_c, vg_c) * MPS_TO_MPH
    wd_c = (np.rad2deg(np.arctan2(-ug_c, -vg_c)) + 360.0) % 360.0
    max_wspd_crest_layer = float(np.max(sp_c))
    ne_max_crest = float(np.max(sp_c * np.cos(np.deg2rad(wd_c - NE_CROSS_BARRIER_AZ_DEG))))

    # 4. Nondimensional downslope windstorm indices
    theta_crest = float(np.interp(HUMPHREYS_CREST_M, z, theta))
    g_prime = G_ACCEL * max(0.5, best_dth) / max(240.0, theta_crest)
    h_inv_agl = max(300.0, best_base - KFLG_ELEV_M)
    u_cross_mps = abs(une3850) / MPS_TO_MPH

    vosper_fi = float(np.clip(u_cross_mps / math.sqrt(max(1e-6, g_prime * h_inv_agl)), 0.0, 5.0))
    nd_mtn_height = float(np.clip((n_at_crest * MTN_PROMINENCE_M) / max(2.0, u_cross_mps), 0.0, 15.0))

    low_sc_mask = (z_mid >= 2800.0) & (z_mid <= 4200.0)
    up_sc_mask = (z_mid >= 4500.0) & (z_mid <= 6500.0)
    l2_lower = float(np.median(l2_layer[low_sc_mask])) if np.any(low_sc_mask) else 1e-6
    l2_upper = float(np.median(l2_layer[up_sc_mask])) if np.any(up_sc_mask) else l2_lower
    scorer_ratio = float(np.clip(l2_upper / max(1e-8, l2_lower), 0.0, 10.0))

    nu_layer = np.sqrt(n2_layer) * u_mid_mps
    nu_low = float(np.mean(nu_layer[low_sc_mask])) if np.any(low_sc_mask) else 0.05
    nu_up = float(np.mean(nu_layer[up_sc_mask])) if np.any(up_sc_mask) else nu_low
    cir = float(np.clip(nu_up / max(1e-4, nu_low), 0.0, 10.0))

    crit_rel_crest = 6000.0
    rev_shear_flag = 0.0
    if abs(une3850) >= 4.0:
        above_idx = np.where((z > HUMPHREYS_CREST_M) & (z <= 8500.0))[0]
        if len(above_idx) > 0:
            sign_crest = 1.0 if une3850 > 0.0 else -1.0
            opp = above_idx[(u_ne_mph[above_idx] * sign_crest) <= 0.0]
            if len(opp) > 0:
                crit_rel_crest = float(z[opp[0]] - HUMPHREYS_CREST_M)
                rev_shear_flag = 1.0

    ne_shear_5500_3850 = une5500 - une3850
    veer_5500_3500 = _circ_diff_deg(d5500, d3500)

    eff_cap_score = max(inv_at_crest_score, slab_at_crest_score)
    ne_wave_break = max(0.0, une3850) * eff_cap_score
    ne_trapped_wave = ne_wave_break * (1.0 + rev_shear_flag + (1.0 if scorer_ratio < 0.8 else 0.0))
    any_wave_amp = max_wspd_crest_layer * eff_cap_score * stab_crest_to_above

    return {
        "snd_bufkit_gust_mph": round(bufkit_gust_mph, 2),
        "snd_inv_base_msl_m": round(best_base, 1),
        "snd_inv_top_msl_m": round(best_top, 1),
        "snd_inv_rel_crest_m": round(inv_rel_crest, 1),
        "snd_inv_strength_dtheta_k": round(best_dth, 3),
        "snd_inv_max_dtdz_k_km": round(max_dtdz, 3),
        "snd_inv_max_n2": round(max_n2, 6),
        "snd_inv_at_crest_score": round(inv_at_crest_score, 3),
        "snd_slab_base_msl_m": round(slab_base_m, 1),
        "snd_slab_rel_crest_m": round(slab_rel_crest_m, 1),
        "snd_slab_dtheta_500m_k": round(slab_dtheta_500m, 3),
        "snd_slab_at_crest_score": round(slab_at_crest_score, 3),
        "snd_n_below_crest": round(n_below, 5),
        "snd_n_at_crest": round(n_at_crest, 5),
        "snd_n_above_crest": round(n_above, 5),
        "snd_stab_crest_to_below": round(stab_crest_to_below, 4),
        "snd_stab_crest_to_above": round(stab_crest_to_above, 4),
        "snd_wspd_3500m": round(w3500, 2),
        "snd_wspd_3850m": round(w3850, 2),
        "snd_wspd_4200m": round(w4200, 2),
        "snd_wspd_5500m": round(w5500, 2),
        "snd_max_wspd_3200_4400m": round(max_wspd_crest_layer, 2),
        "snd_wdir_3850m_sin": round(math.sin(math.radians(d3850)), 4),
        "snd_wdir_3850m_cos": round(math.cos(math.radians(d3850)), 4),
        "snd_crest_nne_mph": round(crest_nne, 2),
        "snd_crest_se_mph": round(crest_se, 2),
        "snd_crest_sw_mph": round(crest_sw, 2),
        "snd_crest_nw_mph": round(crest_nw, 2),
        "snd_u_ne_3500m": round(une3500, 2),
        "snd_u_ne_3850m": round(une3850, 2),
        "snd_u_ne_4200m": round(une4200, 2),
        "snd_ne_flow_max_3200_4500m": round(ne_max_crest, 2),
        "snd_vosper_fi": round(vosper_fi, 4),
        "snd_nd_mtn_height": round(nd_mtn_height, 4),
        "snd_scorer_ratio": round(scorer_ratio, 4),
        "snd_crit_layer_rel_crest_m": round(crit_rel_crest, 1),
        "snd_reverse_shear_flag": rev_shear_flag,
        "snd_ne_shear_5500_3850": round(ne_shear_5500_3850, 2),
        "snd_veer_5500_3500_deg": round(veer_5500_3500, 2),
        "snd_cir": round(cir, 4),
        "snd_ne_wave_break_idx": round(ne_wave_break, 2),
        "snd_ne_trapped_wave_idx": round(ne_trapped_wave, 2),
        "snd_any_wave_amp_idx": round(any_wave_amp, 2),
    }


def parse_bufkit_text(
    text: str,
    expected_init_utc: pd.Timestamp | None = None,
    max_lead_hours: float = 120.0,
    strict_init_match: bool = True,
) -> tuple[pd.Timestamp | None, list[dict]]:
    """
    Parse a native-level BUFKIT `.buf` text payload dynamically using its `SNPARM` header.
    """
    if not text or "SNPARM" not in text:
        return None, []

    m_sn = _SNPARM_RE.search(text)
    if not m_sn:
        return None, []

    snparms = [p.strip().upper() for p in m_sn.group(1).split(";") if p.strip()]
    n_cols = len(snparms)
    needed = ("PRES", "TMPC", "DRCT", "SKNT", "HGHT")
    if any(k not in snparms for k in needed):
        return None, []

    idx_pres = snparms.index("PRES")
    idx_tmpc = snparms.index("TMPC")
    idx_drct = snparms.index("DRCT")
    idx_sknt = snparms.index("SKNT")
    idx_hght = snparms.index("HGHT")

    lines = text.splitlines()
    blocks: list[tuple[pd.Timestamp, list[float]]] = []

    in_table = False
    waiting_header_wrap = False
    cur_time: pd.Timestamp | None = None
    cur_vals: list[float] = []

    def _flush_block() -> None:
        nonlocal cur_time, cur_vals
        if cur_time is not None and len(cur_vals) >= n_cols * 8:
            blocks.append((cur_time, cur_vals))
        cur_time = None
        cur_vals = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("STID") and "=" in line:
            _flush_block()
            in_table = False
            waiting_header_wrap = False
            tm = _TIME_RE.search(line)
            if tm:
                cur_time = _parse_bufkit_yymmdd_hhmm(tm.group(1), tm.group(2))
            continue

        if cur_time is None and "TIME" in line and "=" in line:
            tm = _TIME_RE.search(line)
            if tm:
                cur_time = _parse_bufkit_yymmdd_hhmm(tm.group(1), tm.group(2))
            continue

        if line.startswith("PRES ") or line == "PRES":
            in_table = True
            waiting_header_wrap = True
            continue

        if in_table:
            if _ALPHA_OR_SLASH_RE.search(line):
                if waiting_header_wrap and not line.startswith(("STID", "STN", "SELV", "SLAT")):
                    continue
                _flush_block()
                in_table = False
                waiting_header_wrap = False
                continue

            waiting_header_wrap = False
            try:
                cur_vals.extend(float(tok) for tok in line.split())
            except ValueError:
                _flush_block()
                in_table = False

    _flush_block()
    if not blocks:
        return None, []

    file_init_utc = blocks[0][0]
    if expected_init_utc is not None and strict_init_match:
        exp = pd.Timestamp(expected_init_utc)
        if exp.tzinfo is None:
            exp = exp.tz_localize("UTC")
        if abs((file_init_utc - exp).total_seconds()) > 3600.0:
            return file_init_utc, []

    rows: list[dict] = []
    for valid_utc, vals in blocks:
        lead_h = round((valid_utc - file_init_utc).total_seconds() / 3600.0, 2)
        if lead_h < -0.1 or lead_h > max_lead_hours + 0.1:
            continue
        n_rows = len(vals) // n_cols
        if n_rows < 8:
            continue
        mat = np.asarray(vals[: n_rows * n_cols], dtype=float).reshape(n_rows, n_cols)
        mat[mat <= -999.0] = np.nan

        metrics = _compute_sounding_metrics(
            pres_hpa=mat[:, idx_pres],
            tmpc=mat[:, idx_tmpc],
            drct_deg=mat[:, idx_drct],
            sknt=mat[:, idx_sknt],
            hght_m=mat[:, idx_hght],
        )
        if metrics is None:
            continue
        row = {
            "init_time_utc": file_init_utc,
            "valid_time_utc": valid_utc,
            "lead_hours": float(round(lead_h)),
        }
        row.update(metrics)
        rows.append(row)

    return file_init_utc, rows


def _candidate_archive_urls(model_key: str, init_utc: pd.Timestamp) -> list[str]:
    y = init_utc.strftime("%Y")
    m = init_utc.strftime("%m")
    d = init_utc.strftime("%d")
    hh = init_utc.strftime("%H")
    base = f"https://mtarchive.geol.iastate.edu/{y}/{m}/{d}/bufkit/{hh}"
    if model_key == "hrrr":
        return [
            f"{base}/hrrr/hrrr_kflg.buf",
            f"{base}/hrrr/hrrr_flg.buf",
        ]
    return [
        f"{base}/gfs/gfs3_kflg.buf",
        f"{base}/gfs/gfs_kflg.buf",
        f"https://mtarchive.geol.iastate.edu/{y}/{m}/{d}/bufkit/gfs/gfs3_kflg.buf",
    ]


def _candidate_live_urls(model_key: str, probe_init_utc: pd.Timestamp) -> list[str]:
    hh = probe_init_utc.strftime("%H")
    urls = _candidate_archive_urls(model_key, probe_init_utc)
    if model_key == "hrrr":
        urls.extend(
            [
                "https://meteor.geol.iastate.edu/~ckarsten/bufkit/data/hrrr/hrrr_kflg.buf",
                f"ftp://ftp.meteo.psu.edu/pub/bufkit/HRRR/{hh}/hrrr_kflg.buf",
                "ftp://ftp.meteo.psu.edu/pub/bufkit/HRRR/hrrr_kflg.buf",
            ]
        )
    else:
        urls.extend(
            [
                "https://meteor.geol.iastate.edu/~ckarsten/bufkit/data/gfs/gfs3_kflg.buf",
                f"ftp://ftp.meteo.psu.edu/pub/bufkit/GFS/{hh}/gfs3_kflg.buf",
                "ftp://ftp.meteo.psu.edu/pub/bufkit/GFS/gfs3_kflg.buf",
            ]
        )
    return urls


def _download_text(url: str, timeout: int = 20, max_retries: int = 3) -> str | None:
    delay = 1.0
    for attempt in range(max_retries):
        try:
            if url.startswith("ftp://"):
                with urllib.request.urlopen(url, timeout=timeout) as resp:
                    raw = resp.read()
                return raw.decode("latin-1", errors="ignore")
            sess = _get_http_session()
            resp = sess.get(url, timeout=timeout)
            if resp.status_code == 404:
                return None
            if resp.status_code in {429, 500, 502, 503, 504}:
                if attempt + 1 < max_retries:
                    time.sleep(delay)
                    delay *= 2.0
                    continue
                return None
            resp.raise_for_status()
            return resp.text
        except Exception:
            if attempt + 1 < max_retries:
                time.sleep(delay)
                delay *= 2.0
                continue
            return None
    return None


def _fetch_one_cycle(
    model_key: str,
    init_utc: pd.Timestamp,
    max_lead_hours: float,
    allow_live_fallbacks: bool = False,
) -> list[dict]:
    if not allow_live_fallbacks:
        for url in _candidate_archive_urls(model_key, init_utc):
            txt = _download_text(url, timeout=22, max_retries=2)
            if not txt:
                continue
            _, rows = parse_bufkit_text(txt, expected_init_utc=init_utc, max_lead_hours=max_lead_hours, strict_init_match=True)
            if rows:
                return rows
        return []

    # Live operational mode: probe [init_utc, init_utc - 1h, init_utc - 2h, init_utc - 6h]
    # and accept rolling live files whose internal header lags by up to 6h
    for lag_h in (0, 1, 2, 6):
        probe_ts = init_utc - pd.Timedelta(hours=lag_h)
        for url in _candidate_live_urls(model_key, probe_ts):
            txt = _download_text(url, timeout=22, max_retries=3)
            if not txt:
                continue
            _, rows = parse_bufkit_text(txt, expected_init_utc=init_utc, max_lead_hours=max_lead_hours + 6.0, strict_init_match=False)
            if rows:
                return rows
    return []


def fetch_bufkit_for_inits(
    model_key: str,
    init_times_utc: list[pd.Timestamp] | pd.DatetimeIndex,
    max_lead_hours: float,
    max_workers: int = 6,
    allow_live_fallbacks: bool = False,
    label: str = "HIST",
) -> pd.DataFrame:
    """
    Fetch & parse `KFLG` native-level BUFKIT forecast soundings for a list of init cycles.
    """
    key = model_key.strip().lower()
    unique_inits = sorted(
        {
            pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo else pd.Timestamp(t, tz="UTC")
            for t in init_times_utc
        }
    )
    if not unique_inits:
        return pd.DataFrame(columns=["init_time_utc", "valid_time_utc", "lead_hours"] + BUFKIT_FEATURE_COLS)

    t0 = time.monotonic()
    tag = f"{key.upper()}_BUFKIT_{label}"
    total = len(unique_inits)
    log_every = max(1, total // 6)

    all_rows: list[dict] = []
    matched_inits = 0
    done = 0

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        fut_map = {
            pool.submit(_fetch_one_cycle, key, init_ts, max_lead_hours, allow_live_fallbacks): init_ts
            for init_ts in unique_inits
        }
        for fut in as_completed(fut_map):
            done += 1
            try:
                rows = fut.result()
            except Exception:
                rows = []
            if rows:
                matched_inits += 1
                all_rows.extend(rows)

            if total > 1 and (done == 1 or done % log_every == 0 or done == total):
                log_progress(
                    tag,
                    done,
                    total,
                    t0,
                    detail=f"{done}/{total} cycles | matched={matched_inits} ({100.0 * matched_inits / done:.0f}%)",
                )

    elapsed = time.monotonic() - t0
    if not all_rows:
        print(f"[{tag}] 0/{total} BUFKIT cycles matched in {elapsed:.1f}s.", flush=True)
        return pd.DataFrame(columns=["init_time_utc", "valid_time_utc", "lead_hours"] + BUFKIT_FEATURE_COLS)

    out = (
        pd.DataFrame(all_rows)
        .drop_duplicates(subset=["init_time_utc", "lead_hours"], keep="last")
        .sort_values(["init_time_utc", "lead_hours"])
        .reset_index(drop=True)
    )
    pct = 100.0 * matched_inits / total
    print(
        f"[{tag}] Matched {matched_inits}/{total} cycles ({pct:.1f}%) -> {len(out):,} sounding-hours in {elapsed:.1f}s.",
        flush=True,
    )
    return out


def join_bufkit_to_nwp(
    nwp_df: pd.DataFrame,
    bufkit_df: pd.DataFrame | None,
    model_key: str,
    is_live: bool = False,
) -> pd.DataFrame:
    """
    Merge `KFLG` BUFKIT vertical sounding features onto an NWP DataFrame.
    - Historical/replay runs join strictly by `(init_time_utc, lead_int)` and interpolate along lead_hours
      within each `(station_id, init_time_utc)` trajectory.
    - Live runs first try exact `(init_time_utc, lead_int)`; if lagging BUFKIT yields < 50% coverage,
      aligns BUFKIT profiles onto live NWP rows by `valid_time_utc` (within ±3h) so live HRRR/GFS
      still receive full vertical sounding physics.
    """
    if nwp_df is None or nwp_df.empty or bufkit_df is None or bufkit_df.empty:
        return nwp_df

    work = nwp_df.copy()
    work["init_time_utc"] = pd.to_datetime(work["init_time_utc"], utc=True)
    work["lead_hours"] = pd.to_numeric(work["lead_hours"], errors="coerce").fillna(0.0)
    work["valid_time_utc"] = work["init_time_utc"] + pd.to_timedelta(work["lead_hours"], unit="h")
    work["_lead_int"] = np.rint(work["lead_hours"]).astype(int)

    bk = bufkit_df.copy()
    bk["init_time_utc"] = pd.to_datetime(bk["init_time_utc"], utc=True)
    if "valid_time_utc" in bk.columns:
        bk["valid_time_utc"] = pd.to_datetime(bk["valid_time_utc"], utc=True)
    else:
        bk["valid_time_utc"] = bk["init_time_utc"] + pd.to_timedelta(pd.to_numeric(bk["lead_hours"], errors="coerce").fillna(0.0), unit="h")
    bk["_lead_int"] = np.rint(pd.to_numeric(bk["lead_hours"], errors="coerce").fillna(0.0)).astype(int)

    snd_cols = [c for c in BUFKIT_FEATURE_COLS if c in bk.columns]
    if not snd_cols:
        return nwp_df

    drop_existing = [c for c in snd_cols if c in work.columns]
    if drop_existing:
        work = work.drop(columns=drop_existing)

    bk_dedup = bk[["init_time_utc", "valid_time_utc", "_lead_int"] + snd_cols].drop_duplicates(
        subset=["init_time_utc", "_lead_int"], keep="last"
    )
    merged = pd.merge(
        work,
        bk_dedup.drop(columns=["valid_time_utc"]),
        on=["init_time_utc", "_lead_int"],
        how="left",
    )

    exact_cov = float(merged[snd_cols[0]].notna().mean()) if snd_cols else 0.0
    join_mode = "exact_init_lead"

    # Live fallback: if rolling live BUFKIT init lags behind NWP init, align by `valid_time_utc`
    if is_live and exact_cov < 0.50:
        bk_valid = (
            bk.sort_values(["valid_time_utc", "init_time_utc"])
            .drop_duplicates(subset=["valid_time_utc"], keep="last")[["valid_time_utc"] + snd_cols]
            .sort_values("valid_time_utc")
            .reset_index(drop=True)
        )
        base_work = merged.drop(columns=snd_cols, errors="ignore").sort_values("valid_time_utc").reset_index(drop=True)
        merged = pd.merge_asof(
            base_work,
            bk_valid,
            on="valid_time_utc",
            direction="nearest",
            tolerance=pd.Timedelta(hours=3),
        )
        join_mode = "valid_time_nearest_3h"

    merged = merged.sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)

    flag_cols = {"snd_reverse_shear_flag"}
    interp_cols = [c for c in snd_cols if c not in flag_cols]
    grp = merged.groupby(["station_id", "init_time_utc"], sort=False)

    interp_updates: dict[str, pd.Series] = {}
    for col in interp_cols:
        interp_updates[col] = grp[col].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both") if s.notna().any() else s
        )
    if "snd_reverse_shear_flag" in merged.columns:
        interp_updates["snd_reverse_shear_flag"] = grp["snd_reverse_shear_flag"].transform(
            lambda s: s.ffill().bfill() if s.notna().any() else s
        )
    if interp_updates:
        merged = pd.concat(
            [merged.drop(columns=list(interp_updates.keys())), pd.DataFrame(interp_updates, index=merged.index)],
            axis=1,
        )

    if "snd_wdir_3850m_sin" in merged.columns and "snd_wdir_3850m_cos" in merged.columns:
        s_v = merged["snd_wdir_3850m_sin"].to_numpy(dtype=float)
        c_v = merged["snd_wdir_3850m_cos"].to_numpy(dtype=float)
        norm = np.hypot(s_v, c_v)
        good = np.isfinite(norm) & (norm > 1e-6)
        s_clean = np.where(good, s_v / np.where(good, norm, 1.0), s_v)
        c_clean = np.where(good, c_v / np.where(good, norm, 1.0), c_v)
        merged = pd.concat(
            [
                merged.drop(columns=["snd_wdir_3850m_sin", "snd_wdir_3850m_cos"]),
                pd.DataFrame({"snd_wdir_3850m_sin": s_clean, "snd_wdir_3850m_cos": c_clean}, index=merged.index),
            ],
            axis=1,
        )

    ref_col = "snd_wspd_3850m" if "snd_wspd_3850m" in merged.columns else snd_cols[0]
    row_cov = 100.0 * float(merged[ref_col].notna().mean())
    inits_total = int(merged["init_time_utc"].nunique())
    inits_cov = int(merged.loc[merged[ref_col].notna(), "init_time_utc"].nunique())
    print(
        f"[{model_key.upper()}_BUFKIT_JOIN] mode={join_mode} | Attached {len(snd_cols)} sounding features: "
        f"cycle_coverage={inits_cov}/{inits_total} ({100.0 * inits_cov / max(1, inits_total):.1f}%) | "
        f"row_coverage={row_cov:.1f}%",
        flush=True,
    )
    return merged.drop(columns=["_lead_int"], errors="ignore").copy()
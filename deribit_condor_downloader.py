# download_deribit_2022_condor.py
# pip install requests pandas python-dateutil pytz

import os, time, requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from dateutil import tz, rrule

DERIBIT = "https://www.deribit.com/api/v2"
HEADERS = {"Content-Type": "application/json"}

# ============================ API helpers ============================

def _ms(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)

def _get(method: str, params: dict):
    url = f"{DERIBIT}{method}"
    tries = 0
    while True:
        tries += 1
        r = requests.get(url, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 429 and tries < 6:
            time.sleep(1.0 * tries)
            continue
        r.raise_for_status()
        j = r.json()
        if "result" in j:
            return j["result"]
        raise RuntimeError(j)

def list_btc_options(include_expired=True):
    # All BTC options (incl historical)
    return _get(
        "/public/get_instruments",
        {"currency": "BTC", "kind": "option", "expired": include_expired},
    )

def tradingview_ohlc(name: str, start_ms: int, end_ms: int, resolution="1D"):
    res = _get(
        "/public/get_tradingview_chart_data",
        {
            "instrument_name": name,
            "start_timestamp": start_ms,
            "end_timestamp": end_ms,
            "resolution": resolution,
        },
    )
    if not res or res.get("status") == "no_data":
        return pd.DataFrame()
    df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(res["ticks"], unit="ms", utc=True),
            "open": res["open"],
            "high": res["high"],
            "low": res["low"],
            "close": res["close"],
            "volume": res["volume"],
        }
    )
    df["instrument_name"] = name
    return df

# ============================ Selection logic ============================

def choose_expiry_dte_range(meta_df: pd.DataFrame, entry_dt_utc: datetime,
                            dte_min=7, dte_max=14, prefer="min"):
    base = entry_dt_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    exp = meta_df["expiration_ts"].drop_duplicates().sort_values()
    dtes = ((pd.to_datetime(exp, unit="ms", utc=True).dt.normalize() - base).dt.days)
    mask = (dtes >= int(dte_min)) & (dtes <= int(dte_max))
    if not mask.any():
        return None
    cand = exp[mask]
    cand_dte = dtes[mask]
    if prefer == "max":
        target = dte_max
    elif prefer == "mid":
        target = (dte_min + dte_max) / 2
    else:
        target = dte_min
    idx = (cand_dte - target).abs().idxmin()
    return int(cand.loc[idx])

def nearest_index(values, target):
    arr = np.asarray(values, dtype=float)
    return int(np.argmin(np.abs(arr - float(target))))

def pick_with_gap(arr, i_short_hint, i_long_hint, direction="up", min_steps=1):
    n = len(arr)
    if direction == "up":
        short_c = np.arange(0, max(0, n - min_steps))
        if len(short_c) == 0: return None, None
        i_s = int(short_c[np.argmin(np.abs(short_c - i_short_hint))])
        long_c = np.arange(i_s + min_steps, n)
        if len(long_c) == 0: return None, None
        i_l = int(long_c[np.argmin(np.abs(long_c - i_long_hint))])
    else:
        short_c = np.arange(min_steps, n)
        if len(short_c) == 0: return None, None
        i_s = int(short_c[np.argmin(np.abs(short_c - i_short_hint))])
        long_c = np.arange(0, i_s - min_steps + 1)
        if len(long_c) == 0: return None, None
        i_l = int(long_c[np.argmin(np.abs(long_c - i_long_hint))])
    return i_s, i_l

def build_ic_legs_percent(chain_df: pd.DataFrame, spot: float,
                          call_pct=(0.05, 0.10), put_pct=(0.05, 0.10),
                          min_steps_call=1, min_steps_put=1, verbose=False):
    calls = chain_df[chain_df["kind"] == "C"].copy()
    puts  = chain_df[chain_df["kind"] == "P"].copy()
    if calls.empty or puts.empty:
        return None, None

    c_strikes = np.sort(calls["strike_price"].astype(float).unique())
    p_strikes = np.sort(puts["strike_price"].astype(float).unique())
    if len(c_strikes) < 2 or len(p_strikes) < 2:
        return None, None

    cs_t = spot * (1 + call_pct[0])
    cl_t = spot * (1 + call_pct[1])
    ps_t = spot * (1 - put_pct[0])
    pl_t = spot * (1 - put_pct[1])

    i_cs0 = nearest_index(c_strikes, cs_t)
    i_cl0 = nearest_index(c_strikes, cl_t)
    i_ps0 = nearest_index(p_strikes, ps_t)
    i_pl0 = nearest_index(p_strikes, pl_t)

    i_cs, i_cl = pick_with_gap(c_strikes, i_cs0, i_cl0, "up",   min_steps_call)
    i_ps, i_pl = pick_with_gap(p_strikes,  i_ps0, i_pl0, "down", min_steps_put)
    if any(v is None for v in [i_cs, i_cl, i_ps, i_pl]):
        if verbose: print("[skip] cannot satisfy min steps for wings")
        return None, None

    kc_s, kc_l = float(c_strikes[i_cs]), float(c_strikes[i_cl])
    kp_s, kp_l = float(p_strikes[i_ps]), float(p_strikes[i_pl])

    if not (kc_l > kc_s and kp_l < kp_s):
        if verbose: print("[skip] invalid wings", kc_s, kc_l, kp_s, kp_l)
        return None, None

    def pick_one(side_df, strike):
        rows = side_df[np.isclose(side_df["strike_price"].astype(float), float(strike))]
        if rows.empty: return None
        # Prefer active/most recent listing if available
        if "is_active" in rows.columns:
            rows = rows.sort_values(["is_active"], ascending=False)
        return rows.iloc[0].to_dict()

    sc = pick_one(calls, kc_s)
    lc = pick_one(calls, kc_l)
    sp = pick_one(puts,  kp_s)
    lp = pick_one(puts,  kp_l)
    if any(r is None for r in [sc, lc, sp, lp]):
        if verbose: print("[skip] missing legs at selected strikes")
        return None, None

    return [sc, lc, sp, lp], (kc_s, kc_l, kp_s, kp_l)

# ============================ Main downloader for 2022 ============================

def download_year_2022_condor_dataset(
    outfile="data/deribit_option_history_data_2022.csv",
    resolution="1D",
    local_tz="Asia/Bangkok",
    dte_min=7, dte_max=14, dte_prefer="min",
    call_pct=(0.05, 0.10), put_pct=(0.05, 0.10),
    min_steps_call=1, min_steps_put=1,
    verbose=True
):
    os.makedirs(os.path.dirname(outfile), exist_ok=True)

    # 1) Load all BTC options metadata (incl. expired)
    meta = list_btc_options(include_expired=True)
    rows = []
    for m in meta:
        if m.get("kind") != "option" and m.get("option_type") is None:
            continue
        rows.append({
            "instrument_name": m["instrument_name"],
            "expiration_ts": int(m["expiration_timestamp"]),
            "strike_price": float(m["strike"]),
            "kind": m["option_type"].upper(),  # 'call'/'put' -> 'C'/'P'
            "is_active": bool(m.get("is_active", True)),
        })
    meta_df = pd.DataFrame(rows)

    # 2) Prepare list of entry Saturdays in 2022 at 15:00 Bangkok (08:00 UTC)
    tz_local = tz.gettz(local_tz)
    saturdays_local = list(rrule.rrule(rrule.WEEKLY,
                                       dtstart=datetime(2022,1,1,15,0,tzinfo=tz_local),
                                       until=datetime(2022,12,31,15,0,tzinfo=tz_local),
                                       byweekday=rrule.SA))
    # ensure true Saturdays
    saturdays_local = [dt for dt in saturdays_local if dt.weekday()==5]

    all_rows = []
    seen_instruments = set()

    for dt_local in saturdays_local:
        entry_dt_utc = dt_local.astimezone(timezone.utc)

        # 3) pick expiry within DTE window
        expiry_ms = choose_expiry_dte_range(meta_df, entry_dt_utc, dte_min, dte_max, dte_prefer)
        if expiry_ms is None:
            if verbose: print(f"[{dt_local.date()}] no expiry in {dte_min}-{dte_max}D, skip")
            continue

        # 4) Build chain for that expiry
        chain = meta_df[meta_df["expiration_ts"] == expiry_ms].copy()
        if chain.empty:
            if verbose: print(f"[{dt_local.date()}] empty chain at expiry")
            continue

        # 5) Spot at entry from BTC-PERPETUAL (use last close pre-entry)
        tv_under_entry = tradingview_ohlc("BTC-PERPETUAL",
                                          _ms(entry_dt_utc - timedelta(hours=1)),
                                          _ms(entry_dt_utc + timedelta(minutes=1)),
                                          resolution="1")
        if tv_under_entry.empty:
            spot_guess = chain["strike_price"].median()
        else:
            spot_guess = float(tv_under_entry.iloc[-1]["close"])

        # 6) Select IC legs
        legs, strikes = build_ic_legs_percent(chain, spot_guess,
                                              call_pct, put_pct,
                                              min_steps_call, min_steps_put,
                                              verbose=verbose)
        if legs is None:
            continue

        if verbose:
            kc_s, kc_l, kp_s, kp_l = strikes
            print(f"[{dt_local.date()}] spot≈{spot_guess:.2f} | CALL {kc_s}->{kc_l} | PUT {kp_s}->{kp_l}")

        # 7) Fetch candles for each leg, entry->expiry
        start_ms = _ms(entry_dt_utc)
        end_ms   = expiry_ms

        # Underlying series (same window)
        und = tradingview_ohlc("BTC-PERPETUAL", start_ms, end_ms, resolution)[["datetime","close"]]
        und = und.rename(columns={"close":"underlying_price"})

        for leg in legs:
            name = leg["instrument_name"]
            if verbose: print("   -", name)
            dfi = tradingview_ohlc(name, start_ms, end_ms, resolution)
            if dfi.empty:
                if verbose: print("     -> no candles; try skipping this entry")
                continue
            dfi["strike_price"] = float(leg["strike_price"])
            dfi["kind"] = leg["kind"]
            dfi["expiration"] = pd.to_datetime(expiry_ms, unit="ms", utc=True)
            dfi = dfi.merge(und, on="datetime", how="left")
            all_rows.append(dfi)
            seen_instruments.add(name)

    if not all_rows:
        raise RuntimeError("No data collected for 2022 (check API/network or relax settings).")

    out = (pd.concat(all_rows, ignore_index=True)
             .drop_duplicates(subset=["datetime","instrument_name"])
             .sort_values(["datetime","instrument_name"]))

    out = out[["datetime","expiration","instrument_name","strike_price","kind",
               "close","open","high","low","volume","underlying_price"]]

    out.to_csv(outfile, index=False)
    print(f"\nSaved {len(out)} rows for {len(seen_instruments)} instruments → {outfile}")

if __name__ == "__main__":
    download_year_2022_condor_dataset(
        outfile="data/deribit_option_history_data_2022.csv",
        resolution="1D",
        local_tz="Asia/Bangkok",
        dte_min=7, dte_max=14, dte_prefer="min",
        call_pct=(0.05, 0.10),
        put_pct =(0.05, 0.10),
        min_steps_call=1, min_steps_put=1,
        verbose=True
    )

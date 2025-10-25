# -*- coding: utf-8 -*-
"""
Backtest: Iron Condor (REAL Deribit prices)
- Entry: Saturday only if DVOL/HV >= threshold
- Expiry: next Friday
- Structure: Short 105% Call, Long 110% Call, Short 95% Put, Long 90% Put (เลือก strike ใกล้สุดในเชน)
- Dynamic sizing: by DVOL/HV ratio OR by net credit (USD)
- Adaptive slippage/fee: แบ่งตามสภาพคล่อง (volume percentile) ของ legs ณ ตอนเข้า/ออก
- TP/SL: TP = +50% credit, SL = −100% credit (แก้ได้)
- Portfolio base: 15,000 USD (แก้ได้)
Outputs: metrics รวม, ผลตอบแทนรายปี, trade log
"""

import os
import numpy as np
import pandas as pd

# -------------------- File paths --------------------
FILES = {
    "options": "data/deribit_option_history_data.csv",   # Deribit options OHLC
    "dvol1":   "data/BTC_DVOL_2021_2022_1D.csv",         # DVOL part 1
    "dvol2":   "data/BTC_DVOL_2023_2025_AUG_1D.csv",     # DVOL part 2
    "btc":     "data/Bitcoin Historical Data.csv",       # BTC daily prices (for HV20)
}

# -------------------- Scenario / knobs --------------------
SCENARIO = dict(
    portfolio=15000.0,
    entry_threshold=1.10,          # เข้าเทรดเมื่อ DVOL/HV >= 1.20
    expiry_mode='dte_range',     # 'dte_range' | 'exact_dte' | 'target_days' | 'next_friday'
    dte_range=(7, 14),           # ช่วง DTE ที่ยอมรับ [min, max]
    dte_prefer='min',            # 'min' | 'mid' | 'max'  (เลือก expiry ในช่วงให้ใกล้ค่าที่ระบุ)
    # entry_weekday=4            # (ถ้าอยาก fix เข้าเฉพาะศุกร์ ให้ตั้ง 4; ไม่ตั้ง = ใช้เดิม)
    dte_days=7,                  # ใช้เมื่อ expiry_mode='target_days' (เช่น 7, 10, 13 ฯลฯ)
    enable_tp_sl=False,        # <-- ตั้ง False = ไม่มี TP/SL (ถือถึง expiry)
    tp_frac=0.50,                  # TP = 50% ของเครดิต
    sl_mult=1.00,                  # SL = 100% ของเครดิต
    baseline_frac=0.10,            # ฐานขนาด position = 10% ของพอร์ต (ใช้เป็น scaler)
    sizing_mode='ratio',           # 'ratio' (DVOL/HV) หรือ 'credit' (USD net credit ต่อ 1 condor)
    # sizing (DVOL/HV)
    sizing_ratio_breaks=(1.0,1.2,1.5),       # (min, mid, high)
    sizing_ratio_mults=(0.0,1.0,1.5,2.0),    # <min, [min,mid), [mid,high), >=high
    # sizing (credit USD ต่อ 1 condor)
    sizing_credit_breaks=(50,150,300),
    sizing_credit_mults=(0.5,1.0,1.5,2.0),
    # adaptive fees/slippage ตามสภาพคล่อง (กำหนดเป็น per-leg)
    low_fee=0.0005, mid_fee=0.0003, high_fee=0.0002,
    low_slip=0.010, mid_slip=0.005, high_slip=0.003,
    condor_short=0.05,   # short strike = spot*(1+0.05) สำหรับ call, spot*(1-0.05) สำหรับ put
    condor_long=0.10,    # long strike = spot*(1+0.10) สำหรับ call, spot*(1-0.10) สำหรับ put
    min_steps_call=1,   # อย่างน้อย 1 ช่อง
    min_steps_put =1,
)

# -------------------- Utilities --------------------
def _to_float(x):
    if isinstance(x,str):
        return float(x.replace(',',''))
    return float(x)

def load_dvol_hv(files=FILES):
    """อ่าน DVOL (percent) และคำนวณ HV20 (percent) จาก BTC daily แล้วรวมเป็นตารางต่อวัน (date)"""
    # DVOL: ใช้คอลัมน์ close เป็นเปอร์เซ็นต์
    dv_list = []
    for k in ['dvol1','dvol2']:
        if not os.path.exists(files[k]):
            continue
        dv = pd.read_csv(files[k])
        if 'datetime' in dv.columns:
            dv['date'] = pd.to_datetime(dv['datetime']).dt.tz_convert(None).dt.normalize()
        elif 'Date' in dv.columns:
            dv['date'] = pd.to_datetime(dv['Date']).dt.normalize()
        else:
            # fallback พยายามอ่านคอลัมน์ถัดไปเป็นวันที่
            dv['date'] = pd.to_datetime(dv.iloc[:,1], errors='coerce').dt.normalize()
        dv = dv[['date','close']].rename(columns={'close':'dvol_pct'})
        dv_list.append(dv)
    if not dv_list:
        raise ValueError("DVOL files not found or unreadable.")
    dvol = pd.concat(dv_list, ignore_index=True).dropna().drop_duplicates(subset=['date']).sort_values('date')

    # HV20: จากราคาบิทคอยน์
    if not os.path.exists(files['btc']):
        raise ValueError("BTC price file not found.")
    btc = pd.read_csv(files['btc'], skiprows=2)

    # Rename columns to consistent lowercase names
    btc.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
    # 'Date' รูปแบบ mm/dd/YYYY
    #print(btc.columns)
    #print(btc.head())
    btc['date'] = pd.to_datetime(btc['Date'], format='%Y-%m-%d')
    btc['Price'] = btc['Close'].apply(_to_float)
    btc = btc.sort_values('date')
    btc['ret'] = np.log(btc['Price']).diff()
    hv20_daily = btc['ret'].rolling(20).std()
    hv20_annual = hv20_daily * np.sqrt(365) * 100.0  # เป็น percent
    hv_df = pd.DataFrame({'date': btc['date'], 'hv20_pct': hv20_annual})

    # merge & ratio
    vol_df = pd.merge(dvol, hv_df, on='date', how='inner')
    vol_df['ratio'] = vol_df['dvol_pct'] / vol_df['hv20_pct']
    return vol_df

def parse_kind(sym):
    if not isinstance(sym, str): return None
    return 'C' if sym.endswith('-C') else ('P' if sym.endswith('-P') else None)

def pick_nearest_strike(available, target):
    s = pd.Series(available).dropna().astype(float)
    if s.empty: return None
    idx = (s - target).abs().idxmin()
    return float(s.loc[idx])

def find_chain(df, date_ts, expiry_ts):
    chain = df[(df['datetime']==date_ts) & (df['expiration']==expiry_ts)].copy()
    if chain.empty:
        chain = df[(df['datetime']==date_ts) & (df['expiration'].dt.date==expiry_ts.date())].copy()
    if chain.empty:
        return None
    chain['kind'] = chain['instrument_name'].apply(parse_kind)
    return chain

def price_leg_usd(row):
    # ราคาต่อสัญญา (BTC) * underlying USD
    return float(row['close']) * float(row['underlying_price'])

def open_credit_usd(legs_rows, fee_rate, slip_rate):
    shorts = price_leg_usd(legs_rows['short_call']) + price_leg_usd(legs_rows['short_put'])
    longs  = price_leg_usd(legs_rows['long_call'])  + price_leg_usd(legs_rows['long_put'])
    credit = (shorts * (1 - slip_rate) - longs * (1 + slip_rate))
    fees   = (shorts + longs) * fee_rate
    return +abs(credit - fees)  # ensure credit is positive inflow


def close_cost_usd(legs_rows, fee_rate, slip_rate):
    shorts = price_leg_usd(legs_rows['short_call']) + price_leg_usd(legs_rows['short_put'])
    longs  = price_leg_usd(legs_rows['long_call'])  + price_leg_usd(legs_rows['long_put'])
    cost   = (shorts * (1 + slip_rate) - longs * (1 - slip_rate))
    fees   = (shorts + longs) * fee_rate
    return abs(cost + fees)

def build_ic_legs(
    chain,
    spot,
    mode='percent',
    # --- percent mode: ระบุระยะจาก spot เป็นสัดส่วน
    call_pct=(0.05, 0.10),     # (short_call %, long_call %)
    put_pct =(0.05, 0.10),     # (short_put  %, long_put  %)
    # --- steps mode: ระบุจำนวน "ช่องสไตรค์" จาก short
    call_steps=1,              # long_call = short_call + call_steps
    put_steps =1,              # long_put  = short_put  - put_steps
    # --- abs mode: ระบุความกว้างเป็นจำนวนเงินของ strike
    call_abs=None,             # long_call_strike = short_call_strike + call_abs
    put_abs =None,             # long_put_strike  = short_put_strike  - put_abs
    # --- target ของ short (ถ้าไม่ใส่ จะใช้ตัวแรกของคู่ percent)
    call_short_target_pct=None,  # ถ้า None → ใช้ call_pct[0]
    put_short_target_pct =None,  # ถ้า None → ใช้ put_pct[0]
    # --- กันปีกชนกัน: ต้องห่างกันอย่างน้อยกี่ "ช่องสไตรค์"
    min_steps_call=1,
    min_steps_put =1,
    # --- อื่น ๆ
    verbose=False,
    atol=1e-9,
):
    """
    Return:
      dict {'short_call','long_call','short_put','long_put'} (แต่ละค่าเป็น row ของ chain) หรือ None ถ้าจับคู่ไม่ได้

    โหมด:
      - 'percent':   ใช้ call_pct / put_pct เป็นสัดส่วนของ spot
      - 'steps':     ใช้จำนวนช่องสไตรค์จาก short
      - 'abs':       ใช้ความกว้างเป็นจำนวนเงินของ strike
    """

    if chain is None or len(chain) == 0:
        return None

    calls = chain[chain['kind'] == 'C'].copy()
    puts  = chain[chain['kind'] == 'P'].copy()
    if calls.empty or puts.empty:
        return None

    call_strikes = np.sort(calls['strike_price'].astype(float).unique())
    put_strikes  = np.sort(puts['strike_price'].astype(float).unique())
    if len(call_strikes) < 2 or len(put_strikes) < 2:
        return None

    def nearest_idx(arr, target):
        return int(np.argmin(np.abs(arr - target)))

    def pick_with_gap(arr, i_short_hint, i_long_hint, direction='up', min_steps=1):
        """
        เลือก index คู่ (i_short, i_long) โดยบังคับ gap อย่างน้อย min_steps
        - direction='up'  : long index > short index   (ใช้กับ CALL)
        - direction='down': long index < short index   (ใช้กับ PUT)
        i_short_hint / i_long_hint เป็น "เป้า" เพื่อเลือกตัวที่ใกล้ที่สุดภายใต้ข้อจำกัด
        """
        n = len(arr)
        if direction == 'up':
            # short เลือกให้ไม่เกิน n-1-min_steps
            i_s_cands = np.arange(0, max(0, n - min_steps))
            if len(i_s_cands) == 0: return None, None
            i_s = int(i_s_cands[np.argmin(np.abs(i_s_cands - i_short_hint))])
            i_l_cands = np.arange(i_s + min_steps, n)
            if len(i_l_cands) == 0: return None, None
            i_l = int(i_l_cands[np.argmin(np.abs(i_l_cands - i_long_hint))])
        else:
            # short เลือกให้ไม่ต่ำกว่า min_steps
            i_s_cands = np.arange(min_steps, n)
            if len(i_s_cands) == 0: return None, None
            i_s = int(i_s_cands[np.argmin(np.abs(i_s_cands - i_short_hint))])
            i_l_cands = np.arange(0, i_s - min_steps + 1)
            if len(i_l_cands) == 0: return None, None
            i_l = int(i_l_cands[np.argmin(np.abs(i_l_cands - i_long_hint))])
        return i_s, i_l

    # ---------- คำนวณ index ของแต่ละโหมด ----------
    if mode == 'percent':
        cs_target = spot * (1 + call_pct[0])
        cl_target = spot * (1 + call_pct[1])
        ps_target = spot * (1 - put_pct[0])
        pl_target = spot * (1 - put_pct[1])

        i_cs0 = nearest_idx(call_strikes, cs_target)
        i_cl0 = nearest_idx(call_strikes, cl_target)
        i_ps0 = nearest_idx(put_strikes,  ps_target)
        i_pl0 = nearest_idx(put_strikes,  pl_target)

        # บังคับ gap ขั้นต่ำด้วย pick_with_gap (ใช้ hint เป็น indexเป้าหมาย)
        i_cs, i_cl = pick_with_gap(call_strikes, i_cs0, i_cl0, direction='up',   min_steps=min_steps_call)
        i_ps, i_pl = pick_with_gap(put_strikes,  i_ps0, i_pl0, direction='down', min_steps=min_steps_put)
        if any(v is None for v in [i_cs, i_cl, i_ps, i_pl]):
            if verbose:
                print("[WARN] percent mode cannot satisfy min_steps; skip")
            return None

    elif mode == 'steps':
        # short targets (ใกล้ spot*(1±x%)); ถ้าไม่ได้ระบุ ใช้ 5% เป็นดีฟอลต์
        cst = call_short_target_pct if call_short_target_pct is not None else call_pct[0]
        pst = put_short_target_pct  if put_short_target_pct  is not None else put_pct[0]
        i_cs = nearest_idx(call_strikes, spot * (1 + cst))
        i_ps = nearest_idx(put_strikes,  spot * (1 - pst))

        i_cl = i_cs + int(max(call_steps, min_steps_call))
        i_pl = i_ps - int(max(put_steps,  min_steps_put))

        # กันขอบ
        if i_cl >= len(call_strikes) or i_pl < 0:
            if verbose:
                print("[WARN] steps mode out-of-bounds; skip")
            return None

    elif mode == 'abs':
        if call_abs is None or put_abs is None:
            return None
        cst = call_short_target_pct if call_short_target_pct is not None else call_pct[0]
        pst = put_short_target_pct  if put_short_target_pct  is not None else put_pct[0]
        i_cs = nearest_idx(call_strikes, spot * (1 + cst))
        i_ps = nearest_idx(put_strikes,  spot * (1 - pst))

        desired_cl = call_strikes[i_cs] + float(call_abs)
        desired_pl = put_strikes[i_ps]  - float(put_abs)

        i_cl0 = nearest_idx(call_strikes, desired_cl)
        i_pl0 = nearest_idx(put_strikes,  desired_pl)

        # บังคับ gap ขั้นต่ำด้วย pick_with_gap
        i_cs, i_cl = pick_with_gap(call_strikes, i_cs, i_cl0, direction='up',   min_steps=min_steps_call)
        i_ps, i_pl = pick_with_gap(put_strikes,  i_ps, i_pl0, direction='down', min_steps=min_steps_put)
        if any(v is None for v in [i_cs, i_cl, i_ps, i_pl]):
            if verbose:
                print("[WARN] abs mode cannot satisfy min_steps; skip")
            return None

    else:
        raise ValueError("mode must be one of: 'percent', 'steps', 'abs'")

    kc_s = float(call_strikes[i_cs]); kc_l = float(call_strikes[i_cl])
    kp_s = float(put_strikes[i_ps]);  kp_l = float(put_strikes[i_pl])

    # ความปลอดภัย: ต้องได้ condor จริง
    if not (kc_l > kc_s and kp_l < kp_s):
        if verbose:
            print(f"[WARN] zero-width/invalid wings: CALL {kc_s}->{kc_l}, PUT {kp_s}->{kp_l}")
        return None

    # ---------- เลือกแถวของแต่ละขา (สภาพคล่องดีที่สุด) ----------
    def pick_row(side_df, strike_val):
        mask = np.isclose(side_df['strike_price'].astype(float).values, float(strike_val), rtol=0.0, atol=atol)
        rows = side_df.loc[mask]
        if rows.empty:
            return None
        if 'bid_price' in rows.columns:
            rows = rows.sort_values(['bid_price', 'volume'], ascending=[False, False])
        else:
            rows = rows.sort_values(['volume', 'close'], ascending=[False, False])
        return rows.iloc[0]

    sc = pick_row(calls, kc_s)
    lc = pick_row(calls, kc_l)
    sp = pick_row(puts,  kp_s)
    lp = pick_row(puts,  kp_l)
    if any(r is None for r in [sc, lc, sp, lp]):
        if verbose:
            print("[WARN] missing rows for some strikes; skip")
        return None

    if verbose:
        print(f"[IC] spot={spot:.2f} | CALL {kc_s}->{kc_l} (steps {i_cl-i_cs}) "
              f"| PUT {kp_s}->{kp_l} (steps {i_ps-i_pl})")

    return {'short_call': sc, 'long_call': lc, 'short_put': sp, 'long_put': lp}



def get_next_friday(ts):
    d = ts
    delta = (4 - d.weekday()) % 7
    if delta == 0: delta = 7
    return d.normalize() + pd.Timedelta(days=delta)

def size_multiplier_ratio(ratio, brk=(1.0,1.2,1.5), mult=(0.0,1.0,1.5,2.0)):
    a,b,c = brk; m0,m1,m2,m3 = mult
    if np.isnan(ratio) or ratio < a: return m0
    if ratio < b: return m1
    if ratio < c: return m2
    return m3

def size_multiplier_credit(credit_usd, brk=(50,150,300), mult=(0.5,1.0,1.5,2.0)):
    x,y,z = brk; m0,m1,m2,m3 = mult
    if credit_usd < x: return m0
    if credit_usd < y: return m1
    if credit_usd < z: return m2
    return m3

def dynamic_fee_slip_by_liquidity(vol_sum, p25, p75, cfg=SCENARIO):
    if vol_sum <= p25:   return cfg['low_fee'], cfg['low_slip']
    if vol_sum >= p75:   return cfg['high_fee'], cfg['high_slip']
    return cfg['mid_fee'], cfg['mid_slip']

def cost_to_close_now(leg_syms, ts, opt, p25, p75, cfg):
    # grab one row per leg at ts (fallback to ffill if needed)
    rows = {}
    for k,s in leg_syms.items():
        r = opt[(opt['instrument_name']==s) & (opt['datetime']<=ts)].sort_values('datetime').tail(1)
        if r.empty: return None
        rows[k] = r.iloc[0]
    # liquidity tier at this bar
    vol_sum = float(rows['short_call']['volume'] + rows['short_put']['volume'] +
                    rows['long_call']['volume']  + rows['long_put']['volume'])
    fee, slip = dynamic_fee_slip_by_liquidity(vol_sum, p25, p75, cfg)
    return close_cost_usd(rows, fee, slip)

def pick_expiry_by_target_days(opt, entry_dt, target_days):
    # อยากได้ expiry >= entry_dt + target_days (ปัดขึ้นเป็นวันหมดอายุที่มีจริงในเชน)
    want = entry_dt.normalize() + pd.Timedelta(days=int(target_days))
    expiries = (opt[opt['datetime']==entry_dt]['expiration']
                .dropna().drop_duplicates().sort_values())
    # เผื่อไม่มีเชนที่ timestamp เท่ากัน ให้ใช้ทุก expiry แล้วคัด >= want
    if expiries.empty:
        expiries = (opt['expiration'].dropna().drop_duplicates().sort_values())
    cand = expiries[expiries >= want]
    return cand.iloc[0] if len(cand)>0 else (expiries.iloc[-1] if len(expiries)>0 else None)

def choose_expiry_exact_dte(opt: pd.DataFrame, entry_dt: pd.Timestamp, days: int = 7):
    """
    เลือกวันหมดอายุที่ 'ตรงกับ' entry_dt + days (เทียบแบบวันปฏิทิน)
    - พยายามใช้ expiry ที่มีอยู่ใน snapshot ของวันเข้า (entry_dt) ก่อน
    - ถ้า snapshot ว่าง ให้ใช้ expiry ทั้งชุดในดาต้า
    - คืนค่า Timestamp ของ expiry ที่อยู่ใน 'วัน' เป้าหมาย (เลือกตัวแรกในวันนั้น)
    - ถ้าไม่มีตรงวันเป๊ะ → คืน None
    """
    base = pd.Timestamp(entry_dt).normalize()
    target_date = (base + pd.Timedelta(days=int(days))).date()

    # ขอบเขตแรก: expiry ที่ปรากฏในสแน็ปของเวลาเข้าเทรด
    scope = opt.loc[opt['datetime'] == entry_dt, 'expiration']
    if scope.empty:
        # เผื่อ timestamp ไม่ตรงเป๊ะ ให้ใช้ทั้งชุด
        scope = opt['expiration']

    expiries = scope.dropna().drop_duplicates().sort_values()
    # เลือก expiry ที่ 'วัน' ตรงกับ target_date (เวลาจะเป็นอะไรก็ได้ในวันนั้น)
    hit = expiries[expiries.dt.date == target_date]
    return hit.iloc[0] if not hit.empty else None


def choose_expiry_dte_range(opt, entry_dt, dte_min=7, dte_max=14, prefer='min'):
    # เอา expiry ทั้งหมดที่มี (พยายามจากสแน็ป entry_dt ก่อน)
    snaps = opt[opt['datetime'] == entry_dt]
    expiries = snaps['expiration'].dropna().drop_duplicates().sort_values()
    if expiries.empty:
        expiries = opt['expiration'].dropna().drop_duplicates().sort_values()
        if expiries.empty:
            return None
    print(entry_dt,"expiry in function", expiries)
    base = entry_dt.normalize()
    dtes = (expiries.dt.normalize() - base).dt.days

    mask = (dtes >= int(dte_min)) & (dtes <= int(dte_max))
    if not mask.any():
        return None

    cand_exp = expiries[mask]
    cand_dte = dtes[mask]
    print("cand_dte", cand_dte)
    if prefer == 'min':
        target = dte_min
    elif prefer == 'max':
        target = dte_max
    else:  # 'mid'
        target = (dte_min + dte_max) / 2

    idx = (cand_dte - target).abs().idxmin()
    return cand_exp.loc[idx]

def choose_expiry(opt, entry_dt, cfg):
    mode = cfg.get('expiry_mode', 'dte_range')
    if mode == 'dte_range':
        mn, mx = cfg.get('dte_range', (7,14))
        prefer = cfg.get('dte_prefer', 'min')
        return choose_expiry_dte_range(opt, entry_dt, mn, mx, prefer)
    elif mode == 'exact_dte':
        return choose_expiry_exact_dte(opt, entry_dt, cfg.get('dte_exact_days', 7))
    elif mode == 'target_days':
        return pick_expiry_by_target_days(opt, entry_dt, cfg.get('dte_days', 7))
    else:  # 'next_friday'
        return get_next_friday(entry_dt)



# -------------------- Backtest core --------------------
def backtest_dynamic_ic_real(cfg=SCENARIO, files=FILES):
    # 1) options data
    if not os.path.exists(files['options']):
        raise FileNotFoundError(f"Options CSV not found: {files['options']}")
    opt = pd.read_csv(files['options'])
    opt['datetime']   = pd.to_datetime(opt['datetime'])
    opt['expiration'] = pd.to_datetime(opt['expiration'])
    opt = opt.sort_values(['datetime','expiration','instrument_name']).reset_index(drop=True)

    # 2) DVOL/HV ratio per date
    vol_df = load_dvol_hv(files)

    # 3) Adaptive fee/slip tiers from volume percentiles
    vol_per_leg = opt['volume'].clip(lower=0).astype(float)
    p25, p75 = np.nanpercentile(vol_per_leg, 25), np.nanpercentile(vol_per_leg, 75)

    # 4) Saturdays in options dataset
    entry_dates = sorted({pd.Timestamp(d) for d in opt['datetime'].unique()
                          if pd.Timestamp(d).weekday()==5})

    trades, equity = [], []

    for dt in entry_dates:
        # match DVOL/HV ratio by date
        vr = vol_df[vol_df['date']==dt.normalize()]
        ratio = float(vr['ratio'].iloc[0]) if not vr.empty else np.nan
        print(dt,ratio)
        if np.isnan(ratio) or ratio < cfg['entry_threshold']:
            continue

        snap = opt[opt['datetime']==dt]
        if snap.empty: 
            continue
        spot = float(snap['underlying_price'].median())
        
        expiry = choose_expiry(opt, dt, cfg)
        
        if expiry is None:
            continue

        # กัน edge case timezone/เวลา: ตรวจ DTE อีกครั้งว่าตรงตามต้องการจริง
        dte_days = int((expiry.normalize() - dt.normalize()).days)
        if cfg.get('expiry_mode') == 'exact_dte' and dte_days != cfg.get('dte_exact_days', 7):
            continue
        chain = find_chain(opt, dt, expiry)
        if chain is None:
            continue

        legs_open  = build_ic_legs(chain, spot, mode='percent',
                     call_pct=(cfg['condor_short'], cfg['condor_long']),   # SC ~ +5%, LC ~ +10%
                     put_pct =(cfg['condor_short'], cfg['condor_long']))   # SP ~ -5%, LP ~ -10%
        if legs_open is None:
            continue
        

        #print(dt,vr,ratio,spot,expiry,[legs_open[k]['instrument_name'] for k in legs_open])
        vol_sum_entry = float(legs_open['short_call']['volume'] + legs_open['short_put']['volume'] +
                              legs_open['long_call']['volume'] + legs_open['long_put']['volume'])
        fee_open, slip_open = dynamic_fee_slip_by_liquidity(vol_sum_entry, p25, p75, cfg)

        credit_usd = open_credit_usd(legs_open, fee_open, slip_open)
        #print(f"Credit USD: {credit_usd:.2f}, Expected Positive")

        # sizing rule
        if cfg['sizing_mode']=='ratio':
            size_mult = size_multiplier_ratio(ratio, cfg['sizing_ratio_breaks'], cfg['sizing_ratio_mults'])
        else:
            size_mult = size_multiplier_credit(credit_usd, cfg['sizing_credit_breaks'], cfg['sizing_credit_mults'])
        if size_mult <= 0:
            continue

        # scale PnL linearly (per-1000 notionals heuristic)
        pos_scale = size_mult * (cfg['baseline_frac'] * cfg['portfolio'] / 1000.0)

        # build MTM path until expiry
        expiry_ts = pd.Timestamp(legs_open['short_call']['expiration'])
        rows_range = opt[(opt['expiration']==expiry_ts) & (opt['datetime']>=dt) & (opt['datetime']<=expiry_ts)]
        if rows_range.empty: 
            continue

        leg_syms = {
            'short_call': legs_open['short_call']['instrument_name'],
            'long_call' : legs_open['long_call']['instrument_name'],
            'short_put' : legs_open['short_put']['instrument_name'],
            'long_put'  : legs_open['long_put']['instrument_name'],
        }
        leg_strikes = {
            'kc_short': float(legs_open['short_call']['strike_price']),
            'kc_long' : float(legs_open['long_call']['strike_price']),
            'kp_short': float(legs_open['short_put']['strike_price']),
            'kp_long' : float(legs_open['long_put']['strike_price']),
        }
        leg_expiry = pd.Timestamp(legs_open['short_call']['expiration']) 
        spot_open = float(spot)

        # วิธีหา spot_exit แบบ robust:
        def get_spot_at(ts):
            r = opt[opt['datetime']==ts]
            if r.empty:
                # fallback ffill ล่าสุดก่อน ts
                r = opt[opt['datetime']<=ts].sort_values('datetime').tail(1)
            return float(r['underlying_price'].median()) if not r.empty else np.nan



        path = None
        for k,sym in leg_syms.items():
            dfk = rows_range[rows_range['instrument_name']==sym][['datetime','close','underlying_price','volume']].rename(
                columns={'close':f'close_{k}','underlying_price':f'under_{k}','volume':f'vol_{k}'}
            )
            path = dfk if path is None else path.merge(dfk, on='datetime', how='outer')
        if path is None or path.empty:
            continue
        path = path.sort_values('datetime').ffill().dropna()

        # per-condor debit & MTM
        def legs_value_usd(row):
            sc = row['close_short_call'] * row['under_short_call']
            sp = row['close_short_put']  * row['under_short_put']
            lc = row['close_long_call']  * row['under_long_call']
            lp = row['close_long_put']   * row['under_long_put']
            return (sc + sp) - (lc + lp)
        path['debit'] = path.apply(legs_value_usd, axis=1)
        init_debit = path['debit'].iloc[0]
        path['mtm_one'] = -(path['debit'] - init_debit)          # per condor
        path['mtm_scaled'] = path['mtm_one'] * pos_scale         # scaled PnL

        # TP/SL on scaled PnL vs execution credit (scaled)
        exit_idx = None; exit_reason='expiry'
        if cfg['enable_tp_sl']:
            for i, ts in enumerate(path['datetime']):
                if i == 0:  # กันชน SL จาก round-trip spread แท่งแรก
                    continue
                cost_now = cost_to_close_now(leg_syms, ts, opt, p25, p75, cfg)
                if cost_now is None:
                    continue
                pnl_one_exec = credit_usd - cost_now
                pnl_scaled_exec = pnl_one_exec * pos_scale

                if pnl_scaled_exec >= cfg['tp_frac'] * credit_usd * pos_scale:
                    exit_idx = i; exit_reason='TP'; break
                if pnl_scaled_exec <= -cfg['sl_mult'] * credit_usd * pos_scale:
                    exit_idx = i; exit_reason='SL'; break
            spot_exit = get_spot_at(path['datetime'].iloc[exit_idx] if exit_idx is not None else path['datetime'].iloc[-1])

        if exit_idx is None:
            close_dt = path['datetime'].iloc[-1]
            spot_exit = get_spot_at(path['datetime'].iloc[exit_idx] if exit_idx is not None else path['datetime'].iloc[-1])
            # ใช้ราคา ณ close_dt (หรือแถวล่าสุดถ้าไม่มี)
            def row_latest(sym, ts):
                r = opt[(opt['instrument_name']==sym) & (opt['datetime']==ts)]
                if r.empty:
                    r = opt[opt['instrument_name']==sym].sort_values('datetime').iloc[[-1]]
                return r.iloc[0]
            legs_close = {k:row_latest(sym, close_dt) for k,sym in leg_syms.items()}
            vol_sum_exit = float(legs_close['short_call']['volume'] + legs_close['short_put']['volume'] +
                                 legs_close['long_call']['volume'] + legs_close['long_put']['volume'])
            fee_exit, slip_exit = dynamic_fee_slip_by_liquidity(vol_sum_exit, p25, p75, cfg)
            cost_one = close_cost_usd(legs_close, fee_exit, slip_exit)
            realized_one = credit_usd - cost_one
            realized_scaled = realized_one * pos_scale
            adj = realized_scaled - path['mtm_scaled'].iloc[-1]
            equity.append({'date': close_dt, 'pnl': adj})
            trades.append({
                'open_date'   : dt,
                'close_date'  : close_dt,
                'exit'        : exit_reason,
                'ratio'       : ratio,
                'size_mult'   : size_mult,
                'pos_scale'   : pos_scale,
                'credit_usd'  : credit_usd,
                'realized_usd': realized_scaled,
                # ----- บันทึก contracts ที่เปิด -----
                'short_call'  : leg_syms['short_call'],
                'long_call'   : leg_syms['long_call'],
                'short_put'   : leg_syms['short_put'],
                'long_put'    : leg_syms['long_put'],
                'kc_short'    : leg_strikes['kc_short'],
                'kc_long'     : leg_strikes['kc_long'],
                'kp_short'    : leg_strikes['kp_short'],
                'kp_long'     : leg_strikes['kp_long'],
                'expiry'      : leg_expiry,
                'btc_spot_open': spot_open,
                'btc_spot_exit': spot_exit,
            })
        else:
            close_dt = path['datetime'].iloc[exit_idx]
            def row_at(sym, ts):
                r = opt[(opt['instrument_name']==sym) & (opt['datetime']==ts)]
                return r.iloc[0] if not r.empty else None
            legs_close = {k:row_at(sym, close_dt) for k,sym in leg_syms.items()}
            if any(v is None for v in legs_close.values()): 
                continue
            vol_sum_exit = float(legs_close['short_call']['volume'] + legs_close['short_put']['volume'] +
                                 legs_close['long_call']['volume'] + legs_close['long_put']['volume'])
            fee_exit, slip_exit = dynamic_fee_slip_by_liquidity(vol_sum_exit, p25, p75, cfg)
            cost_one = close_cost_usd(legs_close, fee_exit, slip_exit)
            realized_one = credit_usd - cost_one
            realized_scaled = realized_one * pos_scale
            adj = realized_scaled - path['mtm_scaled'].iloc[exit_idx]
            equity.append({'date': close_dt, 'pnl': adj})
            trades.append({
                'open_date'   : dt,
                'close_date'  : close_dt,
                'exit'        : exit_reason,
                'ratio'       : ratio,
                'size_mult'   : size_mult,
                'pos_scale'   : pos_scale,
                'credit_usd'  : credit_usd,
                'realized_usd': realized_scaled,
                # ----- บันทึก contracts ที่เปิด -----
                'short_call'  : leg_syms['short_call'],
                'long_call'   : leg_syms['long_call'],
                'short_put'   : leg_syms['short_put'],
                'long_put'    : leg_syms['long_put'],
                'kc_short'    : leg_strikes['kc_short'],
                'kc_long'     : leg_strikes['kc_long'],
                'kp_short'    : leg_strikes['kp_short'],
                'kp_long'     : leg_strikes['kp_long'],
                'expiry'      : leg_expiry,
                'btc_spot_open': spot_open,
                'btc_spot_exit': spot_exit,
            })

    # ===== Summaries =====
    if not equity:
        return (
            pd.DataFrame(), 
            pd.DataFrame(), 
            pd.DataFrame(trades)
        )

    e = pd.DataFrame(equity).groupby('date')['pnl'].sum().sort_index()
    eq = e.cumsum()
    daily = e.resample('D').sum().fillna(0.0)
    sharpe = (daily.mean()/daily.std()*np.sqrt(365)) if daily.std()>0 else np.nan
    runmax = eq.cummax()
    maxdd = (eq - runmax).min()
    yrs = (eq.index[-1]-eq.index[0]).days/365.0 if len(eq)>1 else np.nan
    total_return = eq.iloc[-1]
    ann = (1 + total_return/cfg['portfolio'])**(1/yrs) - 1 if yrs and yrs>0 else np.nan

    trades_df = pd.DataFrame(trades)
    metrics = pd.DataFrame([{
        'Strategy': f"IC(REAL) — {cfg['sizing_mode']} sizing, thr={cfg['entry_threshold']}",
        'Trades': len(trades_df),
        'Win Rate (%)': round((trades_df['realized_usd']>0).mean()*100,2) if len(trades_df)>0 else np.nan,
        'Total PnL (USD)': round(total_return,2),
        'Annual Return (CAGR, %)': round(ann*100,2) if not np.isnan(ann) else np.nan,
        'Sharpe (daily)': round(sharpe,2) if not np.isnan(sharpe) else np.nan,
        'MaxDD (USD)': round(maxdd,2) if not np.isnan(maxdd) else np.nan,
        'MaxDD (%)': round(maxdd/cfg['portfolio']*100,2) if not np.isnan(maxdd) else np.nan,
        'Avg PnL/Trade (USD)': round(trades_df['realized_usd'].mean(),2) if len(trades_df)>0 else np.nan
    }])

    yearly = daily.resample('YE').sum()
    yearly_df = pd.DataFrame({
        'Year': yearly.index.year,
        'Return (USD)': yearly.values,
        'Return (%)': (yearly.values/cfg['portfolio']*100).round(2)
    })

    return metrics, yearly_df, trades_df


# ================== HOW TO RUN ==================
if __name__ == "__main__":
    metrics, yearly, trades = backtest_dynamic_ic_real(SCENARIO, FILES)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    trades.to_csv(f"data/trades_{stamp}.csv", index=False)
    # พิมพ์ดูคร่าว ๆ
    print("\n=== Metrics ===\n", metrics.to_string(index=False))
    print("\n=== Yearly Returns ===\n", yearly.to_string(index=False))
    #print("\n=== Trades (head) ===\n", trades.head(20).to_string(index=False))

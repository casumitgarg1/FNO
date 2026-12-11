"""
F&O Options Signal Dashboard — NSE (India)
==========================================
Ranks the Top 10 CALL and Top 10 PUT options every refresh, scores each one
(0-100), explains WHY, and gives BUY / HOLD / SELL signals with entry,
target and stop-loss. Includes a paper-trade tracker that fires SELL signals.

Run:
    pip install streamlit pandas numpy requests plotly
    streamlit run fno_dashboard.py

Data sources:
    * Demo (simulated)  – works anytime, offline, for testing the logic.
    * NSE live          – public NSE option-chain JSON. NSE updates this every
                          few seconds and blocks aggressive polling, so the UI
                          refreshes every 1 s but the network fetch is cached
                          (default 3 s). For true tick-by-tick data, plug your
                          broker API (Kite / Upstox / Angel SmartAPI) into
                          `fetch_chain()`.

DISCLAIMER: Educational tool. Not SEBI-registered investment advice.
Options trading carries high risk; always use your own judgement & stop-losses.
"""

import json
import math
import os
import time
import zlib
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

# ───────────────────────────── CONFIG ─────────────────────────────
IST = ZoneInfo("Asia/Kolkata")
RISK_FREE = 0.065
INDEX_SYMBOLS = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"]
# Fallback F&O stock list. In "NSE live" mode the official list is downloaded
# from NSE automatically (NSE adds/removes F&O stocks every few months).
STOCK_SYMBOLS = sorted("""
360ONE ABB ABCAPITAL ADANIENSOL ADANIENT ADANIGREEN ADANIPORTS ALKEM AMBER AMBUJACEM
ANGELONE APLAPOLLO APOLLOHOSP ASHOKLEY ASIANPAINT ASTRAL AUBANK AUROPHARMA AXISBANK
BAJAJ-AUTO BAJAJFINSV BAJFINANCE BANDHANBNK BANKBARODA BANKINDIA BDL BEL BHARATFORG
BHARTIARTL BHEL BIOCON BLUESTARCO BOSCHLTD BPCL BRITANNIA BSE CAMS CANBK CDSL CGPOWER
CHOLAFIN CIPLA COALINDIA COFORGE COLPAL CONCOR CROMPTON CUMMINSIND CYIENT DABUR
DALBHARAT DELHIVERY DIVISLAB DIXON DLF DMART DRREDDY EICHERMOT ETERNAL EXIDEIND
FEDERALBNK FORTIS GAIL GLENMARK GMRAIRPORT GODREJCP GODREJPROP GRASIM HAL HAVELLS
HCLTECH HDFCAMC HDFCBANK HDFCLIFE HEROMOTOCO HFCL HINDALCO HINDPETRO HINDUNILVR
HINDZINC HUDCO ICICIBANK ICICIGI ICICIPRULI IDEA IDFCFIRSTB IEX IGL IIFL INDHOTEL
INDIANB INDIGO INDUSINDBK INDUSTOWER INFY INOXWIND IOC IRCTC IREDA IRFC ITC JINDALSTEL
JIOFIN JSWENERGY JSWSTEEL JUBLFOOD KALYANKJIL KAYNES KEI KFINTECH KOTAKBANK KPITTECH
LAURUSLABS LICHSGFIN LICI LODHA LT LTF LTIM LUPIN M&M MANAPPURAM MANKIND MARICO MARUTI
MAXHEALTH MAZDOCK MCX MFSL MOTHERSON MPHASIS MUTHOOTFIN NATIONALUM NAUKRI NBCC NCC
NESTLEIND NHPC NMDC NTPC NUVAMA NYKAA OBEROIRLTY OFSS OIL ONGC PAGEIND PATANJALI PAYTM
PERSISTENT PETRONET PFC PGEL PHOENIXLTD PIDILITIND PIIND PNB PNBHOUSING POLICYBZR
POLYCAB POWERGRID PPLPHARMA PRESTIGE RBLBANK RECLTD RELIANCE RVNL SAIL SAMMAANCAP
SBICARD SBILIFE SBIN SHREECEM SHRIRAMFIN SIEMENS SOLARINDS SONACOMS SRF SUNPHARMA
SUPREMEIND SUZLON SYNGENE TATACHEM TATACONSUM TATAELXSI TATAPOWER TATASTEEL TATATECH
TCS TECHM TIINDIA TITAGARH TITAN TMPV TORNTPHARM TORNTPOWER TRENT TVSMOTOR ULTRACEMCO
UNIONBANK UNITDSPR UNOMINDA UPL VBL VEDL VOLTAS WIPRO YESBANK ZYDUSLIFE
""".split())
# Lot sizes change periodically — verify on NSE and edit in the sidebar.
DEFAULT_LOT = {"NIFTY": 65, "BANKNIFTY": 30, "FINNIFTY": 60, "MIDCPNIFTY": 120}
SIM_SPOT = {"NIFTY": 26000, "BANKNIFTY": 59000, "FINNIFTY": 27500, "MIDCPNIFTY": 13500,
            "RELIANCE": 1550, "HDFCBANK": 1000, "ICICIBANK": 1400, "INFY": 1600,
            "TCS": 3200, "SBIN": 950, "AXISBANK": 1250}
WEIGHTS = {"buildup": 25, "bias": 20, "momentum": 15, "liquidity": 15, "delta": 15, "iv": 10}


# ───────────────────────── BLACK-SCHOLES ──────────────────────────
def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_price(S, K, T, sigma, kind, r=RISK_FREE):
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if kind == "CE" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "CE":
        return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


def bs_delta(S, K, T, sigma, kind, r=RISK_FREE):
    if T <= 0 or sigma <= 0:
        return (1.0 if S > K else 0.0) if kind == "CE" else (-1.0 if S < K else 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    return _ncdf(d1) if kind == "CE" else _ncdf(d1) - 1


def years_to_expiry(expiry_str, now):
    try:
        exp = dt.datetime.strptime(expiry_str, "%d-%b-%Y").replace(hour=15, minute=30, tzinfo=IST)
    except Exception:
        return 3 / 365
    return max((exp - now).total_seconds() / (365 * 24 * 3600), 1e-6)


# ─────────────────────────── MARKET CLOCK ─────────────────────────
def market_phase(now):
    """NSE equity-derivatives session (holidays not included)."""
    if now.weekday() >= 5:
        return "CLOSED"
    t = now.time()
    if t < dt.time(9, 0) or t >= dt.time(15, 30):
        return "CLOSED"
    if t < dt.time(9, 15):
        return "PRE-OPEN"
    if t < dt.time(9, 30):
        return "OPENING"
    if t < dt.time(15, 0):
        return "LIVE"
    if t < dt.time(15, 15):
        return "LATE"
    return "SQUARE-OFF"


# ─────────────────────────── NSE CLIENT ───────────────────────────
class NSEClient:
    BASE = "https://www.nseindia.com"
    HEADERS = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain",
    }

    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update(self.HEADERS)
        self._warm = 0.0

    def _warmup(self, force=False):
        if force or time.time() - self._warm > 240:      # refresh cookies every 4 min
            self.s.get(self.BASE + "/option-chain", timeout=10)
            self._warm = time.time()

    def _get(self, path, params):
        self._warmup()
        r = self.s.get(self.BASE + path, params=params, timeout=10)
        if r.status_code in (401, 403) or not r.text.lstrip().startswith("{"):
            self._warmup(force=True)
            r = self.s.get(self.BASE + path, params=params, timeout=10)
        r.raise_for_status()
        return r.json()

    def fno_symbols(self):
        """Official list of F&O underlyings: (indices, stocks)."""
        js = self._get("/api/underlying-information", {})
        data = js.get("data", js)
        idx = [d.get("symbol") for d in data.get("IndexList", []) if d.get("symbol")]
        stk = [d.get("symbol") for d in data.get("UnderlyingList", []) if d.get("symbol")]
        if not stk:                                    # alternate endpoint
            stk = [s for s in self._get("/api/master-quote", {}) if isinstance(s, str)]
        return sorted(set(idx)), sorted(set(stk))

    def option_chain(self, symbol, expiry=None, is_idx=None):
        if is_idx is None:
            is_idx = symbol in INDEX_SYMBOLS
        # 1) legacy endpoint
        try:
            js = self._get("/api/option-chain-indices" if is_idx else "/api/option-chain-equities",
                           {"symbol": symbol})
            if js.get("records", {}).get("data"):
                return js
        except Exception:
            pass
        # 2) newer v3 endpoint (needs an expiry)
        info = self._get("/api/option-chain-contract-info", {"symbol": symbol})
        exps = info.get("expiryDates", [])
        exp = expiry if expiry in exps else (exps[0] if exps else "")
        js = self._get("/api/option-chain-v3",
                       {"type": "Indices" if is_idx else "Equity", "symbol": symbol, "expiry": exp})
        rec = js.setdefault("records", {})
        rec.setdefault("expiryDates", exps)
        for d in rec.get("data", []):
            d.setdefault("expiryDate", exp)
        return js


def parse_nse(js, expiry):
    rec = js.get("records", {})
    exps = rec.get("expiryDates", [])
    exp = expiry if expiry in exps else (exps[0] if exps else "")
    spot = rec.get("underlyingValue") or 0
    rows = []
    for d in rec.get("data", []):
        if d.get("expiryDate", exp) != exp:
            continue
        for kind in ("CE", "PE"):
            o = d.get(kind)
            if not o:
                continue
            spot = spot or o.get("underlyingValue", 0)
            rows.append(dict(
                kind=kind, strike=float(d["strikePrice"]),
                ltp=float(o.get("lastPrice") or 0), pchg=float(o.get("pChange") or 0),
                oi=float(o.get("openInterest") or 0), oi_chg=float(o.get("changeinOpenInterest") or 0),
                volume=float(o.get("totalTradedVolume") or 0), iv=float(o.get("impliedVolatility") or 0),
                bid=float(o.get("bidprice") or o.get("buyPrice1") or 0),
                ask=float(o.get("askPrice") or o.get("sellPrice1") or 0)))
    return pd.DataFrame(rows), float(spot), exps, exp



# ───────────────────────── TRADING CALENDAR ───────────────────────
def next_trading_day(d):
    d += dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d


def prev_trading_day(d):
    d -= dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def add_trading_days(d, n):
    for _ in range(n):
        d = next_trading_day(d)
    return d


def session_date(now):
    """Today if the market can still trade today, else the next trading day."""
    d = now.date()
    if d.weekday() < 5 and now.time() < dt.time(15, 30):
        return d
    return next_trading_day(d)


def parse_expiry(exp):
    try:
        return dt.datetime.strptime(exp, "%d-%b-%Y").date()
    except Exception:
        return None


def fmt_exit(ex, now):
    if ex is None:
        return "—"
    if ex.date() == now.date():
        return f"Today {ex:%I:%M %p}"
    if ex.date() == next_trading_day(now.date()):
        return f"Next session ({ex:%a}) {ex:%I:%M %p}"
    return f"{ex:%a %d %b}, {ex:%I:%M %p}"


# ─────────────────────────── SIMULATOR ────────────────────────────
def _sim_expiries(now, weekly):
    """NIFTY: weekly Tuesdays. Others: last Tuesday of the month."""
    out, d = [], now.date()
    if weekly:
        while len(out) < 3:
            d += dt.timedelta(days=1)
            if d.weekday() == 1:
                out.append(d)
    else:
        y, m = d.year, d.month
        while len(out) < 3:
            last = (dt.date(y + m // 12, m % 12 + 1, 1) - dt.timedelta(days=1))
            while last.weekday() != 1:
                last -= dt.timedelta(days=1)
            if last >= d:
                out.append(last)
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return [x.strftime("%d-%b-%Y") for x in out]


def simulate_chain(state, symbol, expiry, now):
    """Random-walk spot + Black-Scholes pricing + evolving OI. State persists per symbol."""
    rng = np.random.default_rng()
    key = f"sim_{symbol}"
    spot0 = SIM_SPOT.get(symbol) or float(150 + zlib.crc32(symbol.encode()) % 4850)
    step = (100 if spot0 > 50000 else 50 if spot0 > 20000 else 25 if spot0 > 5000
            else 10 if spot0 > 1000 else 5)
    exps = _sim_expiries(now, weekly=(symbol == "NIFTY"))
    expiry = expiry if expiry in exps else exps[0]
    if key not in state:
        atm = round(spot0 / step) * step
        strikes = [atm + i * step for i in range(-20, 21)]
        state[key] = dict(spot=spot0, open_spot=spot0, drift=rng.normal(0, 0.00015), strikes=strikes,
                          base_iv=rng.uniform(0.11, 0.30),
                          oi={(k, s): float(rng.integers(20, 400) * 1000 * math.exp(-abs(s - atm) / (8 * step)))
                              for s in strikes for k in ("CE", "PE")},
                          vol={(k, s): 0.0 for s in strikes for k in ("CE", "PE")}, open_ltp={})
        state[key]["open_oi"] = dict(state[key]["oi"])
    s = state[key]
    if rng.random() < 0.02:                                   # occasional regime change
        s["drift"] = rng.normal(0, 0.00015)
    s["spot"] *= math.exp(s["drift"] + rng.normal(0, 0.0004))
    spot, T = s["spot"], years_to_expiry(expiry, now)
    up = s["spot"] > s["open_spot"]
    rows = []
    for strike in s["strikes"]:
        m = (strike - spot) / spot
        for kind in ("CE", "PE"):
            iv = s["base_iv"] + 0.6 * m * m + (0.01 if kind == "PE" else 0) + rng.normal(0, 0.002)
            ltp = max(0.05, round(bs_price(spot, strike, T, iv, kind), 2))
            s["open_ltp"].setdefault((kind, strike, expiry), ltp)
            favoured = (kind == "PE") == up          # writers add OI on the side price moves away from
            s["oi"][(kind, strike)] = max(0.0, s["oi"][(kind, strike)] +
                                          rng.normal(300 if favoured else -100, 800))
            s["vol"][(kind, strike)] += abs(rng.normal(0, 2000)) * math.exp(-abs(m) * 40)
            o_ltp = s["open_ltp"][(kind, strike, expiry)]
            spr = max(0.05, ltp * 0.004)
            rows.append(dict(kind=kind, strike=float(strike), ltp=ltp,
                             pchg=(ltp - o_ltp) / o_ltp * 100,
                             oi=s["oi"][(kind, strike)],
                             oi_chg=s["oi"][(kind, strike)] - s["open_oi"][(kind, strike)],
                             volume=s["vol"][(kind, strike)], iv=iv * 100,
                             bid=ltp - spr / 2, ask=ltp + spr / 2))
    return pd.DataFrame(rows), spot, exps, expiry


# ─────────────────────────── ANALYTICS ────────────────────────────
def _clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def market_context(df, spot, ref_spot):
    ce, pe = df[df.kind == "CE"], df[df.kind == "PE"]
    pcr = pe.oi.sum() / max(ce.oi.sum(), 1)
    strikes = np.array(sorted(df.strike.unique()))
    ce_oi = ce.groupby("strike").oi.sum().reindex(strikes, fill_value=0).values
    pe_oi = pe.groupby("strike").oi.sum().reindex(strikes, fill_value=0).values
    pain = [(np.clip(k - strikes, 0, None) * ce_oi).sum() + (np.clip(strikes - k, 0, None) * pe_oi).sum()
            for k in strikes]
    max_pain = float(strikes[int(np.argmin(pain))]) if len(strikes) else spot
    support = float(strikes[int(np.argmax(pe_oi))]) if len(strikes) else spot
    resistance = float(strikes[int(np.argmax(ce_oi))]) if len(strikes) else spot
    trend = (spot - ref_spot) / ref_spot if ref_spot else 0.0

    pcr_s = _clip((pcr - 1) / 0.4)                    # PCR > 1 → put writing → support
    mp_s = _clip((max_pain - spot) / (0.01 * spot))   # spot tends to gravitate to max pain
    tr_s = _clip(trend / 0.003)                       # short-term momentum of underlying
    bias = 0.45 * pcr_s + 0.25 * mp_s + 0.30 * tr_s
    label = "BULLISH" if bias > 0.2 else ("BEARISH" if bias < -0.2 else "SIDEWAYS")
    step = float(np.median(np.diff(strikes))) if len(strikes) > 1 else 50.0
    atm = float(strikes[np.argmin(abs(strikes - spot))]) if len(strikes) else spot
    return dict(pcr=float(pcr), max_pain=max_pain, support=support, resistance=resistance,
                trend=trend, bias=float(bias), bias_label=label, step=step, atm=atm)


def signal_for(score, phase, horizon):
    carry = horizon in ("🌙 BTST", "📅 Positional")
    if phase in ("CLOSED", "PRE-OPEN"):
        return "⏸ Plan for next session" if score >= 60 else "⚪ AVOID"
    if phase == "OPENING":
        return "⏳ WAIT till 9:30" if score >= 60 else "⚪ AVOID"
    if phase in ("LATE", "SQUARE-OFF"):
        if score >= 60 and carry:
            return "🌙 BUY to carry overnight"
        return "🔴 SQUARE OFF" if phase == "SQUARE-OFF" else "🟡 NO NEW INTRADAY ENTRY"
    if score >= 75:
        return "🟢 STRONG BUY"
    if score >= 60:
        return "🟢 BUY"
    if score >= 45:
        return "🟡 HOLD / WATCH"
    return "🔴 SELL / AVOID"


def holding_plan(score, ad, iv, med_iv, days, theta_pct, aligned, buildup, now, exp_date):
    """Decides how long a BUY can be held: intraday, BTST (overnight) or positional (2-3 sessions).
    Returns (horizon, exit_datetime, explanation)."""
    if score < 60:
        return "—", None, "Not a buy right now"
    base = session_date(now)
    same_day = []
    if days < 2:
        same_day.append("expiry within 2 days")
    if theta_pct > 6:
        same_day.append(f"time decay ≈{theta_pct:.0f}% of premium per day")
    if iv and med_iv and iv > 1.25 * med_iv:
        same_day.append("IV expensive – overnight IV-crush risk")
    if ad < 0.3:
        same_day.append("OTM – needs a quick move")
    if not aligned:
        same_day.append("against the broader market bias")
    if buildup < 0.5:
        same_day.append("no fresh long build-up to carry")
    if same_day:
        return ("⚡ Intraday", dt.datetime.combine(base, dt.time(15, 15), tzinfo=IST),
                "Sell the same day: " + ", ".join(same_day))

    cap = prev_trading_day(exp_date) if exp_date else None   # never carry into expiry day
    if days >= 6 and score >= 75 and iv <= 1.05 * med_iv and 0.4 <= ad <= 0.7 and theta_pct < 3:
        d = add_trading_days(base, 3)
        if cap:
            d = min(d, cap)
        if d > next_trading_day(base):
            n, c = 0, base
            while c < d:
                c, n = next_trading_day(c), n + 1
            return ("📅 Positional", dt.datetime.combine(d, dt.time(15, 0), tzinfo=IST),
                    f"Can hold up to {n} sessions: {days:.0f} days to expiry, low decay "
                    f"({theta_pct:.1f}%/day), fair IV, strong long build-up")
    d = next_trading_day(base)
    if cap and d > cap:
        return ("⚡ Intraday", dt.datetime.combine(base, dt.time(15, 15), tzinfo=IST),
                "Sell the same day: next session is expiry day")
    return ("🌙 BTST", dt.datetime.combine(d, dt.time(11, 0), tzinfo=IST),
            f"Buy today, sell next session by 11 AM: trend & build-up support an overnight hold "
            f"(decay {theta_pct:.1f}%/day)")


def score_options(df, spot, T, ctx, phase, now, exp, symbol=""):
    """Score every option 0-100 for an option BUYER; attach reasons, holding period and trade plan."""
    if df.empty:
        return pd.DataFrame()
    out = []
    days = T * 365
    exp_date = parse_expiry(exp)
    for kind in ("CE", "PE"):
        sub = df[(df.kind == kind) & (df.ltp > 0.5)].copy()
        sub = sub[abs(sub.strike - ctx["atm"]) <= 10 * ctx["step"]]
        if sub.empty:
            continue
        med_iv = sub.iv[sub.iv > 0].median() or 15
        vol_rank = sub.volume.rank(pct=True)
        for idx, r in sub.iterrows():
            reasons, pts = [], {}
            # 1) OI build-up
            if r.pchg > 0 and r.oi_chg > 0:
                pts["buildup"], why = 1.0, "Long build-up (price ↑ + OI ↑) – fresh buying"
            elif r.pchg > 0 and r.oi_chg <= 0:
                pts["buildup"], why = 0.7, "Short covering (price ↑, OI ↓) – writers exiting"
            elif r.pchg <= 0 and r.oi_chg <= 0:
                pts["buildup"], why = 0.25, "Long unwinding (price ↓, OI ↓)"
            else:
                pts["buildup"], why = 0.0, "Short build-up (price ↓ + OI ↑) – writers selling"
            reasons.append(why)
            # 2) Market bias
            b = ctx["bias"] if kind == "CE" else -ctx["bias"]
            pts["bias"] = (b + 1) / 2
            if b > 0.2:
                reasons.append(f"{ctx['bias_label']} bias favours {'calls' if kind == 'CE' else 'puts'} "
                               f"(PCR {ctx['pcr']:.2f})")
            elif b < -0.2:
                reasons.append(f"Against market bias ({ctx['bias_label']})")
            # 3) Momentum
            pts["momentum"] = (_clip(r.pchg / 20) + 1) / 2
            if r.pchg > 10:
                reasons.append(f"Premium momentum +{r.pchg:.1f}%")
            elif r.pchg < -10:
                reasons.append(f"Premium falling {r.pchg:.1f}%")
            # 4) Liquidity
            mid = (r.bid + r.ask) / 2 if r.bid > 0 and r.ask > 0 else r.ltp
            spread_pct = (r.ask - r.bid) / mid * 100 if r.bid > 0 and r.ask > 0 else 5
            pts["liquidity"] = 0.65 * vol_rank[idx] + 0.35 * _clip(1 - spread_pct / 3, 0, 1)
            if vol_rank[idx] > 0.8:
                reasons.append("Top-20% volume – easy entry/exit")
            if spread_pct > 2:
                reasons.append(f"Wide bid-ask spread {spread_pct:.1f}%")
            # 5) Delta sweet-spot
            sigma = (r.iv or med_iv) / 100
            delta = bs_delta(spot, r.strike, T, sigma, kind)
            ad = abs(delta)
            pts["delta"] = 1.0 if 0.35 <= ad <= 0.6 else _clip(1 - min(abs(ad - 0.35), abs(ad - 0.6)) / 0.3, 0, 1)
            if 0.35 <= ad <= 0.6:
                reasons.append(f"Δ {delta:+.2f}: ATM sweet-spot")
            elif ad < 0.2:
                reasons.append(f"Far OTM (Δ {delta:+.2f}) – low probability")
            # 6) IV value
            pts["iv"] = _clip(1 - (r.iv / med_iv - 0.8) / 0.6, 0, 1) if r.iv > 0 else 0.5
            if r.iv and r.iv < 0.9 * med_iv:
                reasons.append(f"IV {r.iv:.1f}% below chain median – cheaper")
            elif r.iv and r.iv > 1.2 * med_iv:
                reasons.append(f"IV {r.iv:.1f}% expensive")

            score = sum(WEIGHTS[k] * pts[k] for k in WEIGHTS)
            if days < 1 and ad < 0.3:
                score -= 10
                reasons.append("Expiry day + OTM: brutal decay (-10)")
            if kind == "CE" and r.strike > ctx["resistance"]:
                reasons.append(f"Above OI resistance {ctx['resistance']:.0f}")
            if kind == "PE" and r.strike < ctx["support"]:
                reasons.append(f"Below OI support {ctx['support']:.0f}")
            score = round(_clip(score, 0, 100), 1)

            # Time decay: model price today vs one day later
            p_now = bs_price(spot, r.strike, T, sigma, kind)
            p_tmr = bs_price(spot, r.strike, max(T - 1 / 365, 1e-6), sigma, kind)
            theta_pct = max(0.0, (p_now - p_tmr) / max(p_now, 0.05) * 100)

            horizon, exit_dt, hold_why = holding_plan(
                score, ad, r.iv, med_iv, days, theta_pct, b > -0.1, pts["buildup"], now, exp_date)

            # Trade plan: SL from 1-day expected underlying move × delta; R:R 1:2 (1:2.5 positional)
            exp_move = spot * sigma * math.sqrt(1 / 252)
            sl_pct = _clip(0.6 * ad * exp_move / max(r.ltp, 0.05), 0.15, 0.35)
            if horizon == "📅 Positional":
                sl_pct = min(0.4, sl_pct * 1.2)
            sl = r.ltp * (1 - sl_pct)
            target = r.ltp + (2.5 if horizon == "📅 Positional" else 2.0) * (r.ltp - sl)
            out.append(dict(symbol=symbol, kind=kind, strike=r.strike, contract=f"{symbol} {r.strike:g} {kind}",
                            ltp=r.ltp, pchg=r.pchg, oi=r.oi, oi_chg=r.oi_chg, volume=r.volume, iv=r.iv,
                            delta=delta, theta_pct=theta_pct, score=score,
                            signal=signal_for(score, phase, horizon), horizon=horizon,
                            exit_dt=exit_dt, exit_txt=fmt_exit(exit_dt, now), hold_why=hold_why,
                            entry=r.ltp, target=target, sl=sl, expiry=exp, reasons=" • ".join(reasons)))
    return pd.DataFrame(out)


def exit_signal(pos, ltp, score, phase, now):
    """Returns (action, reason) for an open paper position."""
    if ltp <= pos["sl"]:
        return "🔴 SELL", "Stop-loss hit – cut the loss"
    if ltp >= pos["target"]:
        return "🔴 SELL", "Target hit – book profit"
    if pos["horizon"] == "⚡ Intraday" and phase == "SQUARE-OFF":
        return "🔴 SELL", "Intraday trade – square off by 3:15 PM"
    if pos.get("exit_dt") and now >= pos["exit_dt"]:
        return "🔴 SELL", "Planned holding period is over"
    if score is not None and score < 45:
        return "🔴 SELL", f"Score weakened to {score:.0f} – setup broken"
    if ltp >= pos["entry"] + (pos["entry"] - pos["sl"]):
        pos["sl"] = max(pos["sl"], pos["entry"])        # trail SL to cost after 1R
        return "🟡 HOLD", f"1R achieved – SL trailed to cost; exit by {fmt_exit(pos.get('exit_dt'), now)}"
    return "🟢 HOLD", f"Setup intact – exit by {fmt_exit(pos.get('exit_dt'), now)}"


# ─────────────────────────── DATA FETCH ───────────────────────────
@st.cache_resource
def nse_client():
    return NSEClient()


@st.cache_data(ttl=6 * 3600, show_spinner="Loading F&O list from NSE…")
def _fno_universe_live():
    return nse_client().fno_symbols()


def fno_universe(source):
    """Returns (indices, stocks, note). Live mode pulls NSE's official list."""
    if source.startswith("NSE"):
        try:
            idx, stk = _fno_universe_live()
            if stk:
                return idx or INDEX_SYMBOLS, stk, f"{len(stk)} F&O stocks (live list from NSE)"
        except Exception:
            pass
        return INDEX_SYMBOLS, STOCK_SYMBOLS, f"{len(STOCK_SYMBOLS)} F&O stocks (built-in list; NSE list unavailable)"
    return INDEX_SYMBOLS, STOCK_SYMBOLS, f"{len(STOCK_SYMBOLS)} F&O stocks (built-in list)"


@st.cache_data(max_entries=50, show_spinner=False)
def _fetch_nse_cached(symbol, expiry, is_idx, bucket):
    return nse_client().option_chain(symbol, expiry, is_idx)


def fetch_chain(source, symbol, expiry, fetch_every, now, is_idx=None):
    if source.startswith("Demo"):
        return simulate_chain(st.session_state, symbol, expiry, now)
    js = _fetch_nse_cached(symbol, expiry, is_idx, int(time.time() // fetch_every))
    return parse_nse(js, expiry)


def analyse_symbol(source, sym, is_idx, expiry, fetch_every, now):
    """Fetch + score one underlying and store the result in the scanner cache."""
    ss = st.session_state
    df, spot, exps, exp = fetch_chain(source, sym, expiry, fetch_every, now, is_idx)
    if df.empty or not spot:
        return None
    phase = "LIVE" if source.startswith("Demo") else market_phase(now)
    hist = ss.spot_hist.setdefault(sym, [])
    hist.append((time.time(), spot))
    hist[:] = [h for h in hist if time.time() - h[0] <= 300]      # keep 5 minutes
    ref = hist[0][1] if len(hist) > 1 else spot
    ctx = market_context(df, spot, ref)
    T = years_to_expiry(exp, now)
    scored = score_options(df, spot, T, ctx, phase, now, exp, sym)
    ss.scan[sym] = dict(t=time.time(), spot=spot, ctx=ctx, scored=scored, exp=exp,
                        chain=df[["kind", "strike", "ltp"]].copy())
    return dict(df=df, spot=spot, exps=exps, exp=exp, ctx=ctx, scored=scored, T=T, phase=phase)


def scan_step(source, universe, idx_set, fetch_every, now):
    """Scan a batch of underlyings each refresh. Demo: 12 per refresh. Live: 1 per fetch interval
    (NSE blocks rapid polling), so a full sweep of all F&O names takes a few minutes."""
    ss = st.session_state
    if not universe:
        return
    if source.startswith("Demo"):
        batch = min(12, len(universe))
    else:
        if time.time() - ss.last_live_scan < fetch_every:
            return
        ss.last_live_scan, batch = time.time(), 1
    for _ in range(batch):
        sym = universe[ss.scan_ptr % len(universe)]
        ss.scan_ptr += 1
        try:
            analyse_symbol(source, sym, sym in idx_set, "", fetch_every, now)
        except Exception as e:
            ss.scan_errors[sym] = str(e)[:120]


def market_board(universe, kind, per_sym, only_buy):
    ss = st.session_state
    frames = []
    for sym in universe:
        c = ss.scan.get(sym)
        if not c or c["scored"] is None or c["scored"].empty:
            continue
        t = c["scored"][c["scored"].kind == kind].nlargest(per_sym, "score").copy()
        t["age"] = time.time() - c["t"]
        frames.append(t)
    if not frames:
        return pd.DataFrame()
    b = pd.concat(frames, ignore_index=True)
    if only_buy:
        b = b[b.score >= 60]
    return b.nlargest(10, "score")


# ───────────────────────────── UI ─────────────────────────────────
TABLE_CFG = {
    "rank": st.column_config.NumberColumn("#", width="small"),
    "contract": st.column_config.TextColumn("Option"),
    "strike": st.column_config.NumberColumn("Strike", format="%.0f"),
    "ltp": st.column_config.NumberColumn("LTP ₹", format="%.2f"),
    "pchg": st.column_config.NumberColumn("Chg %", format="%+.1f"),
    "oi_chg": st.column_config.NumberColumn("OI Chg", format="%.0f"),
    "iv": st.column_config.NumberColumn("IV %", format="%.1f"),
    "delta": st.column_config.NumberColumn("Δ", format="%+.2f"),
    "theta_pct": st.column_config.NumberColumn("Decay/day %", format="%.1f"),
    "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
    "signal": st.column_config.TextColumn("Signal"),
    "horizon": st.column_config.TextColumn("Hold type"),
    "exit_txt": st.column_config.TextColumn("Sell by"),
    "entry": st.column_config.NumberColumn("Buy @", format="%.2f"),
    "target": st.column_config.NumberColumn("Target", format="%.2f"),
    "sl": st.column_config.NumberColumn("Stop-loss", format="%.2f"),
    "expiry": st.column_config.TextColumn("Expiry"),
    "hold_why": st.column_config.TextColumn("Why this holding period", width="large"),
    "reasons": st.column_config.TextColumn("Why buy", width="large"),
    "age": st.column_config.NumberColumn("Updated (s ago)", format="%.0f"),
}

BOARD_COLS = ["contract", "ltp", "score", "signal", "horizon", "exit_txt", "entry", "target", "sl",
              "theta_pct", "delta", "iv", "expiry", "hold_why", "reasons", "age"]
DEEP_COLS = ["strike", "ltp", "pchg", "oi_chg", "iv", "delta", "theta_pct", "score", "signal", "horizon",
             "exit_txt", "entry", "target", "sl", "hold_why", "reasons"]



# ─────────────────────── SAVED PAPER TRADES ───────────────────────
# Saved to disk so trades survive an iPhone Safari reload or switching devices.
POS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_positions.json")


def _to_dt(x):
    if x is None:
        return None
    if isinstance(x, str):
        try:
            return dt.datetime.fromisoformat(x)
        except ValueError:
            return None
    if pd.isna(x):                      # also catches pandas NaT
        return None
    return pd.Timestamp(x).to_pydatetime()


def load_positions():
    try:
        with open(POS_FILE) as fh:
            raw = json.load(fh)
        for p in raw:
            p["exit_dt"] = _to_dt(p.get("exit_dt"))
        return raw
    except Exception:
        return []


def save_positions(positions):
    out = []
    for p in positions:
        q = {k: (v.item() if isinstance(v, (np.floating, np.integer)) else v) for k, v in p.items()}
        q["exit_dt"] = p["exit_dt"].isoformat() if p.get("exit_dt") else None
        out.append(q)
    s = json.dumps(out)
    if st.session_state.get("_pos_saved") != s:
        try:
            with open(POS_FILE, "w") as fh:
                fh.write(s)
            st.session_state["_pos_saved"] = s
        except Exception:
            pass


# ───────────────────────── PHONE ALERTS ───────────────────────────
def get_secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


@st.cache_resource
def sent_alerts():
    """Shared across browser sessions, so a phone + laptop open together don't double-alert."""
    return set()


def send_telegram(token, chat_id, text):
    if not token or not chat_id:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat_id, "text": text}, timeout=5)
    except Exception:
        pass


def alert_once(key, text, cfg):
    sent = sent_alerts()
    if key in sent:
        return
    sent.add(key)
    st.toast(text)
    if cfg["telegram"]:
        send_telegram(cfg["token"], cfg["chat"], ("[DEMO] " if cfg["demo"] else "") + text)


# ─────────────────────────── UI HELPERS ───────────────────────────
def table(df, cols):
    show = df[[c for c in cols if c in df.columns]].copy()
    show.insert(0, "rank", range(1, len(show) + 1))
    st.dataframe(show, column_config=TABLE_CFG, hide_index=True, use_container_width=True)


def pick_card(r, detail=False):
    with st.container(border=True):
        st.markdown(f"**{r.contract}** · ₹{r.ltp:,.2f}  \nScore **{r.score:.0f}** · {r.signal}")
        st.markdown(f"{r.horizon} → sell by **{r.exit_txt}**  \n🎯 Target ₹{r.target:,.2f} · "
                    f"🛑 Stop-loss ₹{r.sl:,.2f}")
        if detail:
            st.caption(f"Why buy: {r.reasons}")
            st.caption(f"Holding: {r.hold_why}")


def card_list(df, detail=True):
    if df.empty:
        st.info("Nothing meets the BUY threshold yet. Turn off “Show only BUY-rated” in settings to see "
                "the best available.")
        return
    for r in df.itertuples():
        pick_card(r, detail)


def board_section(df, title, mobile):
    if not mobile:
        st.subheader(title)
    if df.empty:
        card_list(df)
        return
    if mobile:
        card_list(df)
    else:
        cols = st.columns(3)
        for c, r in zip(cols, df.head(3).itertuples()):
            with c:
                pick_card(r)
        table(df, BOARD_COLS)


def refresh_position_symbols(source, idx_set, fetch_every, now):
    """Keep prices of open paper trades fresh, whatever the scanner is doing."""
    ss = st.session_state
    stale_after = 0 if source.startswith("Demo") else max(10, fetch_every * 2)
    done = set()
    for p in ss.positions:
        if not p["open"] or p["symbol"] in done:
            continue
        done.add(p["symbol"])
        c = ss.scan.get(p["symbol"])
        if c and c.get("exp") == p.get("expiry") and time.time() - c["t"] < stale_after:
            continue
        try:
            analyse_symbol(source, p["symbol"], p["symbol"] in idx_set, p.get("expiry", ""), fetch_every, now)
        except Exception:
            pass


def main():
    st.set_page_config(page_title="F&O Signal Desk", page_icon="📈", layout="wide")
    st.markdown("""<style>
        .block-container{padding-top:1rem;padding-left:0.8rem;padding-right:0.8rem}
        div[data-testid="stMetricValue"]{font-size:1.25rem}
        @media (max-width: 640px){ h1{font-size:1.5rem !important} }
        </style>""", unsafe_allow_html=True)
    ss = st.session_state
    for k, v in dict(spot_hist={}, scan={}, scan_ptr=0, last_live_scan=0.0, scan_errors={}).items():
        ss.setdefault(k, v)
    if "positions" not in ss:
        ss.positions = load_positions()

    with st.sidebar:
        st.header("⚙️ Settings")
        mobile = st.toggle("📱 Mobile layout", value=st.query_params.get("view", "") == "mobile",
                           help="Tip: bookmark this page with ?view=mobile at the end of the address.")
        source = st.radio("Data source", ["Demo (simulated)", "NSE live"], index=0)
        indices, stocks, uni_note = fno_universe(source)
        idx_set = set(indices)

        st.subheader("Market scanner")
        scope = st.selectbox("Scan", ["All F&O (indices + stocks)", "Indices only", "Stocks only",
                                      "My watchlist"])
        if scope == "My watchlist":
            universe = st.multiselect("Watchlist", indices + stocks, default=indices[:2] + stocks[:8])
        else:
            universe = {"Indices only": indices, "Stocks only": stocks}.get(scope, indices + stocks)
        st.caption(uni_note)
        only_buy = st.toggle("Show only BUY-rated options", value=True)
        per_sym = st.slider("Max picks per underlying", 1, 3, 2)

        st.subheader("Deep dive")
        segment = st.radio("Segment", ["Indices", "Stocks"], horizontal=True)
        symbol = st.selectbox("Underlying", indices if segment == "Indices" else stocks,
                              help="Type to search, e.g. TATA, HDFC, ADANI")
        expiry = st.text_input("Expiry (DD-Mon-YYYY, blank = nearest)", "")

        st.subheader("Trading")
        lot = st.number_input("Lot size for deep-dive symbol (check NSE)", 1, 100000,
                              DEFAULT_LOT.get(symbol, 500))
        refresh = st.slider("Dashboard refresh (sec)", 1, 10, 1,
                            help="On mobile data, 2-3 s saves battery and data.")
        fetch_every = st.slider("NSE fetch interval (sec)", 2, 30, 3,
                                help="NSE blocks rapid polling. The screen still refreshes every second.")

        st.subheader("📲 Phone alerts (Telegram)")
        tg_token = st.text_input("Bot token", get_secret("TELEGRAM_BOT_TOKEN"), type="password")
        tg_chat = st.text_input("Chat ID", get_secret("TELEGRAM_CHAT_ID"))
        tg_on = st.toggle("Send Telegram alerts", value=bool(tg_token and tg_chat))
        buy_alerts = st.toggle("Alert on new STRONG BUY picks", value=True)
        if st.button("Send test alert"):
            send_telegram(tg_token, tg_chat, "✅ F&O Signal Desk: alerts are working.")
        alert_cfg = dict(telegram=tg_on, token=tg_token, chat=tg_chat, demo=source.startswith("Demo"))

        if st.button("Clear paper trades"):
            ss.positions = []
            save_positions(ss.positions)

    st.title("📈 F&O Signal Desk")
    if not mobile:
        st.caption("Strongest calls and puts across indices and F&O stocks, with when to buy, when to sell, "
                   "and how long to hold.")
    st.warning("Educational tool, not SEBI-registered advice. Always trade with a stop-loss.", icon="⚠️")

    @st.fragment(run_every=refresh)
    def live_panel():
        now = dt.datetime.now(IST)
        phase = "LIVE" if source.startswith("Demo") else market_phase(now)
        scan_step(source, universe, idx_set, fetch_every, now)
        refresh_position_symbols(source, idx_set, fetch_every, now)
        try:
            deep = analyse_symbol(source, symbol, segment == "Indices", expiry.strip(), fetch_every, now)
        except Exception as e:
            deep = None
            st.error(f"Could not load {symbol}: {e}. NSE may be blocking requests — raise the fetch "
                     "interval or switch to Demo.")

        scanned = sum(1 for s in universe if s in ss.scan)
        bull = sum(1 for s in universe if s in ss.scan and ss.scan[s]["ctx"]["bias_label"] == "BULLISH")
        bear = sum(1 for s in universe if s in ss.scan and ss.scan[s]["ctx"]["bias_label"] == "BEARISH")
        if mobile:
            st.markdown(f"**{phase}** · {now:%H:%M:%S} IST  \nScanned {scanned}/{len(universe)} · "
                        f"🟢 {bull} bullish · 🔴 {bear} bearish")
        else:
            m = st.columns(5)
            m[0].metric("Session", phase)
            m[1].metric("Scanned", f"{scanned}/{len(universe)}")
            m[2].metric("Bullish underlyings", bull)
            m[3].metric("Bearish underlyings", bear)
            m[4].metric("Time (IST)", f"{now:%H:%M:%S}")

        calls = market_board(universe, "CE", per_sym, only_buy)
        puts = market_board(universe, "PE", per_sym, only_buy)

        # New STRONG BUY alerts (top 3 each side)
        if buy_alerts and phase in ("LIVE", "LATE"):
            for b in (calls.head(3), puts.head(3)):
                for r in b.itertuples():
                    if r.score >= 75 and "BUY" in r.signal:
                        alert_once(f"buy|{r.contract}|{r.horizon}|{now:%Y%m%d}",
                                   f"🟢 {r.signal[2:]}: {r.contract} @ ₹{r.ltp:,.2f}\n"
                                   f"Score {r.score:.0f} · {r.horizon} – sell by {r.exit_txt}\n"
                                   f"Target ₹{r.target:,.2f} · SL ₹{r.sl:,.2f}", alert_cfg)

        open_n = sum(1 for p in ss.positions if p["open"])
        labels = (["🏆 Buys", f"🔍 {symbol}", f"💼 Trades ({open_n})", "📊 OI"] if mobile else
                  ["🏆 Best buys now", f"🔍 {symbol} deep dive", f"💼 Paper trades ({open_n})", "📊 OI map"])
        t0, t1, t2, t3 = st.tabs(labels)

        with t0:
            if scanned < len(universe):
                st.progress(scanned / max(len(universe), 1),
                            text=f"Scanning… {scanned}/{len(universe)}"
                                 + ("" if source.startswith("Demo") else f" (one every {fetch_every}s)"))
            if mobile:
                side = st.radio("Side", ["🟢 Calls", "🔴 Puts"], horizontal=True, key="m_side",
                                label_visibility="collapsed")
                board_section(calls if side == "🟢 Calls" else puts, "", True)
            else:
                board_section(calls, "🟢 Strongest calls to buy", False)
                board_section(puts, "🔴 Strongest puts to buy", False)

        with t1:
            if deep:
                ctx, spot = deep["ctx"], deep["spot"]
                if mobile:
                    st.markdown(f"**{symbol} {spot:,.2f}** ({ctx['trend'] * 100:+.2f}% 5m) · "
                                f"{ctx['bias_label']}  \nPCR {ctx['pcr']:.2f} · Max pain {ctx['max_pain']:,.0f}  \n"
                                f"Support {ctx['support']:,.0f} · Resistance {ctx['resistance']:,.0f}")
                else:
                    c = st.columns(6)
                    c[0].metric(symbol, f"{spot:,.2f}", f"{ctx['trend'] * 100:+.2f}% (5m)")
                    c[1].metric("PCR", f"{ctx['pcr']:.2f}")
                    c[2].metric("Max pain", f"{ctx['max_pain']:,.0f}")
                    c[3].metric("Support (PE OI)", f"{ctx['support']:,.0f}")
                    c[4].metric("Resistance (CE OI)", f"{ctx['resistance']:,.0f}")
                    c[5].metric("Bias", ctx["bias_label"], f"{ctx['bias']:+.2f}")
                st.caption(f"Expiry {deep['exp']} · {deep['T'] * 365:.1f} days left · {source}")
                sc = deep["scored"]
                if not sc.empty:
                    if mobile:
                        side = st.radio("Side", ["🟢 Calls", "🔴 Puts"], horizontal=True, key="m_side_deep",
                                        label_visibility="collapsed")
                        k = "CE" if side == "🟢 Calls" else "PE"
                        card_list(sc[sc.kind == k].nlargest(5, "score"))
                    else:
                        st.markdown("**Top 10 calls**")
                        table(sc[sc.kind == "CE"].nlargest(10, "score"), DEEP_COLS)
                        st.markdown("**Top 10 puts**")
                        table(sc[sc.kind == "PE"].nlargest(10, "score"), DEEP_COLS)

        with t2:
            pool = [calls, puts]
            if deep and not deep["scored"].empty:
                pool.append(deep["scored"].nlargest(6, "score"))
            pool = [p for p in pool if not p.empty]
            if pool:
                picks = pd.concat(pool, ignore_index=True).drop_duplicates("contract")
                labels = [f"{r.contract} @ {r.ltp:.2f} · {r.horizon} · {r.score:.0f}" for r in picks.itertuples()]
                choice = st.selectbox("Pick an option to paper-trade", labels, key="pick")
                cc = st.columns(2)
                lots = cc[0].number_input("Lots", 1, 100, 1, key="lots")
                cc[1].write("")
                if cc[1].button("Buy (paper)", use_container_width=True) and choice in labels:
                    r = picks.iloc[labels.index(choice)]
                    q = lot if r.symbol == symbol else DEFAULT_LOT.get(r.symbol, 1)
                    ss.positions.append(dict(symbol=r.symbol, strike=float(r.strike), kind=r.kind,
                                             expiry=r.expiry, entry=float(r.ltp), last=float(r.ltp),
                                             sl=float(r.sl), target=float(r.target), qty=int(lots * q),
                                             horizon=r.horizon, exit_dt=_to_dt(r.exit_dt),
                                             bought=now.strftime("%d %b %H:%M"), open=True))
            rows = []
            for i, p in enumerate(ss.positions):
                if not p["open"]:
                    continue
                c = ss.scan.get(p["symbol"])
                ltp, sc_ = p.get("last", p["entry"]), None
                if c and c.get("exp") == p.get("expiry"):
                    m_ = c["chain"][(c["chain"].kind == p["kind"]) & (c["chain"].strike == p["strike"])]
                    if not m_.empty:
                        ltp = float(m_.ltp.iloc[0])
                        p["last"] = ltp
                    s_ = c["scored"]
                    if not s_.empty:
                        s_ = s_[(s_.kind == p["kind"]) & (s_.strike == p["strike"])]
                        sc_ = float(s_.score.iloc[0]) if not s_.empty else None
                act, why = exit_signal(p, ltp, sc_, phase, now)
                name = f"{p['symbol']} {p['strike']:g} {p['kind']}"
                pnl = (ltp - p["entry"]) * p["qty"]
                if act.endswith("SELL"):
                    alert_once(f"sell|{i}|{p['bought']}|{why[:25]}",
                               f"🔴 SELL {name} @ ₹{ltp:,.2f}\n{why}\nP&L ₹{pnl:,.0f}", alert_cfg)
                rows.append(dict(id=i, option=name, hold=p["horizon"], bought=p["bought"], qty=p["qty"],
                                 entry=p["entry"], ltp=ltp, sl=p["sl"], target=p["target"], pnl=pnl,
                                 score=sc_, action=act, reason=why))
            save_positions(ss.positions)

            if rows:
                pdf = pd.DataFrame(rows)
                st.metric("Open P&L", f"₹{pdf.pnl.sum():,.0f}")
                if mobile:
                    for r in pdf.itertuples():
                        with st.container(border=True):
                            st.markdown(f"**{r.option}** · {r.hold}  \n{r.action} — {r.reason}")
                            st.markdown(f"LTP ₹{r.ltp:,.2f} (bought ₹{r.entry:,.2f}) · "
                                        f"**P&L {'+' if r.pnl >= 0 else ''}₹{r.pnl:,.0f}**")
                            st.caption(f"🎯 ₹{r.target:,.2f} · 🛑 ₹{r.sl:,.2f} · qty {r.qty} · {r.bought}")
                            if st.button("Sell (paper)", key=f"sell_{r.id}", use_container_width=True):
                                ss.positions[r.id]["open"] = False
                                save_positions(ss.positions)
                else:
                    st.dataframe(pdf.drop(columns="id"), hide_index=True, use_container_width=True,
                                 column_config={"pnl": st.column_config.NumberColumn("P&L ₹", format="%.0f"),
                                                "score": st.column_config.ProgressColumn(
                                                    "Score", min_value=0, max_value=100, format="%.0f")})
                    close = st.selectbox("Close position", pdf.option.tolist(), key="close_pick")
                    if st.button("Sell (paper)"):
                        ss.positions[int(pdf[pdf.option == close].id.iloc[0])]["open"] = False
                        save_positions(ss.positions)
            else:
                st.info("No open paper trades. Pick an option above to track its sell signals.")

        with t3:
            if deep:
                df, ctx, spot = deep["df"], deep["ctx"], deep["spot"]
                near = df[abs(df.strike - ctx["atm"]) <= (8 if mobile else 12) * ctx["step"]]
                fig = go.Figure()
                for kind, colr in (("CE", "#e5484d"), ("PE", "#30a46c")):
                    d = near[near.kind == kind]
                    fig.add_bar(x=d.strike, y=d.oi, name=f"{kind} OI", marker_color=colr, opacity=0.85)
                    fig.add_bar(x=d.strike, y=d.oi_chg, name=f"{kind} OI chg", marker_color=colr, opacity=0.35)
                fig.add_vline(x=spot, line_dash="dash", annotation_text=f"Spot {spot:,.0f}")
                fig.add_vline(x=ctx["max_pain"], line_dash="dot", line_color="gray", annotation_text="Max pain")
                fig.update_layout(barmode="group", height=340 if mobile else 420,
                                  margin=dict(l=5, r=5, t=30, b=5), legend=dict(orientation="h"),
                                  title=f"{symbol} open interest")
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    live_panel()

    with st.expander("How scoring and holding periods work"):
        st.markdown("""
**Score (0-100)** – OI build-up 25 · market bias (PCR, max pain, 5-min trend) 20 · premium momentum 15 ·
liquidity 15 · delta sweet-spot 15 · IV value 10. Expiry-day OTM options lose 10 points.
≥75 Strong Buy · 60-75 Buy · 45-60 Hold · below 45 Sell/Avoid.

**Holding period (only for BUY-rated options)**
- ⚡ **Intraday** – sell the same day by 3:15 PM. Chosen when expiry is within 2 days, time decay is above
  6% of premium per day, IV is expensive, the option is OTM, it goes against the market bias, or there is
  no fresh long build-up.
- 🌙 **BTST** – buy today, sell next session by 11 AM.
- 📅 **Positional** – hold up to 3 sessions, always exiting the day before expiry. Needs score ≥75, at
  least 6 days to expiry, decay under 3%/day, fair IV and delta 0.40-0.70.

**Sell triggers** – stop-loss hit, target hit, planned exit time reached, score below 45, or 3:15 PM for
intraday trades. After a 1R gain the stop-loss trails to cost.

**Alerts** – a pop-up on screen, plus a Telegram message if set up: new STRONG BUY in the top 3 calls or
puts, and every SELL signal on your paper trades.
""")


if __name__ == "__main__":
    main()

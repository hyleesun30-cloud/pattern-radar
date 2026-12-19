Python
import json
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import yfinance as yf

# GitHub Actions 차단 방지용: 초반에는 상위 100종목 내외로 테스트 후 확장 권장
KR_TOP_N = 100
REQUEST_DELAY = 0.25
ZIGZAG_PCT = 0.04  # 4% 이상 방향 전환 시 피벗으로 인정

# 한국 KRX 목록 조회 실패 시 사용할 예비 목록
KR_FALLBACK = [
    ("005930", "삼성전자"),
    ("000660", "SK하이닉스"),
    ("011790", "SKC"),
    ("034020", "두산에너빌리티"),
    ("074600", "원익QnC"),
    ("403870", "HPSP"),
]

# 미국 스캔 대상 예시 (필요한 티커 자유롭게 추가)
US_TICKERS = [
    ("NVDA", "Nvidia"),
    ("MU", "Micron"),
    ("AAPL", "Apple"),
    ("MSFT", "Microsoft"),
    ("PLTR", "Palantir"),
    ("AMD", "AMD"),
    ("AVGO", "Broadcom"),
    ("META", "Meta"),
    ("AMZN", "Amazon"),
    ("TSLA", "Tesla"),
]


def get_kr_universe(limit: int = KR_TOP_N):
    try:
        krx = fdr.StockListing("KRX")
        if "Marcap" in krx.columns:
            krx = krx.sort_values("Marcap", ascending=False)
        # 보통주/일반 종목 위주 필터(ETF 등 제외 시 Market 컬럼 활용 가능)
        if "Code" in krx.columns and "Name" in krx.columns:
            sub = krx.dropna(subset=["Code", "Name"]).head(limit)
            return [(str(r["Code"]).zfill(6), str(r["Name"])) for _, r in sub.iterrows()]
    except Exception as e:
        print(f"[WARN] KRX 목록 조회 실패, 예비 목록 사용: {e}")
    return KR_FALLBACK


def fetch_kr_ohlcv(code: str, start_date: str) -> pd.DataFrame:
    df = fdr.DataReader(code, start_date)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index)
    return df


def fetch_us_ohlcv(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="1y", interval="1d", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index)
    return df


def find_pivots(highs, lows, dates, threshold=ZIGZAG_PCT):
    pivots = []
    mode = None
    hi_idx = lo_idx = 0
    hi_val = highs[0]
    lo_val = lows[0]

    for i in range(1, len(highs)):
        h, l = highs[i], lows[i]
        if mode is None:
            if h >= hi_val:
                hi_val, hi_idx = h, i
            if l <= lo_val:
                lo_val, lo_idx = l, i
            if h >= lo_val * (1 + threshold) and lo_idx < i:
                pivots.append({"type": "low", "idx": lo_idx, "date": dates[lo_idx], "price": float(lo_val)})
                mode = "high"
                hi_val, hi_idx = h, i
            elif l <= hi_val * (1 - threshold) and hi_idx < i:
                pivots.append({"type": "high", "idx": hi_idx, "date": dates[hi_idx], "price": float(hi_val)})
                mode = "low"
                lo_val, lo_idx = l, i
        elif mode == "high":
            if h >= hi_val:
                hi_val, hi_idx = h, i
            elif l <= hi_val * (1 - threshold):
                pivots.append({"type": "high", "idx": hi_idx, "date": dates[hi_idx], "price": float(hi_val)})
                mode = "low"
                lo_val, lo_idx = l, i
        else:
            if l <= lo_val:
                lo_val, lo_idx = l, i
            elif h >= lo_val * (1 + threshold):
                pivots.append({"type": "low", "idx": lo_idx, "date": dates[lo_idx], "price": float(lo_val)})
                mode = "high"
                hi_val, hi_idx = h, i

    # 진행 중인 마지막 변곡점도 포함
    if mode == "high":
        pivots.append({"type": "high", "idx": hi_idx, "date": dates[hi_idx], "price": float(hi_val)})
    elif mode == "low":
        pivots.append({"type": "low", "idx": lo_idx, "date": dates[lo_idx], "price": float(lo_val)})
    return pivots


def calc_vol_ratio(volumes) -> float:
    if len(volumes) < 21:
        return 1.0
    avg20 = float(np.mean(volumes[-21:-1]))
    return round(float(volumes[-1]) / avg20, 2) if avg20 > 0 else 1.0


def detect_double_bottom(pivots, close_now, vol_ratio):
    candidates = []
    if len(pivots) >= 3:
        candidates.append(pivots[-3:])
    if len(pivots) >= 4:
        candidates.append(pivots[-4:-1])

    for win in candidates:
        if [p["type"] for p in win] != ["low", "high", "low"]:
            continue
        p1, neck_p, p2 = win
        l1, neck, l2 = p1["price"], neck_p["price"], p2["price"]

        if neck_p["idx"] - p1["idx"] < 5 or p2["idx"] - neck_p["idx"] < 5:
            continue
        diff = abs(l1 - l2) / min(l1, l2)
        rebound = (neck - max(l1, l2)) / max(l1, l2)
        if diff > 0.05 or rebound < 0.07:
            continue
        if close_now < min(l1, l2) * 0.97:
            continue

        if close_now >= neck:
            status = "breakout"
        elif close_now >= neck * 0.96:
            status = "near_neckline"
        else:
            status = "forming"

        sym_score = max(0, (1 - diff / 0.05)) * 35
        status_score = 35 if status == "breakout" else (25 if status == "near_neckline" else 15)
        vol_score = min(30, max(0, (vol_ratio - 0.8) * 20))
        score = int(round(min(100, sym_score + status_score + vol_score)))

        height = neck - min(l1, l2)
        return {
            "pattern": "쌍바닥",
            "status": status,
            "score": score,
            "neckline": round(neck, 2),
            "target": round(neck + height, 2),
            "stop": round(min(l1, l2) * 0.98, 2),
            "start_idx": p1["idx"],
            "pivots": [{"label": lb, "date": p["date"], "price": round(p["price"], 2)}
                       for lb, p in zip(["L1", "Neck", "L2"], win)],
        }
    return None


def detect_inv_hs(pivots, close_now, n_bars, vol_ratio):
    candidates = []
    if len(pivots) >= 5:
        candidates.append(pivots[-5:])
    if len(pivots) >= 6:
        candidates.append(pivots[-6:-1])

    for win in candidates:
        if [p["type"] for p in win] != ["low", "high", "low", "high", "low"]:
            continue
        ls_p, h1_p, hd_p, h2_p, rs_p = win
        ls, h1, hd, h2, rs = ls_p["price"], h1_p["price"], hd_p["price"], h2_p["price"], rs_p["price"]

        if hd >= ls * 0.96 or hd >= rs * 0.96:
            continue
        shoulder_diff = abs(ls - rs) / min(ls, rs)
        if shoulder_diff > 0.08:
            continue
        if abs(h2 - h1) / min(h1, h2) > 0.15:
            continue
        if h2_p["idx"] <= h1_p["idx"] or close_now < rs * 0.97:
            continue

        slope = (h2 - h1) / (h2_p["idx"] - h1_p["idx"])
        neck_now = h2 + slope * ((n_bars - 1) - h2_p["idx"])
        if neck_now <= max(ls, rs):
            continue

        if close_now >= neck_now:
            status = "breakout"
        elif close_now >= neck_now * 0.96:
            status = "near_neckline"
        else:
            status = "forming"

        sym_score = max(0, (1 - shoulder_diff / 0.08)) * 35
        status_score = 35 if status == "breakout" else (25 if status == "near_neckline" else 15)
        vol_score = min(30, max(0, (vol_ratio - 0.8) * 20))
        score = int(round(min(100, sym_score + status_score + vol_score)))

        neck_at_head = h1 + slope * (hd_p["idx"] - h1_p["idx"])
        height = max(0, neck_at_head - hd)
        return {
            "pattern": "역헤드앤숄더",
            "status": status,
            "score": score,
            "neckline": round(neck_now, 2),
            "target": round(neck_now + height, 2),
            "stop": round(rs * 0.98, 2),
            "start_idx": ls_p["idx"],
            "pivots": [{"label": lb, "date": p["date"], "price": round(p["price"], 2)}
                       for lb, p in zip(["LS", "H1", "Head", "H2", "RS"], win)],
        }
    return None


def analyze_stock(df: pd.DataFrame, ticker: str, name: str, market: str):
    if len(df) < 60:
        return None
    dates = [d.strftime("%Y-%m-%d") for d in df.index]
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    volumes = df["Volume"].to_numpy(dtype=float)

    pivots = find_pivots(highs, lows, dates)
    close_now = float(closes[-1])
    vol_ratio = calc_vol_ratio(volumes)

    # 역헤드앤숄더 우선 체크 후 없으면 쌍바닥 체크
    match = detect_inv_hs(pivots, close_now, len(df), vol_ratio)
    if match is None:
        match = detect_double_bottom(pivots, close_now, vol_ratio)
    if match is None:
        return None

    # JSON 용량 최적화를 위해 패턴 시작점 ~ 최근 약 120봉만 포함
    slice_start = max(0, min(len(df) - 100, match["start_idx"] - 10))
    sub = df.iloc[slice_start:]
    candles = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "open": round(float(r["Open"]), 2),
            "high": round(float(r["High"]), 2),
            "low": round(float(r["Low"]), 2),
            "close": round(float(r["Close"]), 2),
            "volume": int(r["Volume"]),
        }
        for d, r in sub.iterrows()
    ]

    return {
        "ticker": ticker,
        "name": name,
        "market": market,
        "pattern": match["pattern"],
        "status": match["status"],
        "score": match["score"],
        "close": round(close_now, 2),
        "neckline": match["neckline"],
        "target": match["target"],
        "stop": match["stop"],
        "vol_ratio": vol_ratio,
        "pivots": match["pivots"],
        "candles": candles,
    }


def main():
    kst_now = datetime.now(ZoneInfo("Asia/Seoul"))
    start_date = (kst_now - timedelta(days=380)).strftime("%Y-%m-%d")

    results = []
    scanned = 0

    for code, name in get_kr_universe():
        try:
            df = fetch_kr_ohlcv(code, start_date)
            scanned += 1
            hit = analyze_stock(df, code, name, "KR")
            if hit:
                results.append(hit)
        except Exception as e:
            print(f"[SKIP KR] {code} {name}: {e}")
        time.sleep(REQUEST_DELAY)

    for ticker, name in US_TICKERS:
        try:
            df = fetch_us_ohlcv(ticker)
            scanned += 1
            hit = analyze_stock(df, ticker, name, "US")
            if hit:
                results.append(hit)
        except Exception as e:
            print(f"[SKIP US] {ticker}: {e}")
        time.sleep(REQUEST_DELAY)

    results.sort(key=lambda x: x["score"], reverse=True)

    payload = {
        "updated_at": kst_now.strftime("%Y-%m-%d %H:%M KST"),
        "scanned_count": scanned,
        "matched_count": len(results),
        "results": results,
    }
    with open("scan_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"완료: 스캔 {scanned}종목 / 포착 {len(results)}종목")


if __name__ == "__main__":
    main()

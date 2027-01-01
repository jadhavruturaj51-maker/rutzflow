#!/usr/bin/env python3
"""RutzFlow Order Blocks Scanner.

Scans NSE F&O stocks on Yahoo 5-minute candles (delayed feed) and writes
docs/data.json with the top 3 bullish + top 3 bearish order-block setups.

Criteria (agreed with RJ, Phoenix-style):
- Bullish order block = last down candle before a strong impulse
  (1-3 candles, impulse range >= 1.8x average candle range, breaks the
  prior 7-candle high). Bearish is the mirror.
- Actionable only: price within 1.5% of the zone, zone width < 2.5x ATR.
- Setup Score /100 from impulse strength, proximity, zone freshness,
  status (in zone > untested > retested-held) and zone tightness.
"""
import json, math, os, sys
from datetime import datetime, timezone, timedelta

import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))
ROOT = os.path.dirname(os.path.abspath(__file__))


def load_symbols():
    with open(os.path.join(ROOT, "fo_symbols.txt")) as f:
        return [s.strip() for s in f if s.strip()]


def candles_for(df, sym):
    """Extract OHLCV list for one symbol from a yfinance multi frame."""
    try:
        sub = df[sym + ".NS"] if (sym + ".NS") in df.columns.get_level_values(0) else None
    except Exception:
        sub = None
    if sub is None:
        return []
    sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
    out = []
    for ts, row in sub.iterrows():
        out.append({
            "t": ts.tz_convert(IST).strftime("%d %b %H:%M") if ts.tzinfo else str(ts),
            "day": ts.tz_convert(IST).strftime("%Y-%m-%d") if ts.tzinfo else "",
            "o": float(row["Open"]), "h": float(row["High"]),
            "l": float(row["Low"]), "c": float(row["Close"]),
            "v": float(row.get("Volume", 0) or 0),
        })
    return out


def atr(cs, n=14):
    if len(cs) < 2:
        return 0.0
    trs = []
    for i in range(1, len(cs)):
        trs.append(max(cs[i]["h"] - cs[i]["l"],
                       abs(cs[i]["h"] - cs[i - 1]["c"]),
                       abs(cs[i]["l"] - cs[i - 1]["c"])))
    tail = trs[-n:]
    return sum(tail) / len(tail) if tail else 0.0


def find_blocks(cs):
    """Return list of order blocks found in candle list cs."""
    blocks = []
    if len(cs) < 20:
        return blocks
    ranges = [c["h"] - c["l"] for c in cs]
    for i in range(7, len(cs) - 1):
        avg_rng = sum(ranges[max(0, i - 14):i]) / max(1, min(14, i))
        if avg_rng <= 0:
            continue
        c = cs[i]
        # Bullish: down candle, then impulse up breaking prior 7-candle high
        if c["c"] < c["o"]:
            prior_high = max(x["h"] for x in cs[i - 7:i])
            for k in (1, 2, 3):
                if i + k >= len(cs):
                    break
                imp = cs[i + 1:i + 1 + k]
                imp_range = max(x["h"] for x in imp) - min(x["l"] for x in imp)
                if imp_range >= 1.8 * avg_rng and max(x["h"] for x in imp) > prior_high \
                        and imp[-1]["c"] > c["h"]:
                    blocks.append({"side": "bullish", "idx": i,
                                   "zone_low": c["l"], "zone_high": c["h"],
                                   "impulse": imp_range / avg_rng})
                    break
        # Bearish: up candle, then impulse down breaking prior 7-candle low
        if c["c"] > c["o"]:
            prior_low = min(x["l"] for x in cs[i - 7:i])
            for k in (1, 2, 3):
                if i + k >= len(cs):
                    break
                imp = cs[i + 1:i + 1 + k]
                imp_range = max(x["h"] for x in imp) - min(x["l"] for x in imp)
                if imp_range >= 1.8 * avg_rng and min(x["l"] for x in imp) < prior_low \
                        and imp[-1]["c"] < c["l"]:
                    blocks.append({"side": "bearish", "idx": i,
                                   "zone_low": c["l"], "zone_high": c["h"],
                                   "impulse": imp_range / avg_rng})
                    break
    return blocks


def evaluate(sym, cs):
    """Best actionable bullish and bearish setup for one stock, or None."""
    if len(cs) < 30:
        return []
    price = cs[-1]["c"]
    a = atr(cs)
    if a <= 0 or price <= 0:
        return []
    # Only blocks from the last two sessions stay relevant.
    last_day = cs[-1]["day"]
    days = sorted({c["day"] for c in cs})
    keep_days = set(days[-2:])
    results = []
    for side in ("bullish", "bearish"):
        best = None
        for b in find_blocks(cs):
            if b["side"] != side or cs[b["idx"]]["day"] not in keep_days:
                continue
            zl, zh = b["zone_low"], b["zone_high"]
            width = zh - zl
            if width < 0.35 * a or width >= 2.5 * a:
                continue
            # Distance from price to zone, % of price.
            if zl <= price <= zh:
                dist_pct, status = 0.0, "IN ZONE"
            elif price > zh:
                dist_pct = (price - zh) / price * 100
                status = "UNTESTED" if side == "bullish" else "ABOVE ZONE"
            else:
                dist_pct = (zl - price) / price * 100
                status = "UNTESTED" if side == "bearish" else "BELOW ZONE"
            if dist_pct > 1.5:
                continue
            # Mitigated: price closed through the far side of the zone after formation.
            after = cs[b["idx"] + 1:]
            if side == "bullish" and any(x["c"] < zl for x in after):
                continue
            if side == "bearish" and any(x["c"] > zh for x in after):
                continue
            tested = any(zl <= x["l"] <= zh or zl <= x["h"] <= zh for x in after[3:])
            if status == "UNTESTED" and tested:
                status = "RETESTED"
            age = len(cs) - 1 - b["idx"]
            score = 0.0
            score += min(30.0, (b["impulse"] - 1.8) / 2.2 * 30 + 12)      # impulse strength
            score += max(0.0, 25.0 * (1 - dist_pct / 1.5))                  # proximity
            score += {"IN ZONE": 20, "UNTESTED": 16, "RETESTED": 12}.get(status, 6)
            score += max(0.0, 15.0 * (1 - abs(width / a - 0.9) / 1.6))       # zone near 0.9xATR best
            score += max(0.0, 10.0 * (1 - age / 150))                       # freshness
            score = round(min(100.0, score))
            cand = {"symbol": sym, "side": side, "zone_low": round(zl, 2),
                    "zone_high": round(zh, 2), "price": round(price, 2),
                    "dist_pct": round(dist_pct, 2), "status": status,
                    "score": score, "formed": cs[b["idx"]]["t"],
                    "candles": [{"t": x["t"], "o": round(x["o"], 2), "h": round(x["h"], 2),
                                 "l": round(x["l"], 2), "c": round(x["c"], 2)}
                                for x in cs[-75:]]}
            if best is None or cand["score"] > best["score"]:
                best = cand
        if best:
            results.append(best)
    return results


def main():
    symbols = load_symbols()
    tickers = [s + ".NS" for s in symbols]
    bullish, bearish, scanned, last_candle = [], [], 0, ""
    for i in range(0, len(tickers), 60):
        chunk = tickers[i:i + 60]
        try:
            df = yf.download(chunk, period="5d", interval="5m",
                             group_by="ticker", auto_adjust=False,
                             progress=False, threads=True)
        except Exception as e:
            print(f"chunk {i} failed: {e}", file=sys.stderr)
            continue
        for sym in symbols[i:i + 60]:
            cs = candles_for(df, sym)
            if len(cs) < 30:
                continue
            scanned += 1
            last_candle = max(last_candle, cs[-1]["t"])
            for r in evaluate(sym, cs):
                (bullish if r["side"] == "bullish" else bearish).append(r)
    bullish.sort(key=lambda r: -r["score"])
    bearish.sort(key=lambda r: -r["score"])
    now = datetime.now(IST)
    data = {
        "updated_ist": now.strftime("%d %b %Y, %I:%M %p IST"),
        "last_candle": last_candle,
        "scanned": scanned,
        "universe": len(symbols),
        "bullish": bullish[:3],
        "bearish": bearish[:3],
        "bullish_found": len(bullish),
        "bearish_found": len(bearish),
        "note": "Delayed Yahoo 5-minute data. Educational only, not investment advice.",
    }
    out = os.path.join(ROOT, "docs", "data.json")
    with open(out, "w") as f:
        json.dump(data, f)
    print(f"scanned={scanned} bullish_found={len(bullish)} bearish_found={len(bearish)}")
    for r in data["bullish"] + data["bearish"]:
        print(r["side"], r["symbol"], r["score"], r["zone_low"], r["zone_high"],
              "price", r["price"], r["status"])


if __name__ == "__main__":
    main()

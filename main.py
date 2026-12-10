import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

STATE_FILE = "state.json"
ATR_MULT = 3.5
TR_TZ = timezone(timedelta(hours=3))

BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]

PORTFOLIO = [
    {"symbol": "BTCUSDT", "ctrader": "BTCUSD", "source": "binance", "n": 20, "long_only": False},
    {"symbol": "ETHUSDT", "ctrader": "ETHUSD", "source": "binance", "n": 40, "long_only": False},
    {"symbol": "SOLUSDT", "ctrader": "SOLUSD", "source": "binance", "n": 40, "long_only": False},
    {"symbol": "BNBUSDT", "ctrader": "BNBUSD", "source": "binance", "n": 40, "long_only": False},
    {"symbol": "XAUUSD",  "ctrader": "XAUUSD", "source": "duka",    "n": 20, "long_only": False},
    {"symbol": "US100",   "ctrader": "US100",  "source": "duka",    "n": 20, "long_only": True},
    {"symbol": "JPN225",  "ctrader": "JPN225", "source": "duka",    "n": 40, "long_only": True},
]


def get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def fmt_price(val: float) -> str:
    if abs(val) >= 100:
        return f"{val:.2f}"
    if abs(val) >= 1:
        return f"{val:.3f}"
    return f"{val:.5f}"


def fmt_times(bar_open_utc: pd.Timestamp) -> tuple[str, str]:
    bar_close_utc = bar_open_utc.to_pydatetime() + timedelta(hours=4)
    if bar_close_utc.tzinfo is None:
        bar_close_utc = bar_close_utc.replace(tzinfo=timezone.utc)
    bar_close_tr = bar_close_utc.astimezone(TR_TZ)
    return (
        bar_close_utc.strftime("%Y-%m-%d %H:%M UTC"),
        bar_close_tr.strftime("%Y-%m-%d %H:%M TSİ"),
    )


def send_telegram(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[UYARI] TELEGRAM_BOT_TOKEN veya TELEGRAM_CHAT_ID tanımlı değil. Mesaj konsola basıldı:\n" + text)
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code == 200:
            return True
        print(f"[HATA] Telegram API yanıtı ({resp.status_code}): {resp.text}")
        return False
    except requests.RequestException as exc:
        print(f"[HATA] Telegram gönderim hatası: {exc}")
        return False


def load_state() -> dict:
    if not os.path.exists(STATE_FILE):
        save_state({})
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False, sort_keys=True)


def resolve_dukascopy_instrument(key: str) -> str:
    import dukascopy_python.instruments as duka_inst

    items = [
        (a, getattr(duka_inst, a))
        for a in dir(duka_inst)
        if a.startswith("INSTRUMENT_")
        and isinstance(getattr(duka_inst, a), str)
        and len(getattr(duka_inst, a)) < 30
    ]

    if key == "XAUUSD":
        for a, v in items:
            if v.upper() in ("XAU/USD", "XAUUSD"):
                return v
        for a, v in items:
            if "XAU" in a.upper() and "USD" in a.upper():
                return v
        return "XAU/USD"

    if key == "US100":
        for a, v in items:
            norm_v = v.upper().replace(".", "").replace("/", "").replace("_", "")
            if any(k in norm_v for k in ("USATECHIDXUSD", "USAIDXUSD", "USATECHUSD", "US100")):
                return v
        for a, v in items:
            au = a.upper()
            if "TECH" in au and "100" in au:
                return v
        return "USATECH.IDX/USD"

    if key == "JPN225":
        for a, v in items:
            norm_v = v.upper().replace(".", "").replace("/", "").replace("_", "")
            if any(k in norm_v for k in ("JPNIDXJPY", "JP225", "NIKKEI")):
                return v
        for a, v in items:
            au = a.upper()
            if ("JPN" in au and "IDX" in au) or "225" in au or "NIKKEI" in au:
                return v
        return "JPN.IDX/JPY"

    raise ValueError(f"Bilinmeyen Dukascopy sembolü: {key}")


def fetch_binance_4h(symbol: str, limit: int = 305) -> pd.DataFrame:
    now_ms = int(time.time() * 1000)
    params = {"symbol": symbol, "interval": "4h", "limit": limit}
    data = None
    last_err = None

    for url in BINANCE_ENDPOINTS:
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                break
            last_err = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            last_err = str(exc)

    if data is None:
        raise RuntimeError(f"Binance {symbol} 4H verisi alınamadı ({last_err}).")

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tb_base", "tb_quote", "ignore",
    ]
    df = pd.DataFrame(data, columns=cols)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce")
    df = df.dropna(subset=["open_time", "close_time"])
    df = df[df["close_time"] <= now_ms]

    out = pd.DataFrame()
    out["datetime"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms", utc=True)
    for c in ["open", "high", "low", "close"]:
        out[c] = pd.to_numeric(df[c], errors="coerce")

    out = out.dropna().drop_duplicates(subset="datetime").sort_values("datetime")
    out = out.set_index("datetime")
    if len(out) > 300:
        out = out.iloc[-300:]
    return out


def fetch_dukascopy_4h(symbol: str, lookback_days: int = 90) -> pd.DataFrame:
    import dukascopy_python as duka

    instrument = resolve_dukascopy_instrument(symbol)
    utc_now = datetime.now(timezone.utc)
    start_dt = utc_now - timedelta(days=lookback_days)

    df_1h = None
    if hasattr(duka, "fetch_candles"):
        candles = list(
            duka.fetch_candles(
                instrument=instrument,
                interval=1,
                time_unit=duka.TimeUnit.HOUR,
                offer_side=duka.OfferSide.BID,
                start=start_dt,
                end=utc_now,
                validate_instrument_name=False,
            )
        )
        if candles:
            rows = [
                {
                    "datetime": c.timestamp,
                    "open": float(c.open),
                    "high": float(c.high),
                    "low": float(c.low),
                    "close": float(c.close),
                }
                for c in candles
            ]
            df_1h = pd.DataFrame(rows)
    else:
        raw = duka.fetch(
            instrument=instrument,
            interval=duka.INTERVAL_HOUR_1,
            offer_side=duka.OFFER_SIDE_BID,
            start=start_dt,
            end=utc_now,
        )
        if raw is not None and not raw.empty:
            raw = raw.reset_index()
            dt_col = raw.columns[0]
            raw = raw.rename(columns={dt_col: "datetime"})
            df_1h = raw[["datetime", "open", "high", "low", "close"]].copy()

    if df_1h is None or df_1h.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close"])

    raw_dt = df_1h["datetime"]
    if len(raw_dt) > 0 and pd.api.types.is_numeric_dtype(raw_dt):
        unit = "ms" if float(raw_dt.iloc[0]) > 1e11 else "s"
        df_1h["datetime"] = pd.to_datetime(raw_dt, unit=unit, utc=True)
    else:
        df_1h["datetime"] = pd.to_datetime(raw_dt, utc=True, errors="coerce")

    for c in ["open", "high", "low", "close"]:
        df_1h[c] = pd.to_numeric(df_1h[c], errors="coerce")

    df_1h = (
        df_1h.dropna(subset=["datetime", "open", "high", "low", "close"])
        .drop_duplicates(subset="datetime")
        .sort_values("datetime")
        .set_index("datetime")
    )

    df_4h = (
        df_1h.resample("4h", origin="epoch")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )

    now_ts = pd.Timestamp(utc_now)
    df_4h = df_4h[df_4h.index + pd.Timedelta(hours=4) <= now_ts]
    return df_4h


def fetch_pair_data(cfg: dict) -> pd.DataFrame:
    if cfg["source"] == "binance":
        return fetch_binance_4h(cfg["symbol"], limit=305)
    return fetch_dukascopy_4h(cfg["symbol"], lookback_days=90)


def add_indicators(df: pd.DataFrame, n_donchian: int) -> pd.DataFrame:
    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ema200"] = close.ewm(span=200, adjust=False).mean()
    df["ema_slope"] = df["ema200"] - df["ema200"].shift(5)
    df["dc_high"] = high.shift(1).rolling(n_donchian).max()
    df["dc_low"] = low.shift(1).rolling(n_donchian).min()
    return df


def format_entry_msg(
    cfg: dict,
    direction: str,
    entry: float,
    sl: float,
    init_risk: float,
    bar_ts: pd.Timestamp,
    balance: float,
    risk_pct: float,
    daily_profit_cap: float,
) -> str:
    stop_pct = (init_risk / entry) * 100.0 if entry > 0 else 0.0
    risk_usd = balance * risk_pct / 100.0
    est_size = risk_usd / init_risk if init_risk > 0 else 0.0
    utc_str, tr_str = fmt_times(bar_ts)
    icon = "🟢" if direction == "LONG" else "🔴"
    cap_str = f"{daily_profit_cap:.0f}" if daily_profit_cap.is_integer() else f"{daily_profit_cap:.2f}"

    return (
        f"{icon} <b>YENİ GİRİŞ — {cfg['ctrader']} ({direction})</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"Sembol (cTrader): <code>{cfg['ctrader']}</code>\n"
        f"Yön: <b>{direction}</b> | Strateji: 4H DC({cfg['n']}) + Chandelier\n"
        f"Giriş (Close): <code>{fmt_price(entry)}</code>\n"
        f"İlk Stop (SL): <code>{fmt_price(sl)}</code>\n"
        f"Stop Mesafesi: <code>{fmt_price(init_risk)}</code> (%{stop_pct:.2f})\n"
        f"Risk Tutarı (%{risk_pct:.2f}): <code>${risk_usd:.2f}</code>\n"
        f"Tahmini Büyüklük: <code>{est_size:.4f}</code> birim\n"
        f"Mum Kapanış: {utc_str} | {tr_str}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"ℹ️ BEM One Only Hatırlatma: Günlük kâr tavanı ${cap_str} (22:00 UTC reset)."
    )


def format_sl_update_msg(
    cfg: dict,
    direction: str,
    entry: float,
    old_sl: float,
    new_sl: float,
    close_price: float,
    init_risk: float,
    bar_ts: pd.Timestamp,
) -> str:
    locked_r = ((new_sl - entry) / init_risk) if direction == "LONG" else ((entry - new_sl) / init_risk)
    utc_str, tr_str = fmt_times(bar_ts)

    return (
        f"🔄 <b>SL GÜNCELLE — {cfg['ctrader']} ({direction})</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"Sembol: <code>{cfg['ctrader']}</code>\n"
        f"Eski SL: <code>{fmt_price(old_sl)}</code>\n"
        f"Yeni SL: <code>{fmt_price(new_sl)}</code> (Kilitli: {locked_r:+.2f}R)\n"
        f"Son Kapanış: <code>{fmt_price(close_price)}</code>\n"
        f"Mum Kapanış: {utc_str} | {tr_str}"
    )


def format_close_msg(
    cfg: dict,
    direction: str,
    entry: float,
    exit_sl: float,
    realized_r: float,
    bar_ts: pd.Timestamp,
    balance: float,
    risk_pct: float,
) -> str:
    risk_usd = balance * risk_pct / 100.0
    est_pnl = realized_r * risk_usd
    utc_str, tr_str = fmt_times(bar_ts)
    icon = "✅" if realized_r >= 0 else "❌"

    return (
        f"{icon} <b>POZİSYON KAPANDI — {cfg['ctrader']} ({direction})</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"Sembol: <code>{cfg['ctrader']}</code>\n"
        f"Giriş: <code>{fmt_price(entry)}</code> -> Çıkış (SL): <code>{fmt_price(exit_sl)}</code>\n"
        f"Sonuç: <b>{realized_r:+.2f}R</b> (Tahmini: {est_pnl:+.2f}$)\n"
        f"Mum Kapanış: {utc_str} | {tr_str}"
    )


def run_test_mode() -> None:
    lines = ["🧪 <b>7'Lİ 4H BOT — BAĞLANTI & VERİ TESTİ</b>", "━━━━━━━━━━━━━━━━━━"]
    for cfg in PORTFOLIO:
        try:
            df = fetch_pair_data(cfg)
            if df.empty or len(df) < 206:
                lines.append(f"⚠️ <b>{cfg['ctrader']}</b>: Yetersiz veri ({len(df)} mum)")
                continue
            df = add_indicators(df, cfg["n"])
            last = df.iloc[-1]
            bar_ts = df.index[-1]
            _, tr_str = fmt_times(bar_ts)
            trend = "YUKARI 🟢" if (last["close"] > last["ema200"] and last["ema_slope"] > 0) else (
                "AŞAĞI 🔴" if (last["close"] < last["ema200"] and last["ema_slope"] < 0) else "NÖTR ⚪"
            )
            lines.append(
                f"• <b>{cfg['ctrader']}</b> | {tr_str}\n"
                f"  Close: <code>{fmt_price(float(last['close']))}</code> | "
                f"ATR: <code>{fmt_price(float(last['atr']))}</code> | EMA200: {trend}"
            )
        except Exception as exc:
            lines.append(f"❌ <b>{cfg['ctrader']}</b>: Hata ({exc})")

    msg = "\n".join(lines)
    print(msg)
    send_telegram(msg)


def run_status_mode() -> None:
    state = load_state()
    open_lines = []
    for cfg in PORTFOLIO:
        sym = cfg["symbol"]
        entry_st = state.get(sym, {})
        pos = entry_st.get("position")
        if not pos:
            continue
        locked_r = (
            (pos["sl"] - pos["entry"]) / pos["init_risk"]
            if pos["dir"] == "LONG"
            else (pos["entry"] - pos["sl"]) / pos["init_risk"]
        )
        open_lines.append(
            f"• <b>{cfg['ctrader']} ({pos['dir']})</b>\n"
            f"  Giriş: <code>{fmt_price(pos['entry'])}</code> | "
            f"Güncel SL: <code>{fmt_price(pos['sl'])}</code> ({locked_r:+.2f}R)\n"
            f"  Açılış Mumu: {pos.get('opened_bar_utc', '-')}"
        )

    if open_lines:
        msg = "📊 <b>AÇIK POZİSYONLAR (state.json)</b>\n━━━━━━━━━━━━━━━━━━\n" + "\n".join(open_lines)
    else:
        msg = "📊 <b>AÇIK POZİSYONLAR</b>\nŞu an state.json içinde açık pozisyon bulunmuyor."

    print(msg)
    send_telegram(msg)


def run_normal_scan() -> None:
    balance = get_env_float("ACCOUNT_BALANCE", 5000.0)
    risk_pct = get_env_float("RISK_PCT", 0.35)
    daily_profit_cap = get_env_float("DAILY_PROFIT_CAP_USD", 90.0)

    state = load_state()
    state_changed = False
    errors = []

    for cfg in PORTFOLIO:
        sym = cfg["symbol"]
        try:
            df = fetch_pair_data(cfg)
            if df.empty or len(df) < 206:
                continue

            df = add_indicators(df, cfg["n"])
            sym_state = state.setdefault(sym, {"last_bar_utc": None, "position": None})
            last_processed_str = sym_state.get("last_bar_utc")

            if last_processed_str:
                last_processed_ts = pd.Timestamp(last_processed_str)
                if last_processed_ts.tzinfo is None:
                    last_processed_ts = last_processed_ts.tz_localize("UTC")
                new_bars = df[df.index > last_processed_ts]
            else:
                new_bars = df.iloc[[-1]]

            if new_bars.empty:
                continue

            for bar_ts, row in new_bars.iterrows():
                if (
                    pd.isna(row["atr"])
                    or pd.isna(row["dc_high"])
                    or pd.isna(row["dc_low"])
                    or pd.isna(row["ema200"])
                    or pd.isna(row["ema_slope"])
                ):
                    sym_state["last_bar_utc"] = bar_ts.isoformat()
                    state_changed = True
                    continue

                h = float(row["high"])
                l = float(row["low"])
                c = float(row["close"])
                atr = float(row["atr"])
                ema200 = float(row["ema200"])
                ema_slope = float(row["ema_slope"])
                dc_high = float(row["dc_high"])
                dc_low = float(row["dc_low"])

                pos = sym_state.get("position")

                if pos is not None:
                    if pos["dir"] == "LONG":
                        if l <= pos["sl"]:
                            realized_r = (pos["sl"] - pos["entry"]) / pos["init_risk"]
                            msg = format_close_msg(
                                cfg, "LONG", pos["entry"], pos["sl"], realized_r, bar_ts, balance, risk_pct
                            )
                            send_telegram(msg)
                            sym_state["position"] = None
                            pos = None
                        else:
                            pos["hh"] = max(float(pos["hh"]), h)
                            old_sl = float(pos["sl"])
                            new_sl = max(old_sl, pos["hh"] - ATR_MULT * atr)
                            if new_sl > old_sl + 1e-12:
                                pos["sl"] = new_sl
                                msg = format_sl_update_msg(
                                    cfg, "LONG", pos["entry"], old_sl, new_sl, c, pos["init_risk"], bar_ts
                                )
                                send_telegram(msg)

                    elif pos["dir"] == "SHORT":
                        if h >= pos["sl"]:
                            realized_r = (pos["entry"] - pos["sl"]) / pos["init_risk"]
                            msg = format_close_msg(
                                cfg, "SHORT", pos["entry"], pos["sl"], realized_r, bar_ts, balance, risk_pct
                            )
                            send_telegram(msg)
                            sym_state["position"] = None
                            pos = None
                        else:
                            pos["ll"] = min(float(pos["ll"]), l)
                            old_sl = float(pos["sl"])
                            new_sl = min(old_sl, pos["ll"] + ATR_MULT * atr)
                            if new_sl < old_sl - 1e-12:
                                pos["sl"] = new_sl
                                msg = format_sl_update_msg(
                                    cfg, "SHORT", pos["entry"], old_sl, new_sl, c, pos["init_risk"], bar_ts
                                )
                                send_telegram(msg)

                if pos is None and atr > 0:
                    long_sig = (c > dc_high) and (c > ema200) and (ema_slope > 0)
                    short_sig = (
                        (not cfg["long_only"])
                        and (c < dc_low)
                        and (c < ema200)
                        and (ema_slope < 0)
                    )

                    if long_sig:
                        init_risk = ATR_MULT * atr
                        sl = c - init_risk
                        sym_state["position"] = {
                            "dir": "LONG",
                            "entry": c,
                            "sl": sl,
                            "init_risk": init_risk,
                            "hh": h,
                            "ll": l,
                            "opened_bar_utc": bar_ts.isoformat(),
                        }
                        msg = format_entry_msg(
                            cfg, "LONG", c, sl, init_risk, bar_ts, balance, risk_pct, daily_profit_cap
                        )
                        send_telegram(msg)

                    elif short_sig:
                        init_risk = ATR_MULT * atr
                        sl = c + init_risk
                        sym_state["position"] = {
                            "dir": "SHORT",
                            "entry": c,
                            "sl": sl,
                            "init_risk": init_risk,
                            "hh": h,
                            "ll": l,
                            "opened_bar_utc": bar_ts.isoformat(),
                        }
                        msg = format_entry_msg(
                            cfg, "SHORT", c, sl, init_risk, bar_ts, balance, risk_pct, daily_profit_cap
                        )
                        send_telegram(msg)

                sym_state["last_bar_utc"] = bar_ts.isoformat()
                state_changed = True

        except Exception as exc:
            err_line = f"{cfg['ctrader']}: {exc}"
            print(f"[HATA] {err_line}")
            errors.append(err_line)

    if state_changed:
        save_state(state)

    if errors:
        send_telegram("⚠️ <b>BOT TARAMA HATASI</b>\n" + "\n".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description="7'li 4H Donchian + Chandelier Telegram Sinyal Botu")
    parser.add_argument("--test", action="store_true", help="Bağlantı ve 7 parite veri akışı testi")
    parser.add_argument("--status", action="store_true", help="Açık pozisyonları Telegram'a gönder")
    args = parser.parse_args()

    if args.test:
        run_test_mode()
    elif args.status:
        run_status_mode()
    else:
        run_normal_scan()


if __name__ == "__main__":
    main()
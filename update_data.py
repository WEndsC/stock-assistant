import os
import json
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import akshare as ak
import yfinance as yf
from openai import OpenAI

HISTORY_DIR = Path("history")
HISTORY_DIR.mkdir(exist_ok=True)

WATCHLIST = [
    # --- 首页聚焦：A股科技细分 ---
    {"id": "semi",   "name": "半导体",     "group": "focus",   "source": "sw",  "code": "801081", "is_cyclical": True},
    {"id": "pcb",    "name": "PCB / 元件", "group": "focus",   "source": "sw",  "code": "801085", "is_cyclical": True},
    {"id": "ai",     "name": "AI / 算力",  "group": "focus",   "source": "csi", "code": "930713", "is_cyclical": False},
    {"id": "robot",  "name": "人形机器人", "group": "focus",   "source": "csi", "code": "H30590", "is_cyclical": False},
    # --- A股其他参考板块 ---
    {"id": "bank",   "name": "银行",       "group": "a_share", "source": "sw",  "code": "801780", "is_cyclical": True},
    {"id": "csi300", "name": "沪深300",    "group": "a_share", "source": "csi", "code": "000300", "is_cyclical": False},
    # --- 港股 & 美股 ---
    {"id": "hstech", "name": "恒生科技",   "group": "hk",      "source": "yf",  "code": "3033.HK", "is_cyclical": False},
    {"id": "hsi",    "name": "恒生指数",   "group": "hk",      "source": "yf",  "code": "2800.HK", "is_cyclical": False},
    {"id": "ndx",    "name": "纳斯达克100","group": "us",      "source": "yf",  "code": "QQQ",     "is_cyclical": False},
    {"id": "spx",    "name": "标普500",    "group": "us",      "source": "yf",  "code": "SPY",     "is_cyclical": False},
]


def update_local_history(item_id: str, date_str: str, pe: float, pb: float) -> pd.DataFrame:
    path = HISTORY_DIR / f"{item_id}.csv"
    row = pd.DataFrame([{"date": date_str, "pe": pe, "pb": pb}])
    if path.exists():
        df = pd.concat([pd.read_csv(path), row], ignore_index=True)
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    else:
        df = row
    df.to_csv(path, index=False)
    return df


def calc_percentile(series: pd.Series) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    return 50.0 if len(clean) < 2 else round((clean < clean.iloc[-1]).mean() * 100, 1)


def calc_trend(close_series: pd.Series) -> dict:
    """计算最新价、MA20/MA60 及 20 日均线方向"""
    c = pd.to_numeric(close_series, errors="coerce").dropna()
    price = round(float(c.iloc[-1]), 2)
    ma20_s = c.rolling(20).mean()
    ma60_s = c.rolling(60).mean()
    ma20 = round(float(ma20_s.iloc[-1]), 2) if pd.notna(ma20_s.iloc[-1]) else price
    ma60 = round(float(ma60_s.iloc[-1]), 2) if pd.notna(ma60_s.iloc[-1]) else price
    ma20_prev = float(ma20_s.iloc[-6]) if len(ma20_s.dropna()) >= 6 else ma20
    return {
        "price": price,
        "ma20": ma20,
        "ma60": ma60,
        "above_ma20": price >= ma20,
        "above_ma60": price >= ma60,
        "ma20_rising": ma20 >= ma20_prev,
        "bias_ma20": round((price - ma20) / ma20 * 100, 2) if ma20 else 0.0,
    }


def get_swing_signal(pe_pct: float, pb_pct: float, is_cyclical: bool, trend: dict) -> dict:
    """稳健波段专家规则：估值定安全 + 均线定节奏"""
    score = pb_pct if is_cyclical else (pe_pct + pb_pct) / 2
    val_zone = "low" if score <= 30 else ("high" if score >= 70 else "mid")
    cycle_note = "（周期底部观察）" if (is_cyclical and pb_pct <= 30 and pe_pct >= 70) else ""

    above_20, rising_20 = trend["above_ma20"], trend["ma20_rising"]

    if val_zone == "low":
        if above_20 and rising_20:
            return {
                "color": "green",
                "label": f"右侧启动{cycle_note}",
                "action": "低估且站上拐头均线，资金回流确认，适合按 2-2-1 纪律开启首批 20% 试错仓",
                "lesson_id": "right_side",
            }
        return {
            "color": "yellow",
            "label": f"左侧磨底{cycle_note}",
            "action": "估值已进入便宜区，但价格仍受均线压制，放入观察池防接飞刀",
            "lesson_id": "left_side",
        }

    if val_zone == "high" and not above_20:
        return {
            "color": "red",
            "label": "趋势走弱",
            "action": "估值偏高且跌破 20 日均线，风险大于收益，建议分批止盈",
            "lesson_id": "risk_control",
        }

    if above_20:
        return {
            "color": "orange",
            "label": "趋势持有",
            "action": "均线趋势完好，已有底仓可跟随持有并设移动止盈，不盲目追高",
            "lesson_id": "trend_hold",
        }

    return {
        "color": "gray",
        "label": "震荡观望",
        "action": "估值适中但短期跌破均线，耐心等待放量企稳或回踩低估区",
        "lesson_id": "stage_analysis",
    }


def fetch_csi_close(code: str) -> pd.Series:
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=180)).strftime("%Y%m%d")
    fn = getattr(ak, "index_hist_csindex", None) or ak.stock_zh_index_hist_csindex
    df = fn(symbol=code, start_date=start, end_date=end)
    col = "收盘" if "收盘" in df.columns else df.columns[df.columns.str.contains("收盘")][0]
    return df[col]


def fetch_sw_cache() -> pd.DataFrame:
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=365 * 5)).strftime("%Y%m%d")
    return ak.index_analysis_daily_sw(symbol="二级行业", start_date=start, end_date=end)


def fetch_item(item: dict, sw_df: pd.DataFrame) -> dict | None:
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        if item["source"] == "sw":
            sub = sw_df[sw_df["指数代码"].astype(str) == item["code"]].sort_values("发布日期")
            pe_s, pb_s, close_s = sub["市盈率"], sub["市净率"], sub["收盘指数"]
        elif item["source"] == "csi":
            df = ak.index_value_csindex(symbol=item["code"])
            latest = df.iloc[-1]
            hist = update_local_history(
                item["id"],
                str(latest["日期"])[:10],
                float(latest["市盈率1"]),
                float(latest.get("市净率", 0)),
            )
            pe_s, pb_s = hist["pe"], hist["pb"]
            close_s = fetch_csi_close(item["code"])
        else:
            ticker = yf.Ticker(item["code"])
            info = ticker.info
            pe, pb = float(info.get("trailingPE") or 0), float(info.get("priceToBook") or 0)
            hist = update_local_history(item["id"], today, pe, pb)
            pe_s, pb_s = hist["pe"], hist["pb"]
            close_s = ticker.history(period="6mo")["Close"]

        pe_val, pb_val = round(float(pe_s.iloc[-1]), 2), round(float(pb_s.iloc[-1]), 2)
        pe_pct, pb_pct = calc_percentile(pe_s), calc_percentile(pb_s)
        trend = calc_trend(close_s)
        return {
            **item,
            "pe": pe_val,
            "pe_pct": pe_pct,
            "pb": pb_val,
            "pb_pct": pb_pct,
            "trend": trend,
            "signal": get_swing_signal(pe_pct, pb_pct, item["is_cyclical"], trend),
            "history": [round(float(x), 2) for x in close_s.tail(30).fillna(0)],
        }
    except Exception as e:
        print(f"⚠️ 抓取 {item['name']} 失败: {e}")
        return None


def generate_ai_brief(items: list[dict]) -> str:
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        return "暂未配置 AI 密钥，当前展示最新量化估值与均线波段信号。"
    client = OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"))
    brief_data = [
        {
            "name": x["name"],
            "pe_pct": x["pe_pct"],
            "pb_pct": x["pb_pct"],
            "price": x["trend"]["price"],
            "ma20": x["trend"]["ma20"],
            "signal": x["signal"]["label"],
        }
        for x in items
    ]
    resp = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
        messages=[
            {
                "role": "user",
                "content": (
                    "你是稳健波段派投研导师。请结合以下板块的PE/PB分位与20日均线位置，"
                    "用3句话客观总结今日科技细分板块处于“磨底、启动还是走弱”阶段，"
                    "并提醒 2-2-1 仓位纪律（不构成投资建议）：\n"
                    + json.dumps(brief_data, ensure_ascii=False)
                ),
            }
        ],
    )
    return resp.choices[0].message.content.strip()


def main():
    sw_df = fetch_sw_cache()
    results = [res for item in WATCHLIST if (res := fetch_item(item, sw_df))]
    temp = round(
        sum((x["pb_pct"] if x["is_cyclical"] else (x["pe_pct"] + x["pb_pct"]) / 2) for x in results)
        / max(len(results), 1),
        1,
    )
    output = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "temperature": temp,
        "ai_summary": generate_ai_brief(results),
        "items": results,
    }
    Path("data.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 波段引擎更新完成，共 {len(results)} 个板块，市场温度 {temp}%")


if __name__ == "__main__":
    main()

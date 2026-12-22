import json
import math
import sys

PROBE = ("SOL", "WETH", "JITOSOL", "RAY")
history = {}
peaks = {}
meta = {}
quote_scale = 6
warmup = 0
counter = [0]


def cid():
    counter[0] += 1
    return "o%d" % counter[0]

def buy(symbol, amount):
    return {"side": "buy", "client_id": cid(), "symbol": symbol,
            "notional_quote_units": str(int(amount)), "max_slippage_bps": 300}

def sell(symbol, qty):
    return {"side": "sell", "client_id": cid(), "symbol": symbol,
            "qty": str(int(qty)), "max_slippage_bps": 300}


def value(symbol, qty):
    bars = history.get(symbol)
    if not bars or symbol not in meta:
        return 0
    info = meta[symbol]
    scale = 10 ** (info["qty_scale"] + info["price_scale"] - quote_scale)
    return qty * bars[-1] // scale

def score(symbol):
    bars = history.get(symbol, [])
    if len(bars) < 19:
        return -9.0
    window = bars[-19:]
    rets = [math.log(window[i + 1] / window[i]) for i in range(18)]
    drift = sum(rets)
    mean = drift / 18.0
    var = sum((r - mean) ** 2 for r in rets) / 18.0
    vol = math.sqrt(var) * math.sqrt(18.0)
    return drift / vol if vol > 1e-9 else drift * 100.0


def decide(msg):
    seq = msg["seq"]
    rel = seq - warmup
    account = msg["account"]
    cash = int(account["cash_quote_units"])
    equity = int(account["equity_quote_units"])
    held = {}
    for pos in account["positions"]:
        held[pos["symbol"]] = (int(pos["qty"]), int(pos["cost_quote_units"]))
    orders = []
    if rel < 0:
        return orders
    if rel == 0:
        for symbol in PROBE:
            if symbol in meta and symbol in history:
                orders.append(buy(symbol, equity * 14 // 1000))
        return orders
    if rel == 3:
        for symbol, (qty, cost) in held.items():
            orders.append(sell(symbol, qty))
        return orders

    stopped = set()
    for symbol, (qty, cost) in held.items():
        val = value(symbol, qty)
        if cost <= 0:
            continue
        ratio = val / cost
        peaks[symbol] = max(peaks.get(symbol, ratio), ratio)
        if ratio < 0.93 or (peaks[symbol] > 1.08 and ratio < peaks[symbol] * 0.90):
            orders.append(sell(symbol, qty))
            stopped.add(symbol)
            peaks.pop(symbol, None)
    if rel < 18 or rel > 60 or rel % 6 != 0:
        return orders

    ranked = sorted(meta, key=lambda s: (-score(s), s))
    target = [s for s in ranked if score(s) > 0.45][:4]
    for symbol, (qty, cost) in held.items():
        if symbol not in target and symbol not in stopped:
            orders.append(sell(symbol, qty))
            peaks.pop(symbol, None)
    budget = cash
    for symbol in target:
        if symbol in stopped:
            continue
        want = equity * 19 // 100
        have = value(symbol, held[symbol][0]) if symbol in held else 0
        amount = min(want - have, budget, equity * 24 // 100 - have)
        if amount > equity // 200:
            orders.append(buy(symbol, amount))
            budget -= amount
    return orders[:16]


def main():
    global quote_scale, warmup
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            quote_scale = msg["capital"]["quote_scale"]
            warmup = msg.get("warmup_bars", 0)
            for info in msg["symbols"]:
                meta[info["symbol"]] = info
        elif kind == "batch":
            for bar in msg["bars"]:
                history.setdefault(bar["symbol"], []).append(int(bar["c"]))
            reply = {"type": "reply", "seq": msg["seq"], "orders": decide(msg)}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return

if __name__ == "__main__":
    main()

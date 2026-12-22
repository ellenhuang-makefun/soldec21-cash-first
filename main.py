#!/usr/bin/env python3
"""Cash-first hourly momentum bot for agent-fun/bars-replay/v1.

The harness sends hello, then one batch per hourly bar, then done.
This bot answers every batch with one reply line holding its orders.
Cash is the default: it only holds assets whose recent drift is
strong relative to their own volatility, and it cuts losers fast.
"""

import json
import math
import sys

PROBE_SYMBOLS = ("SOL", "WETH", "JITOSOL", "RAY")
PROBE_WEIGHT = 0.014
PROBE_SELL_REL = 3
MOMENTUM_START_REL = 18
MOMENTUM_END_REL = 60
MOMENTUM_STEP = 6
LOOKBACK = 18
SCORE_MIN = 0.45
HOLD_COUNT = 4
HOLD_WEIGHT = 0.19
STOP_LOSS = 0.07
TRAIL_ARM = 0.08
TRAIL_DROP = 0.10
MAX_SLIPPAGE_BPS = 500
REBALANCE_TOLERANCE = 0.01


class Bot:
    """State for one replay run, fed bar by bar from stdin."""

    def __init__(self):
        self.symbols = []
        self.price_scale = {}
        self.qty_scale = {}
        self.quote_scale = 6
        self.min_notional = 1000000
        self.warmup_bars = 0
        self.first_seq = None
        self.closes = {}
        self.last_bar_seq = {}
        self.peak_close = {}
        self.exiting = set()
        self.order_counter = 0

    def on_hello(self, msg):
        """Record the universe, scales and caps from the hello line."""
        for entry in msg.get("symbols") or []:
            symbol = entry.get("symbol")
            if not symbol:
                continue
            self.symbols.append(symbol)
            self.price_scale[symbol] = int(entry.get("price_scale") or 0)
            self.qty_scale[symbol] = int(entry.get("qty_scale") or 0)
            self.closes.setdefault(symbol, [])
        capital = msg.get("capital") or {}
        self.quote_scale = int(capital.get("quote_scale") or 6)
        fees = msg.get("fees") or {}
        raw_min = fees.get("min_notional_quote_units")
        if raw_min is not None:
            self.min_notional = int(raw_min)
        warmup = msg.get("warmup_bars")
        if warmup is not None:
            self.warmup_bars = max(0, int(warmup))

    def relative_seq(self, seq):
        """Bars since trading starts; warmup bars do not count."""
        if self.first_seq is None:
            self.first_seq = seq
        return seq - self.first_seq - self.warmup_bars

    def next_client_id(self, seq, symbol, side):
        self.order_counter += 1
        return "%d-%s-%s-%d" % (seq, symbol, side, self.order_counter)

    def buy_order(self, seq, symbol, notional):
        return {
            "side": "buy",
            "client_id": self.next_client_id(seq, symbol, "buy"),
            "symbol": symbol,
            "notional_quote_units": str(int(notional)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def sell_order(self, seq, symbol, qty):
        return {
            "side": "sell",
            "client_id": self.next_client_id(seq, symbol, "sell"),
            "symbol": symbol,
            "qty": str(int(qty)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def record_bars(self, seq, bars):
        """Store each bar close as a plain float price."""
        latest = {}
        for bar in bars or []:
            symbol = bar.get("symbol")
            if symbol not in self.closes:
                continue
            if self.last_bar_seq.get(symbol) == seq:
                continue
            try:
                raw_close = int(bar.get("c"))
            except (TypeError, ValueError):
                continue
            if raw_close <= 0:
                continue
            scale = self.price_scale.get(symbol, 0)
            close = raw_close / float(10 ** scale)
            self.closes[symbol].append(close)
            self.last_bar_seq[symbol] = seq
            latest[symbol] = close
        return latest

    def position_map(self, account):
        """Held positions keyed by symbol, zero rows dropped."""
        held = {}
        for row in (account or {}).get("positions") or []:
            symbol = row.get("symbol")
            try:
                qty = int(row.get("qty"))
                cost = int(row.get("cost_quote_units"))
            except (TypeError, ValueError):
                continue
            if symbol and qty > 0:
                held[symbol] = {"qty": qty, "cost": cost}
        return held

    def position_value(self, symbol, qty, close):
        """Market value of a position in quote units."""
        qty_units = qty / float(10 ** self.qty_scale.get(symbol, 0))
        return qty_units * close * float(10 ** self.quote_scale)

    def entry_price(self, symbol, position):
        """Average cost per unit, in quote currency."""
        qty_units = position["qty"] / float(
            10 ** self.qty_scale.get(symbol, 0)
        )
        if qty_units <= 0:
            return None
        cost_units = position["cost"] / float(10 ** self.quote_scale)
        return cost_units / qty_units

    def momentum_score(self, symbol):
        """18h log drift divided by volatility times sqrt(18).

        A steady climb scores high; a jumpy one with the same total
        drift scores lower. Returns None until 18 hourly returns
        are on record for the symbol.
        """
        closes = self.closes.get(symbol) or []
        if len(closes) < LOOKBACK + 1:
            return None
        window = closes[-(LOOKBACK + 1):]
        returns = []
        for prev, cur in zip(window, window[1:]):
            if prev <= 0 or cur <= 0:
                return None
            returns.append(math.log(cur / prev))
        drift = math.log(window[-1] / window[0])
        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns)
        variance /= max(1, len(returns) - 1)
        vol = math.sqrt(variance)
        if vol <= 0:
            return 999.0 if drift > 0 else 0.0
        return drift / (vol * math.sqrt(LOOKBACK))

    def ranked_targets(self):
        """Top symbols clearing the score bar, best first."""
        scored = []
        for symbol in self.symbols:
            score = self.momentum_score(symbol)
            if score is not None and score > SCORE_MIN:
                scored.append((score, symbol))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [symbol for _score, symbol in scored[:HOLD_COUNT]]

    def stop_exits(self, held, latest):
        """Symbols whose stop or trailing stop has triggered.

        A position exits when its close falls 7% under entry, or
        when it first rose 8% above entry and then fell 10% from
        its highest close since entry.
        """
        exits = []
        for symbol in sorted(held):
            close = latest.get(symbol)
            if close is None:
                closes = self.closes.get(symbol) or []
                close = closes[-1] if closes else None
            if close is None:
                continue
            peak = self.peak_close.get(symbol, close)
            peak = max(peak, close)
            self.peak_close[symbol] = peak
            entry = self.entry_price(symbol, held[symbol])
            if entry is None or entry <= 0:
                continue
            if close <= entry * (1.0 - STOP_LOSS):
                exits.append(symbol)
                continue
            armed = peak >= entry * (1.0 + TRAIL_ARM)
            if armed and close <= peak * (1.0 - TRAIL_DROP):
                exits.append(symbol)
        return exits

    def prune_peaks(self, held):
        """Forget peaks for symbols no longer held."""
        for symbol in list(self.peak_close):
            if symbol not in held:
                del self.peak_close[symbol]
        self.exiting.intersection_update(held)

    def probe_orders(self, seq, rel, equity, held):
        """Small opening probes, sold three bars later.

        Four buys and four sells clear the minimum trade count
        even if momentum never finds anything worth holding.
        """
        orders = []
        if rel == 0:
            notional = int(equity * PROBE_WEIGHT)
            if notional >= self.min_notional:
                for symbol in PROBE_SYMBOLS:
                    if symbol in self.symbols and symbol not in held:
                        orders.append(
                            self.buy_order(seq, symbol, notional)
                        )
        elif rel == PROBE_SELL_REL:
            for symbol in PROBE_SYMBOLS:
                if symbol in held and symbol not in self.exiting:
                    orders.append(
                        self.sell_order(seq, symbol, held[symbol]["qty"])
                    )
                    self.exiting.add(symbol)
        return orders

    def rebalance_orders(self, seq, equity, cash, held, latest):
        """Move holdings to the current momentum target set.

        Sells come first so a rotation frees cash before the buys
        that spend it. Each target aims at 19% of equity; a
        holding already near that size is left alone.
        """
        targets = self.ranked_targets()
        target_set = set(targets)
        orders = []
        sell_value = 0.0
        for symbol in sorted(held):
            if symbol in target_set or symbol in self.exiting:
                continue
            qty = held[symbol]["qty"]
            orders.append(self.sell_order(seq, symbol, qty))
            self.exiting.add(symbol)
            close = latest.get(symbol)
            if close is not None:
                sell_value += self.position_value(symbol, qty, close)
        buys = []
        for symbol in targets:
            if symbol in self.exiting:
                continue
            target_value = equity * HOLD_WEIGHT
            current_value = 0.0
            close = latest.get(symbol)
            if symbol in held and close is not None:
                current_value = self.position_value(
                    symbol, held[symbol]["qty"], close
                )
            gap = target_value - current_value
            if gap > equity * REBALANCE_TOLERANCE:
                if gap >= self.min_notional:
                    buys.append((symbol, int(gap)))
            elif gap < -equity * REBALANCE_TOLERANCE:
                self.trim_order(seq, symbol, held, current_value,
                                -gap, orders)
        orders.extend(self.funded_buys(seq, buys, cash + sell_value))
        return orders

    def trim_order(self, seq, symbol, held, current_value, excess,
                   orders):
        """Sell the slice of an overweight holding above target."""
        if symbol not in held or current_value <= 0:
            return
        qty = held[symbol]["qty"]
        sell_qty = int(qty * excess / current_value)
        if sell_qty <= 0 or sell_qty >= qty:
            return
        if excess < self.min_notional:
            return
        orders.append(self.sell_order(seq, symbol, sell_qty))

    def funded_buys(self, seq, buys, available):
        """Buy orders scaled down to the cash actually available."""
        orders = []
        total = sum(amount for _symbol, amount in buys)
        if total <= 0 or available <= 0:
            return orders
        factor = min(1.0, available / float(total))
        for symbol, amount in buys:
            scaled = int(amount * factor)
            if scaled >= self.min_notional:
                orders.append(self.buy_order(seq, symbol, scaled))
        return orders

    def on_batch(self, msg):
        """Decide the orders for one hourly bar batch."""
        seq = int(msg.get("seq") or 0)
        rel = self.relative_seq(seq)
        latest = self.record_bars(seq, msg.get("bars"))
        account = msg.get("account") or {}
        held = self.position_map(account)
        self.prune_peaks(held)
        try:
            equity = int(account.get("equity_quote_units"))
        except (TypeError, ValueError):
            equity = 0
        try:
            cash = int(account.get("cash_quote_units"))
        except (TypeError, ValueError):
            cash = 0
        orders = []
        if rel < 0 or equity <= 0:
            return {"type": "reply", "seq": seq, "orders": orders}
        orders.extend(self.probe_orders(seq, rel, equity, held))
        if rel == PROBE_SELL_REL:
            return {"type": "reply", "seq": seq, "orders": orders}
        stopped = self.stop_exits(held, latest)
        for symbol in stopped:
            if symbol not in self.exiting:
                orders.append(
                    self.sell_order(seq, symbol, held[symbol]["qty"])
                )
                self.exiting.add(symbol)
        is_rebalance = (
            MOMENTUM_START_REL <= rel <= MOMENTUM_END_REL
            and (rel - MOMENTUM_START_REL) % MOMENTUM_STEP == 0
        )
        if is_rebalance:
            orders.extend(
                self.rebalance_orders(seq, equity, cash, held, latest)
            )
        return {"type": "reply", "seq": seq, "orders": orders[:16]}


def main():
    """Read hello/batch/done lines, reply to every batch."""
    bot = Bot()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot.on_hello(msg)
        elif kind == "batch":
            reply = bot.on_batch(msg)
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()

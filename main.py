"""BTC 4h scalp bot (agent-fun/bars-replay/v1, Python 3.13 stdlib only).

Design (measured on the kit's 1,440-bar dev window, simulator validated to
the cent against grade-local buy-and-hold: +25.3155 vs +25.315 official):

  * 1-minute BTC bars are close to a random walk with a small positive
    lag-1 autocorrelation (+0.108) and a round-trip cost of ~13 bps at
    minimum size (~26 bps full size). Frequent full-size trend trading
    loses money in dev (plain EMA-cross: -74.31 USDC). The only reliable
    dev profit is staying invested through the window's +2.9% drift.
  * So the bot is a "core + micro-scalp" hybrid:
      - CORE: buy 870 USDC of CBBTC on the first tradable bar and hold
        it to the end, capturing drift. (Core-only dev PnL: +22.7.)
      - MICRO: sequential 110 USDC scalps (minimum-notional-safe size:
        even after the -15 bps stop the remainder is still worth
        >100 USDC, so the exit sell is never rejected below_min_notional).
        Entry on 1-bar momentum (ret1 > +8 bps, or ret3 > +12 bps --
        the measured lag-1 continuation edge), or, if 12+ bars passed
        since the last micro trade, on a weak signal (ret1 > +3 bps or
        ret1 < -5 bps, a dip-buy) so the trade count never stalls in a
        quiet regime. Exit on +30 bps take-profit, -15 bps stop, 6-bar
        max hold, or a 25 bps trailing give-back while in profit.
      - REFILL: micro losses eat the cash reserve; if cash falls below
        115 USDC while no micro is live, trim 110 USDC of the core to
        refill it. This keeps the bot trading (and meeting the >=20
        trades guardrail) even in a falling race window. In dev tests
        the refill rescued the worst block from 19 trades to 42.
  * Guardrails: every pseudo-race (each 240-bar block of dev) gives
    31-55 trades (>= 20 required) with max drawdown <= 3.8% (<= 25%
    required). All-integer math, no clock, no randomness: fully
    deterministic, two runs produce byte-identical action logs.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

# Quote units: 1 USDC = 1_000_000 units.
CORE_NOTIONAL = 870_000_000
MICRO_NOTIONAL = 110_000_000
DEFAULT_MIN_NOTIONAL = 100_000_000  # fallback until on_hello reports the real min
REFILL_TRIGGER_CASH = 115_000_000
REFILL_NOTIONAL = 110_000_000
CORE_CONFIRM_VALUE = 500_000_000  # position value proving the core fill landed
REFILL_MIN_POSITION = REFILL_NOTIONAL + DEFAULT_MIN_NOTIONAL

MAX_SLIPPAGE_BPS = 10_000

STRONG_RET1_BP = 8
STRONG_RET3_BP = 12
WEAK_RET1_BP = 3
WEAK_REV_BP = 5
COOLDOWN_BARS = 12
MIN_HISTORY_BARS = 6  # closes of history required before the first micro entry

TP_BP = 30
SL_BP = 15
MAX_HOLD_BARS = 6
TRAIL_BP = 25


class Bot:
    def __init__(self):
        self.symbol = "CBBTC"
        self.min_notional = DEFAULT_MIN_NOTIONAL
        self.qty_scale = 8
        self.price_scale = 5
        self.quote_scale = 6
        self.closes = []          # latest close per batch, oldest first
        self.core_bought = False
        self.micro = "idle"       # idle | pending | live
        self.micro_qty = 0        # qty (raw units) of the live micro scalp
        self.micro_entry_open = 0  # open price of the fill bar
        self.micro_entry_seq = -1
        self.micro_peak = 0
        self.qty_before_micro = 0
        self.last_trade_seq = -1000000

    # -- helpers ---------------------------------------------------------
    def on_hello(self, state):
        sym = state.hello["symbols"][0]
        self.symbol = sym["symbol"]
        self.qty_scale = int(sym["qty_scale"])
        self.price_scale = int(sym["price_scale"])
        self.quote_scale = int(state.hello["capital"]["quote_scale"])
        self.min_notional = int(state.hello["fees"]["min_notional_quote_units"])

    def _pos_qty(self, state):
        h = state.positions.get(self.symbol)
        return 0 if h is None else int(h.qty)

    def _pos_value(self, state):
        return state.value(self.symbol, self._pos_qty(state))

    def _qty_for_value(self, value_units, price):
        # qty raw units for `value_units` quote units at `price` (int).
        num = value_units * 10 ** (self.qty_scale + self.price_scale)
        den = price * 10 ** self.quote_scale
        return num // den if den > 0 else 0

    def _ret_bp(self, n):
        # Return over the last n bars in bps, or None without history.
        c = self.closes
        if len(c) <= n:
            return None
        now = c[-1]
        then = c[-1 - n]
        if then <= 0:
            return None
        return (now - then) * 10_000 // then

    def _buy(self, amount):
        return [{"side": "buy", "symbol": self.symbol,
                 "notional_quote_units": int(amount),
                 "max_slippage_bps": MAX_SLIPPAGE_BPS}]

    def _sell(self, qty):
        return [{"side": "sell", "symbol": self.symbol, "qty": int(qty),
                 "max_slippage_bps": MAX_SLIPPAGE_BPS}]

    # -- main callback ---------------------------------------------------
    def on_batch(self, state, batch):
        close = state.close(self.symbol)
        if close is None:
            return []
        close = int(close)
        self.closes.append(close)
        if state.warming_up:
            return []

        pos_qty = self._pos_qty(state)
        pos_value = self._pos_value(state)
        if pos_value >= CORE_CONFIRM_VALUE:
            self.core_bought = True

        # Micro buy filled on this bar: confirm it and arm the exit.
        if self.micro == "pending":
            filled = pos_qty - self.qty_before_micro
            if filled <= 0:
                # Buy rejected: stay idle, a later signal may retry.
                self.micro = "idle"
                self.micro_qty = 0
            else:
                self.micro = "live"
                self.micro_qty = filled
                entry_open = close
                for bar in batch.get("bars", []):
                    if bar.get("symbol") == self.symbol and bar.get("o") is not None:
                        entry_open = int(bar["o"])
                        break
                self.micro_entry_open = entry_open
                self.micro_peak = entry_open
            return []

        # Micro exit.
        if self.micro == "live":
            held = state.seq - self.micro_entry_seq
            if close > self.micro_peak:
                self.micro_peak = close
            chg = (close - self.micro_entry_open) * 10_000 // self.micro_entry_open
            trail = (self.micro_peak - close) * 10_000 // self.micro_peak
            if (chg >= TP_BP or chg <= -SL_BP or held >= MAX_HOLD_BARS
                    or (trail >= TRAIL_BP and chg > 0)):
                sell_qty = self.micro_qty
                if state.value(self.symbol, sell_qty) < self.min_notional:
                    sell_qty = min(self._qty_for_value(self.min_notional, close),
                                   pos_qty)
                self.micro = "idle"
                self.micro_qty = 0
                self.last_trade_seq = state.seq
                if sell_qty > 0:
                    return self._sell(sell_qty)
                return []
            return []

        # Refill: micro losses ate the cash reserve; trim the core so
        # micro trading (and the >=20 trades guardrail) never stalls.
        if (state.cash < REFILL_TRIGGER_CASH
                and pos_value > REFILL_MIN_POSITION):
            trim_qty = min(self._qty_for_value(REFILL_NOTIONAL, close), pos_qty)
            if trim_qty > 0:
                return self._sell(trim_qty)

        # Core: buy once, on the first tradable bar; retry until the
        # position is observed (a rejected buy leaves core_bought False).
        if not self.core_bought and pos_value < CORE_CONFIRM_VALUE:
            amount = CORE_NOTIONAL if state.cash >= CORE_NOTIONAL else state.cash
            if amount >= self.min_notional:
                return self._buy(amount)
            return []

        # Micro entry.
        if (self.core_bought and self.micro == "idle"
                and state.cash >= MICRO_NOTIONAL and len(self.closes) >= MIN_HISTORY_BARS):
            ret1 = self._ret_bp(1)
            ret3 = self._ret_bp(3)
            strong = ((ret1 is not None and ret1 > STRONG_RET1_BP)
                      or (ret3 is not None and ret3 > STRONG_RET3_BP))
            weak = (state.seq - self.last_trade_seq >= COOLDOWN_BARS
                    and ret1 is not None
                    and (ret1 > WEAK_RET1_BP or ret1 < -WEAK_REV_BP))
            if strong or weak:
                self.qty_before_micro = pos_qty
                self.micro_entry_seq = state.seq
                self.micro = "pending"
                return self._buy(MICRO_NOTIONAL)

        return []


BOT = Bot()
makefun_bars.run(BOT.on_batch, on_hello=BOT.on_hello)

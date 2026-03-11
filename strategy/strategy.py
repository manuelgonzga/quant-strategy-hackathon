import math

class Strategy:

    INTERVAL = 60
    FAST_EMA = 50
    SLOW_EMA = 200
    SUPER_MACRO = 300
    ATR_PERIOD = 14
    RSI_PERIOD = 14

    TAKE_PROFIT = 0.05
    STOP_LOSS   = 0.02
    BE_TRIGGER  = 0.012

    GLOBAL_STOP = 0.015
    RECOVERY_TIME = 2880
    POSITION_PCT = 0.03

    ENTRY_BUFFER = 1.015
    MAX_ATR_PCT = 0.008
    RSI_MAX = 60
    RSI_MIN = 45

    def __init__(self):
        self.step = 0
        self.hist = {}
        self.entry_price = {}
        self.initial_dump_done = False
        self.portfolio_peak = 0.0
        self.lockout_until = 0

    @staticmethod
    def _ema(data, n):
        if not data: return 0.0
        if len(data) <= n: return sum(data) / len(data)
        ema = sum(data[:n]) / n
        k = 2.0 / (n + 1)
        for v in data[n:]: ema += k * (v - ema)
        return ema

    def _get_rsi(self, pair):
        h = self.hist.get(pair, [])
        if len(h) < self.RSI_PERIOD + 1: return 50.0
        deltas = [h[i] - h[i-1] for i in range(-self.RSI_PERIOD, 0)]
        gains = sum([max(d, 0) for d in deltas]) / self.RSI_PERIOD
        losses = sum([max(-d, 0) for d in deltas]) / self.RSI_PERIOD
        if losses == 0: return 100.0
        rs = gains / losses
        return 100.0 - (100.0 / (1.0 + rs))

    def _get_atr_pct(self, pair):
        h = self.hist.get(pair, [])
        if len(h) < self.ATR_PERIOD + 1: return 0.0
        diffs = [abs(h[i] - h[i-1]) for i in range(-self.ATR_PERIOD, 0)]
        return (sum(diffs) / self.ATR_PERIOD) / h[-1]

    def on_data(self, md, bal):
        self.step += 1
        if self.step < self.lockout_until: return []

        actions = []
        fee = 0.0003
        current_p = {}
        for pair in ("token_1/fiat", "token_2/fiat"):
            tick = md.get(pair)
            if isinstance(tick, dict): current_p[pair] = float(tick["close"])

        p1, p2 = current_p.get("token_1/fiat", 0), current_p.get("token_2/fiat", 0)
        total_value = bal.get("fiat", 0.0) + (bal.get("token_1", 0.0) * p1) + (bal.get("token_2", 0.0) * p2)
        if total_value > self.portfolio_peak: self.portfolio_peak = total_value

        if not self.initial_dump_done:
            for pair in ("token_1/fiat", "token_2/fiat"):
                t = "token_1" if "token_1" in pair else "token_2"
                if bal.get(t, 0) > 1e-5: actions.append({"pair": pair, "side": "sell", "qty": bal[t]})
            self.initial_dump_done = True
            return actions

        if self.portfolio_peak > 0 and total_value < self.portfolio_peak * (1 - self.GLOBAL_STOP):
            for pair in ("token_1/fiat", "token_2/fiat"):
                t = "token_1" if "token_1" in pair else "token_2"
                if bal.get(t, 0) > 1e-5: actions.append({"pair": pair, "side": "sell", "qty": bal[t]})
            self.lockout_until = self.step + self.RECOVERY_TIME
            self.portfolio_peak = total_value
            return actions

        for pair, ep in list(self.entry_price.items()):
            t = "token_1" if "token_1" in pair else "token_2"
            price = current_p.get(pair, 0)
            if price > 0:
                sl = self.STOP_LOSS
                if price >= ep * (1 + self.BE_TRIGGER): sl = -0.001
                if price >= ep * (1 + self.TAKE_PROFIT) or price <= ep * (1 - sl):
                    actions.append({"pair": pair, "side": "sell", "qty": bal.get(t, 0)})
                    self.entry_price.pop(pair, None)

        if self.step % self.INTERVAL != 0: return actions

        for pair, p in current_p.items():
            if p > 0:
                buf = self.hist.setdefault(pair, [])
                buf.append(p)
                if len(buf) > self.SUPER_MACRO + 5: del buf[0]

        if len(self.entry_price) > 0: return actions

        alloc = bal.get("fiat", 0.0) * self.POSITION_PCT

        for pair in ("token_2/fiat", "token_1/fiat"):
            price = current_p.get(pair, 0)
            h = self.hist.get(pair, [])
            if len(h) < self.SUPER_MACRO: continue

            f, s = self._ema(h, self.FAST_EMA), self._ema(h, self.SLOW_EMA)
            sm = self._ema(h, self.SUPER_MACRO)
            rsi = self._get_rsi(pair)
            atr_pct = self._get_atr_pct(pair)

            if price > sm and f > s * self.ENTRY_BUFFER and \
               self.RSI_MIN < rsi < self.RSI_MAX and \
               atr_pct < self.MAX_ATR_PCT:
                
                qty = alloc / (price * (1 + fee))
                actions.append({"pair": pair, "side": "buy", "qty": qty})
                self.entry_price[pair] = price
                break

        return actions
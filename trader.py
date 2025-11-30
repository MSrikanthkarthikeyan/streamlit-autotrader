# trader.py
import time
from typing import List, Dict, Any, Optional

import numpy as np
from sklearn.linear_model import SGDClassifier


def compute_rsi(prices: np.ndarray, period: int = 14) -> float:
    if len(prices) < period + 1:
        return 50.0  # neutral
    deltas = np.diff(prices[-(period + 1):])
    gains = deltas[deltas > 0].sum()
    losses = -deltas[deltas < 0].sum()
    if losses == 0:
        return 70.0  # strong up
    rs = gains / losses
    return 100.0 - (100.0 / (1.0 + rs))


class SimpleTrader:
    """
    Hybrid Trader:
    - Uses ML (online logistic regression via SGDClassifier)
    - Plus technical indicators: SMA, RSI, breakout, volatility
    - Trades 1 share per signal.
    """

    def __init__(self, starting_cash: float = 10000.0):
        self.starting_cash = starting_cash
        self.cash = starting_cash
        self.position = 0
        self.avg_buy_price: Optional[float] = None

        self.history: List[Dict[str, float]] = []   # {time, price}
        self.trade_log: List[Dict[str, Any]] = []   # BUY/SELL records
        self.equity_curve: List[Dict[str, float]] = []  # {time, equity}

        # --- ML model (online) ---
        self.model = SGDClassifier(loss="log_loss")  # logistic regression
        self.scaler_mean = None
        self.scaler_std = None
        self.X_buffer: List[np.ndarray] = []
        self.y_buffer: List[int] = []
        self.classes_initialized = False
        self.last_features: Optional[np.ndarray] = None
        self.last_price: Optional[float] = None

    # ----------------- feature engineering -----------------
    def _build_features(self, prices: np.ndarray) -> np.ndarray:
        """
        Build a feature vector from price history:
        - short/long SMA diff
        - 1, 5, 10 period returns
        - RSI
        - volatility (std)
        - breakout position
        """
        if len(prices) < 20:
            # pad with zeros, model won't be trusted yet anyway
            return np.zeros(8, dtype=float)

        short = prices[-5:].mean()
        long = prices[-15:].mean()
        sma_diff = short - long

        ret1 = (prices[-1] - prices[-2]) / prices[-2]
        ret5 = (prices[-1] - prices[-6]) / prices[-6]
        ret10 = (prices[-1] - prices[-11]) / prices[-11]

        rsi = compute_rsi(prices, period=14)
        vol10 = prices[-10:].std()

        win_low = prices[-20:].min()
        win_high = prices[-20:].max()
        if win_high == win_low:
            breakout_pos = 0.0
        else:
            breakout_pos = (prices[-1] - win_low) / (win_high - win_low)

        feats = np.array([
            sma_diff,
            ret1,
            ret5,
            ret10,
            rsi,
            vol10,
            breakout_pos,
            prices[-1],
        ], dtype=float)

        return feats

    def _update_scaler(self, X: np.ndarray):
        if self.scaler_mean is None:
            self.scaler_mean = X.mean(axis=0)
            self.scaler_std = X.std(axis=0) + 1e-8
        else:
            # simple incremental update
            old_mean = self.scaler_mean
            old_std = self.scaler_std
            new_mean = X.mean(axis=0)
            new_std = X.std(axis=0) + 1e-8
            self.scaler_mean = 0.5 * old_mean + 0.5 * new_mean
            self.scaler_std = 0.5 * old_std + 0.5 * new_std

    def _scale(self, x: np.ndarray) -> np.ndarray:
        if self.scaler_mean is None:
            return x
        return (x - self.scaler_mean) / self.scaler_std

    # ----------------- core update -----------------
    def update(self, symbol: str, price: float) -> str:
        """
        Called every tick with the latest price.
        Returns action: "BUY", "SELL", "HOLD", etc.
        """
        ts = time.time()
        self.history.append({"time": ts, "price": float(price)})
        prices = np.array([h["price"] for h in self.history])

        # --- label previous step for ML ---
        if self.last_features is not None and self.last_price is not None:
            ret = (price - self.last_price) / self.last_price
            label = 1 if ret > 0 else 0  # 1 = up, 0 = down or flat
            self.X_buffer.append(self.last_features)
            self.y_buffer.append(label)

            # train when we have enough samples
            if len(self.X_buffer) >= 50:
                X = np.vstack(self.X_buffer)
                y = np.array(self.y_buffer)
                self._update_scaler(X)
                X_scaled = self._scale(X)

                if not self.classes_initialized:
                    self.model.partial_fit(X_scaled, y, classes=np.array([0, 1]))
                    self.classes_initialized = True
                else:
                    self.model.partial_fit(X_scaled, y)

                # keep buffer reasonably small
                self.X_buffer = self.X_buffer[-200:]
                self.y_buffer = self.y_buffer[-200:]

        # --- build features for current step ---
        feats = self._build_features(prices)
        self.last_features = feats
        self.last_price = price

        # ---------------- technical signals ----------------
        action = "HOLD"

        if len(prices) >= 15:
            short = prices[-5:].mean()
            long = prices[-15:].mean()
            trend_signal = np.sign(short - long)  # +1 up, -1 down, 0 flat

            rsi = compute_rsi(prices, period=14)
            if rsi < 35:
                rsi_signal = +1      # oversold → buy bias
            elif rsi > 65:
                rsi_signal = -1      # overbought → sell bias
            else:
                rsi_signal = 0

            win_low = prices[-20:].min() if len(prices) >= 20 else prices.min()
            win_high = prices[-20:].max() if len(prices) >= 20 else prices.max()
            breakout_signal = 0
            if win_high > win_low:
                pos = (prices[-1] - win_low) / (win_high - win_low)
                if pos > 0.8:
                    breakout_signal = +1   # near recent high
                elif pos < 0.2:
                    breakout_signal = -1  # near recent low

            # ---------------- ML prediction ----------------
            ml_score = 0.0
            if self.classes_initialized:
                x_scaled = self._scale(feats.reshape(1, -1))
                prob_up = float(self.model.predict_proba(x_scaled)[0, 1])
                ml_score = 2 * prob_up - 1  # map [0,1] -> [-1,1]
            else:
                prob_up = 0.5

            # ---------------- ensemble decision ----------------
            # weights
            w_ml = 0.6
            w_trend = 0.25
            w_rsi = 0.1
            w_breakout = 0.05

            ensemble_score = (
                w_ml * ml_score
                + w_trend * trend_signal
                + w_rsi * rsi_signal
                + w_breakout * breakout_signal
            )

            buy_threshold = 0.25
            sell_threshold = -0.25

            # BUY
            if ensemble_score > buy_threshold and self.position == 0:
                if self.cash >= price:
                    self.position = 1
                    self.avg_buy_price = price
                    self.cash -= price
                    action = "BUY"
                    self.trade_log.append({
                        "time": ts,
                        "symbol": symbol,
                        "type": "BUY",
                        "price": price,
                        "shares": 1
                    })

            # SELL
            elif ensemble_score < sell_threshold and self.position > 0:
                profit = (price - self.avg_buy_price) * self.position
                self.cash += price * self.position
                action = "SELL"
                self.trade_log.append({
                    "time": ts,
                    "symbol": symbol,
                    "type": "SELL",
                    "price": price,
                    "shares": self.position,
                    "profit": profit
                })
                self.position = 0
                self.avg_buy_price = None

        # ---------------- equity tracking ----------------
        equity = self.cash + (self.position * price)
        self.equity_curve.append({"time": ts, "equity": equity})

        return action

    # ---------------- stats ----------------
    def stats(self, price: float) -> Dict[str, Any]:
        realized = sum(t.get("profit", 0.0) for t in self.trade_log if t["type"] == "SELL")
        unrealized = 0.0
        if self.position > 0 and self.avg_buy_price is not None:
            unrealized = (price - self.avg_buy_price) * self.position

        total = realized + unrealized

        sells = [t for t in self.trade_log if t["type"] == "SELL"]
        profits = [t.get("profit", 0.0) for t in sells]
        total_trades = len(sells)
        wins = sum(1 for p in profits if p > 0)
        losses = sum(1 for p in profits if p < 0)
        win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
        avg_profit = (sum(profits) / total_trades) if total_trades > 0 else 0.0

        # max drawdown from equity curve
        max_dd = 0.0
        peak = float("-inf")
        for e in self.equity_curve:
            eq = e["equity"]
            if eq > peak:
                peak = eq
            dd = peak - eq
            if dd > max_dd:
                max_dd = dd

        return {
            "realized_profit": realized,
            "unrealized_profit": unrealized,
            "net_profit": total,
            "open_position": self.position,
            "avg_buy_price": self.avg_buy_price,
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "win_rate_percent": win_rate,
            "avg_profit_per_closed_trade": avg_profit,
            "max_drawdown": max_dd,
            "current_equity": self.equity_curve[-1]["equity"] if self.equity_curve else self.starting_cash,
        }

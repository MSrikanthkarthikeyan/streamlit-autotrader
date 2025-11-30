# data_service.py
import random
import time
import requests

API_KEY = "d4ludf9r01qr851qnmg0d4ludf9r01qr851qnmgg"
QUOTE_URL = "https://finnhub.io/api/v1/quote"

_last_price = None
_last_update = 0


def get_real_price(symbol="AAPL"):
    try:
        r = requests.get(QUOTE_URL, params={
            "symbol": symbol,
            "token": API_KEY
        }).json()
        px = r.get("c")
        return float(px) if px else None
    except:
        return None


def get_live_tick(symbol="AAPL"):
    global _last_price, _last_update

    now = time.time()

    # update anchor every 20 seconds
    if _last_price is None or now - _last_update > 20:
        anchor = get_real_price(symbol)
        if anchor:
            _last_price = anchor
        _last_update = now

    # fallback if real price missing
    if _last_price is None:
        _last_price = random.uniform(100, 400)

    # simulate movement
    _last_price += random.uniform(-0.15, 0.15)

    return round(_last_price, 4)

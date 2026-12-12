"""Currency conversion for the "one currency" requirement when the user asks for a
currency different from the local one (e.g. a US client wanting Bangalore pay in USD).

Uses the free, key-less Frankfurter API (European Central Bank reference rates).
If it fails, the brief stays in local currency and says so - we never guess a rate.
"""
from __future__ import annotations

import httpx

FX_URL = "https://api.frankfurter.app/latest"


def get_rate(from_ccy: str, to_ccy: str, timeout: float = 10.0,
             transport: httpx.BaseTransport | None = None) -> tuple[float | None, str]:
    """Return (rate, note). rate is None on failure."""
    from_ccy, to_ccy = from_ccy.upper(), to_ccy.upper()
    if from_ccy == to_ccy:
        return 1.0, ""
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, transport=transport) as c:
            r = c.get(FX_URL, params={"from": from_ccy, "to": to_ccy})
        r.raise_for_status()
        data = r.json()
        rate = float(data["rates"][to_ccy])
        return rate, f"Converted {from_ccy} to {to_ccy} at {rate:.6g} (ECB reference rate, {data.get('date', 'latest')})"
    except Exception as exc:  # noqa: BLE001
        return None, f"Currency conversion {from_ccy}->{to_ccy} unavailable ({type(exc).__name__}); reported in {from_ccy}"

"""What a run cost, from the tokens it used and a price table (``pricing/*.csv``: INR per 1M tokens).

Cost is an ESTIMATE and is reported as unknown (``None``), never as 0, whenever it cannot be worked out honestly:
no price for the model, tokens not reported, or reported only as a single total (a price needs the input/output split).

Formula (the OpenAI/Azure convention our model clients use: cached tokens are part of the input, reasoning tokens are part
of the output; for ``Anthropic`` rows cache reads are counted separately from input, as Anthropic reports them)::

    cost = ((input - cached) * input_price + cached * cached_price + output * output_price) / 1_000_000

A model with no cached price is billed at the input price for cached tokens. Tokens written to the cache (``--prompt-caching``) are
billed at the row's ``cache_write`` price (the input price if the row has none); in a trial's metrics the cached and written
tokens are PART of ``input_tokens``. Models with a long-context row are priced at the short row (a lower bound for long prompts).

``python3 -m harness.pricing <text>`` lists the table's models that contain ``text``.
"""

from __future__ import annotations

import csv
import difflib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRICE_FILE = ROOT / "pricing" / "azure_ai_pricing_nov2026.csv"
CURRENCY = "INR"
PER_TOKENS = 1_000_000


class PriceFileError(ValueError):
    """The price file is missing or malformed. The message names the file and the problem."""


@dataclass(frozen=True)
class ModelPrice:
    provider: str
    model: str  # as written in the table, without the star marker
    context: str  # "", "Short" or "Long"
    input: float
    cached_input: Optional[float]
    output: float
    cache_write: Optional[float] = None

    def to_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model, "context": self.context or None, "currency": CURRENCY,
                "per_tokens": PER_TOKENS, "input": self.input, "cached_input": self.cached_input, "output": self.output}


def normalise(name: str) -> str:
    """Lower case, star marker removed, spaces collapsed: how names are compared."""
    return re.sub(r"\s+", " ", (name or "").replace("★", " ")).strip().lower()


def _num(text: str) -> Optional[float]:
    text = (text or "").strip().replace(",", "")
    return float(text) if text and text not in ("—", "-") else None


def load_prices(path: Path | str = DEFAULT_PRICE_FILE) -> List[ModelPrice]:
    p = Path(path)
    try:
        rows = list(csv.DictReader(p.read_text(encoding="utf-8-sig").splitlines()))
    except OSError as e:
        raise PriceFileError(f"cannot read the price file {p}: {type(e).__name__}") from None
    need = ("provider", "model", "context", "input_inr_per_1M", "cached_input", "output")
    if not rows or any(c not in rows[0] for c in need):
        raise PriceFileError(f"{p} is not a price table: expected the columns {', '.join(need)}")
    out: List[ModelPrice] = []
    for i, r in enumerate(rows, start=2):
        try:
            inp, outp = _num(r["input_inr_per_1M"]), _num(r["output"])
            if inp is None or outp is None:
                raise ValueError("missing input or output price")
            out.append(ModelPrice(
                provider=r["provider"].strip(), model=re.sub(r"\s*★\s*", "", r["model"]).strip(),
                context=(r["context"] or "").strip(), input=inp, cached_input=_num(r["cached_input"]), output=outp,
                cache_write=_num(r.get("cache_write", "")),
            ))
        except ValueError as e:
            raise PriceFileError(f"{p} line {i}: {e}") from None
    return out


def find_price(name: Optional[str], prices: Iterable[ModelPrice]) -> Tuple[Optional[ModelPrice], str]:
    """``(price, note)``. ``price`` is None (and ``note`` says why) for no name, no match or an ambiguous match."""
    prices = list(prices)
    if not name or not name.strip():
        return None, "no model name to look up (the card has no model_id; pass --price-model)"
    key = normalise(name)
    hits = [p for p in prices if normalise(p.model) == key]
    if not hits:
        names = sorted({p.model for p in prices})
        near = [n for n in names if key in normalise(n) or normalise(n) in key]
        near += [n for n in difflib.get_close_matches(name, names, n=3, cutoff=0.6) if n not in near]
        hint = f" Similar: {', '.join(near[:5])}." if near else ""
        return None, f"no price for {name!r} in the price table.{hint}"
    short_or_only = [p for p in hits if p.context.lower() in ("", "short")]
    chosen = short_or_only or hits
    distinct = {(p.provider, p.input, p.cached_input, p.output) for p in chosen}
    if len(distinct) > 1:
        return None, f"{name!r} matches several different prices ({', '.join(sorted({p.provider for p in chosen}))}); be more specific"
    price = chosen[0]
    note = ""
    if any(p.context.lower() == "long" for p in hits):
        note = "long-context row ignored: the short-context price is used, so the estimate is a lower bound for long prompts"
    return price, note


def cost_of(price: Optional[ModelPrice], input_tokens: Optional[int], output_tokens: Optional[int],
            cached_input_tokens: Optional[int] = None, *, cache_write_tokens: Optional[int] = None,
            cached_in_input: Optional[bool] = None) -> Tuple[Optional[float], str]:
    """``(cost in INR or None, why it is unknown)``.

    ``cached_in_input``: are the cached and cache-written tokens part of ``input_tokens``? None = decide by provider (Anthropic's own
    usage report keeps them apart; everyone else includes them). Our own clients always include them: pass True for a trial's metrics."""
    if price is None:
        return None, "no price"
    if input_tokens is None or output_tokens is None:
        return None, "tokens not reported with an input/output split"
    cached = cached_input_tokens or 0
    written = cache_write_tokens or 0
    cached_price = price.cached_input if price.cached_input is not None else price.input
    write_price = price.cache_write if price.cache_write is not None else price.input
    if cached < 0 or written < 0:
        return None, "negative cached tokens: cost not worked out"
    included = (price.provider.strip().lower() != "anthropic") if cached_in_input is None else cached_in_input
    if not included:
        # Anthropic reports cache reads and writes SEPARATELY from input_tokens (they are not a part of it)
        cost = (input_tokens * price.input + cached * cached_price + written * write_price + output_tokens * price.output) / PER_TOKENS
        return cost, ""
    if cached + written > input_tokens:
        return None, "cached tokens exceed the input tokens (a different counting convention): cost not worked out"
    cost = ((input_tokens - cached - written) * price.input + cached * cached_price + written * write_price
            + output_tokens * price.output) / PER_TOKENS
    return cost, ""


def trial_cost(price: Optional[ModelPrice], metrics) -> Optional[float]:
    """Cost of one trial from its ``Metrics`` (None = unknown)."""
    return cost_of(price, metrics.input_tokens, metrics.output_tokens, metrics.cached_input_tokens,
                   cache_write_tokens=getattr(metrics, "cache_write_tokens", None), cached_in_input=True)[0]


def main(argv: List[str]) -> int:
    text = normalise(" ".join(argv))
    prices = load_prices()
    shown = [p for p in prices if text in normalise(p.model) or text in normalise(p.provider)]
    for p in shown:
        print(f"{p.provider:<22} {p.model:<30} {p.context or '-':<6} in {p.input:>9} cached {p.cached_input if p.cached_input is not None else '-':>8} out {p.output:>9}  (INR per 1M tokens)")
    print(f"{len(shown)} of {len(prices)} models", file=sys.stderr)
    return 0 if shown else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

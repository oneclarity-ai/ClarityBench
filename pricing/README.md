# Price table

`azure_ai_pricing_nov2026.csv` is a **price list** the benchmark uses to estimate what a run cost. It is not a bill and not a quote.

* **Unit:** INR (Indian rupees) per 1 million tokens.
* **Basis:** Azure AI model prices, Global Standard pay-as-you-go, region eastus, taken from the Azure Retail Prices API on 2026-11-19.
* **Columns:** `tier, provider, model, context, input_inr_per_1M, cached_input, output, cache_write, inr_per_1M_in_plus_0.5M_out`.

## Where it is used

`harness/pricing.py` reads this file by default. When you grade a run, `run_eval.py grade` writes `cost_inr_*` fields into `summary.json`
(cost per trial, in total, and per correct answer), and `run_eval.py compare` prints the same costs for two runs. Each summary records
which price file and which prices it used, so a cost figure can always be traced.

Cost is **an estimate** and is reported as *unknown* (never 0) when it cannot be worked out honestly: no price for the model, tokens not
reported, or reported only as one total without an input/output split.

## Notes

* **Prices change.** Update the file, or pass `--price-file your_prices.csv` (same columns), when they do.
* **Long prompts.** Models that have a "Long" context row are priced at the "Short" (or only) row, so for long prompts the estimate is a lower bound.
* **`claude-sonnet-5-5` is an estimate.** It is one row added by hand: about 186 INR per 1M input tokens and 930 INR per 1M output tokens, with
  cache reads at 0.1 times the input price and cache writes at 1.25 times. Azure bills Claude models in "consumption units", so treat this row as a
  working estimate, not a published list price. For Anthropic models the cache-read tokens are counted **separately** from input
  (the opposite of the OpenAI convention); `harness/pricing.py` knows this.
* **Not in this file:** any model that you call through its own provider instead of Azure. Use `--price-file` with your own table in the same columns for those.
* `python3 -m harness.pricing <text>` lists the models in the table whose name contains `<text>`.

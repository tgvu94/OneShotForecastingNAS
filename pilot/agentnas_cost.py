"""The LLM cost of an AgentNAS run (Survey/experiments/llmsearch-plan.md).

    python -m pilot.agentnas_cost results/agentnas/<setting>

PRICE is in dollars for one million tokens (input, output), from the price list of the provider.
"""
PRICE = {
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-haiku-4-5": (1.0, 5.0),
}


def dollars(model, input_tokens, output_tokens):
    price_in, price_out = PRICE[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1e6

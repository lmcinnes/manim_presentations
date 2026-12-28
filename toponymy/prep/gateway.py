"""Settings for the LLM gateway used by the agent experiments and the gateway namer.

The gateway speaks the OpenAI and Anthropic APIs under one base URL (an Azure API Management front end) and wants its
key in an `api-key` header. Nothing about it is hard-coded: set TIMC_GATEWAY_URL (for example
https://<gateway-host>/inference) and APIM_TIMC_KEY in the environment, or put them in the dotenv file named by
TIMC_ENV_FILE (default ~/.config/timc/env). Never print the key.
"""

import os
from pathlib import Path


def load_settings():
    from dotenv import load_dotenv

    load_dotenv(os.environ.get("TIMC_ENV_FILE", Path.home() / ".config/timc/env"))
    if "TIMC_GATEWAY_URL" not in os.environ or "APIM_TIMC_KEY" not in os.environ:
        raise SystemExit("Set TIMC_GATEWAY_URL and APIM_TIMC_KEY (see prep/gateway.py)")


def base_url(route=""):
    """The gateway's base URL, optionally with a route such as 'anthropic' or 'openai/v1'."""
    load_settings()
    base = os.environ["TIMC_GATEWAY_URL"].rstrip("/")
    return f"{base}/{route}" if route else base


def headers():
    load_settings()
    return {"api-key": os.environ["APIM_TIMC_KEY"]}

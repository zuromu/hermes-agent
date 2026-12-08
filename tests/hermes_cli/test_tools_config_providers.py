"""Regression for #165860: the provider picker must default to the configured provider.

The env-var fallback in ``_detect_active_provider_index`` used to fire on an earlier
row that merely had its API key set, shadowing the row the user actually selected.
"""

from hermes_cli import tools_config


def _web_row(name: str, backend: str, env_var: str) -> dict:
    return {"name": name, "web_backend": backend, "env_vars": [{"key": env_var, "prompt": name}]}


def test_detect_active_provider_index_picks_configured_row_over_earlier_ready_row(monkeypatch):
    monkeypatch.setattr(
        tools_config,
        "get_env_value",
        lambda key: "set" if key in {"FIRECRAWL_API_KEY", "TAVILY_API_KEY"} else "",
    )

    providers = [
        _web_row("Firecrawl", "firecrawl", "FIRECRAWL_API_KEY"),
        _web_row("Tavily", "tavily", "TAVILY_API_KEY"),
    ]
    config = {"web": {"backend": "tavily"}}

    assert tools_config._detect_active_provider_index(providers, config) == 1


def test_detect_active_provider_index_falls_back_to_first_ready_row(monkeypatch):
    """With no configured row, the env-var heuristic still picks the first ready row."""
    monkeypatch.setattr(
        tools_config,
        "get_env_value",
        lambda key: "set" if key == "FIRECRAWL_API_KEY" else "",
    )

    providers = [
        _web_row("Firecrawl", "firecrawl", "FIRECRAWL_API_KEY"),
        _web_row("Tavily", "tavily", "TAVILY_API_KEY"),
    ]
    config = {"web": {"backend": ""}}

    assert tools_config._detect_active_provider_index(providers, config) == 0

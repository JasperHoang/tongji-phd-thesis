"""Select a declared geology provider without changing legacy cases."""
from pathlib import Path


def load_geology(config: dict, config_path: Path | str | None = None):
    provider = config.get("geology", {}).get("provider", "notebook31")
    if provider == "notebook31":
        from geology import FrozenGeology
        return FrozenGeology(config, config_path)
    if provider == "mapped_notebook31":
        from mapped_geology import MappedLayerGeology
        return MappedLayerGeology(config, config_path)
    if provider == "tabulated_layered":
        from tabulated_geology import TabulatedLayerGeology
        return TabulatedLayerGeology(config, config_path)
    if provider == "b106_native_frozen":
        from b106_geology import B106Geology
        return B106Geology(config, config_path)
    if provider == "b106_vertical_hold_extended_parent":
        from b106_extended_geology import ExtendedB106Geology
        return ExtendedB106Geology(config, config_path)
    raise ValueError(f"Unknown geology provider: {provider}")

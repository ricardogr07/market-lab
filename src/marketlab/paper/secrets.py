from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from marketlab.config import ExperimentConfig
from marketlab.env import load_env_file


@runtime_checkable
class PaperSecretProvider(Protocol):
    def get(self, name: str) -> str | None: ...


@runtime_checkable
class AzureKeyVaultSecretClient(Protocol):
    def get_secret(self, name: str) -> Any: ...


@dataclass(slots=True)
class EnvironmentPaperSecretProvider:
    load_env: bool = True

    def __post_init__(self) -> None:
        if self.load_env:
            load_env_file()

    def get(self, name: str) -> str | None:
        value = os.environ.get(name, "").strip()
        if value == "":
            return None
        return value


def _key_vault_secret_name(name: str) -> str:
    normalized = name.strip().replace("_", "-")
    if normalized == "":
        raise ValueError("Azure Key Vault secret names must not be empty.")
    return normalized


def _build_azure_key_vault_secret_client(vault_url: str) -> AzureKeyVaultSecretClient:
    try:
        from azure.identity import DefaultAzureCredential
        from azure.keyvault.secrets import SecretClient
    except ImportError as exc:  # pragma: no cover - depends on the optional Azure extra.
        raise RuntimeError(
            "Azure Key Vault secrets require the 'azure' optional dependency. "
            "Install MarketLab with `.[azure]`."
        ) from exc
    return SecretClient(
        vault_url=vault_url,
        credential=DefaultAzureCredential(exclude_interactive_browser_credential=True),
    )


class AzureKeyVaultPaperSecretProvider:
    """Resolve paper-secret environment names from an Azure Key Vault."""

    def __init__(
        self,
        vault_url: str,
        *,
        client: AzureKeyVaultSecretClient | None = None,
    ) -> None:
        normalized_url = vault_url.strip().rstrip("/")
        if normalized_url == "":
            raise ValueError("Azure Key Vault vault_url must not be empty.")
        self._client = client or _build_azure_key_vault_secret_client(normalized_url)

    def get(self, name: str) -> str | None:
        try:
            secret = self._client.get_secret(_key_vault_secret_name(name))
        except Exception as exc:
            if isinstance(exc, FileNotFoundError) or type(exc).__name__ == "ResourceNotFoundError":
                return None
            raise
        value = getattr(secret, "value", secret)
        normalized = str(value or "").strip()
        return normalized or None


def build_paper_secret_provider(config: ExperimentConfig) -> PaperSecretProvider:
    """Construct the configured secret provider without contacting Azure eagerly."""

    backend = config.paper.azure.secret_backend
    if backend == "environment":
        return EnvironmentPaperSecretProvider()
    if backend == "key_vault":
        return AzureKeyVaultPaperSecretProvider(config.paper.azure.key_vault_url)
    raise ValueError(f"Unsupported paper secret backend: {backend}")


def resolve_paper_secret(
    name: str,
    *,
    secret_provider: PaperSecretProvider | None = None,
) -> str | None:
    if secret_provider is not None:
        value = secret_provider.get(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    value = os.environ.get(name, "").strip()
    if value == "":
        return None
    return value


def require_paper_secret(
    name: str,
    *,
    secret_provider: PaperSecretProvider | None = None,
) -> str:
    value = resolve_paper_secret(name, secret_provider=secret_provider)
    if value is None:
        raise RuntimeError(f"{name} is required.")
    return value

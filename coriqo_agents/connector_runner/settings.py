"""Runner settings, read from a local JSON file and environment only.

Nothing here comes from Coriqo. The customer pins each source's image digest and keeps its
credentials in a local file or environment variable; a job names a source and an image and the
runner refuses any pair this file does not list.

    {
      "base_url": "https://app.coriqo.example", "tenant": "acme",
      "device_key": "/keys/device.pem", "state_dir": "/state", "host_label": "ledger-vm-1",
      "network": "bridge", "memory": "512m", "pull_policy": "missing",
      "sources": {
        "<source id from Coriqo>": {
          "image": "airbyte/source-postgres@sha256:<64 hex>",
          "config_file": "/config/postgres.json",       // or "config_env": "SRC_PG_JSON"
          "public_keys": ["schema"]                     // optional: non-secret keys Coriqo may add
        }
      },
      "kubernetes": {                                   // optional: read Kubernetes RBAC for the agents Coriqo names
        "kubeconfig": "/config/kube-readonly.json",     // a path on this machine; never sent to Coriqo
        "cluster_label": "prod-eu-1"                    // the name Coriqo shows, as typed
      },
      "ldap": {                                         // optional: read Active Directory groups (pip install 'coriqo-agents[ldap]')
        "server": "ldaps://dc1.corp.example:636",       // LDAPS, or ldap:// with "starttls": true; never a plain bind
        "base_dn": "DC=corp,DC=example", "bind_dn": "CN=coriqo-ro,OU=Service,DC=corp,DC=example",
        "bind_password_env": "CORIQO_LDAP_PASSWORD",    // or bind_password_file; the password never leaves this machine
        "directory_label": "corp.example"               // the name Coriqo shows, as typed
      },
      "vault": {                                        // optional: read HashiCorp Vault policies for the auth roles Coriqo names
        "address": "https://vault.corp.example:8200",   // https only; sent to Coriqo only as a hash
        "token_file": "/config/vault-readonly.token",   // or "token_env": "VAULT_READ_TOKEN"; a read-only token, never sent to Coriqo
        "ca_file": "/config/vault-ca.pem",              // optional CA bundle; TLS is always verified
        "cluster_label": "vault-prod"                   // the name Coriqo shows, as typed
      }
    }
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from .docker_driver import PULL_POLICIES, parse_image
from .errors import ConnectorError


class SettingsError(ConnectorError):
    """The settings file is missing something; the message says what to add."""


@dataclass(frozen=True)
class SourceSetup:
    source_id: str
    image: str
    config_file: Optional[str] = None
    config_env: Optional[str] = None
    public_keys: tuple[str, ...] = ()  # config_public keys this customer allows; empty means config_public is ignored

    def load_config(self, environ: Mapping[str, str]) -> dict[str, Any]:
        """Connection settings and credentials for this source, from this machine only."""
        try:
            if self.config_env:
                raw = environ.get(self.config_env)
                if raw is None:
                    raise SettingsError(f"Source {self.source_id}: the environment variable {self.config_env} is not set on this runner.")
            elif self.config_file:
                raw = Path(self.config_file).read_text(encoding="utf-8")
            else:
                raise SettingsError(f"Source {self.source_id}: set config_file or config_env in the runner settings.")
            value = json.loads(raw)
        except OSError:
            raise SettingsError(f"Source {self.source_id}: the config file {self.config_file} could not be read.") from None
        except ValueError:
            raise SettingsError(f"Source {self.source_id}: the connection settings are not valid JSON.") from None
        if not isinstance(value, dict):
            raise SettingsError(f"Source {self.source_id}: the connection settings must be a JSON object.")
        return value


@dataclass(frozen=True)
class K8sSetup:
    """Kubernetes RBAC read (AE-9a). The kubeconfig path stays on this machine; `cluster_label` is shown in Coriqo as
    typed, never as verified."""
    kubeconfig: str
    cluster_label: str
    context: Optional[str] = None


@dataclass(frozen=True)
class LdapSetup:
    """Active Directory or LDAP group read (AE-9b). The server address, the bind account and its password stay on this machine;
    `directory_label` is shown in Coriqo as typed, never as verified. The password is named by `bind_password_env` (an
    environment variable), `bind_password_file` (a path) or, last, `bind_password` in this file."""
    server: str
    base_dn: str
    bind_dn: str
    directory_label: str
    starttls: bool = False
    ca_file: Optional[str] = None
    bind_password_env: Optional[str] = None
    bind_password_file: Optional[str] = None
    bind_password: Optional[str] = field(default=None, repr=False)

    def password(self, environ: Mapping[str, str]) -> str:
        """The bind password from this machine only; the message never holds it."""
        try:
            if self.bind_password_env:
                value = environ.get(self.bind_password_env)
            elif self.bind_password_file:
                value = Path(self.bind_password_file).read_text(encoding="utf-8").rstrip("\r\n")
            else:
                value = self.bind_password
        except OSError:
            raise SettingsError("ldap: the bind_password_file named in the runner settings could not be read.") from None
        if not value:
            raise SettingsError("ldap: the bind password is not available on this runner. Set bind_password_env (and the variable), "
                                "bind_password_file or bind_password.")
        return value


@dataclass(frozen=True)
class VaultSetup:
    """HashiCorp Vault policy read (AE-9c). The address, token file and CA path stay on this machine; `cluster_label` is shown
    in Coriqo as typed, never as verified."""
    address: str
    cluster_label: str
    token_file: Optional[str] = None
    token_env: Optional[str] = None
    ca_file: Optional[str] = None


@dataclass(frozen=True)
class RunnerSettings:
    base_url: str
    tenant: str
    device_key: Path
    state_dir: Path
    sources: dict[str, SourceSetup] = field(default_factory=dict)
    host_label: str = ""
    docker_bin: str = "docker"
    network: str = "bridge"
    memory: str = "512m"
    pull_policy: str = "missing"
    ca_bundle: Optional[str] = None
    batch_rows: int = 500
    batch_bytes: int = 4 * 1024 * 1024
    min_poll_seconds: float = 5.0
    breaker_failures: int = 3
    breaker_cooldown_s: float = 900.0
    http_timeout_s: float = 30.0
    kubernetes: Optional[K8sSetup] = None
    ldap: Optional[LdapSetup] = None
    vault: Optional[VaultSetup] = None

    @classmethod
    def load(cls, path: str | os.PathLike[str], environ: Mapping[str, str] = os.environ) -> "RunnerSettings":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError:
            raise SettingsError(f"The runner settings file {path} could not be read.") from None
        except ValueError:
            raise SettingsError(f"The runner settings file {path} is not valid JSON.") from None
        if not isinstance(raw, dict):
            raise SettingsError("The runner settings file must hold a JSON object.")
        env = {k: environ[k] for k in ("CORIQO_BASE_URL", "CORIQO_TENANT", "CORIQO_DEVICE_KEY", "CORIQO_STATE_DIR") if k in environ}
        raw = {**raw, **{k.removeprefix("CORIQO_").lower(): v for k, v in env.items()}}
        for need in ("base_url", "tenant", "device_key", "state_dir"):
            if not raw.get(need):
                raise SettingsError(f"Add {need} to the runner settings (or set CORIQO_{need.upper()}).")
        if not str(raw["base_url"]).startswith("https://") and not os.environ.get("CORIQO_ALLOW_HTTP"):
            raise SettingsError("base_url must start with https://. The runner sends signed results and sometimes rows; it does not use plain HTTP.")
        sources = {}
        for sid, entry in (raw.get("sources") or {}).items():
            if not isinstance(entry, dict) or not entry.get("image"):
                raise SettingsError(f"Source {sid}: add image, written repository@sha256:<64 hex characters>.")
            if entry.get("public_keys") is not None and not isinstance(entry["public_keys"], list):
                raise SettingsError(f"Source {sid}: public_keys must be a list of key names.")
            parse_image(entry["image"])  # refuses a tag-only reference with the reason
            sources[str(sid)] = SourceSetup(str(sid), entry["image"], entry.get("config_file"), entry.get("config_env"),
                                   tuple(str(k) for k in (entry.get("public_keys") or [])))
        if raw.get("pull_policy", "missing") not in PULL_POLICIES:
            raise SettingsError(f"pull_policy must be one of {', '.join(PULL_POLICIES)}.")
        known = {k: raw[k] for k in (
            "host_label", "docker_bin", "network", "memory", "pull_policy", "ca_bundle", "batch_rows", "batch_bytes",
            "min_poll_seconds", "breaker_failures", "breaker_cooldown_s", "http_timeout_s") if k in raw}
        k8s = raw.get("kubernetes")
        if k8s is not None:
            if not isinstance(k8s, dict) or not k8s.get("kubeconfig") or not str(k8s.get("cluster_label") or "").strip():
                raise SettingsError("kubernetes needs kubeconfig (a path on this machine) and cluster_label (the name Coriqo shows).")
            known["kubernetes"] = K8sSetup(str(k8s["kubeconfig"]), str(k8s["cluster_label"]).strip()[:80],
                                           str(k8s["context"]) if k8s.get("context") else None)
        if raw.get("ldap") is not None:
            known["ldap"] = _ldap_setup(raw["ldap"])
        vault = raw.get("vault")
        if vault is not None:
            if not isinstance(vault, dict) or not str(vault.get("address") or "").startswith("https://") \
                    or not str(vault.get("cluster_label") or "").strip() or bool(vault.get("token_file")) == bool(vault.get("token_env")):
                raise SettingsError("vault needs address (https://), cluster_label (the name Coriqo shows) and exactly one of "
                                    "token_file (a path on this machine) or token_env (an environment variable).")
            known["vault"] = VaultSetup(str(vault["address"]), str(vault["cluster_label"]).strip()[:80],
                                        str(vault["token_file"]) if vault.get("token_file") else None,
                                        str(vault["token_env"]) if vault.get("token_env") else None,
                                        str(vault["ca_file"]) if vault.get("ca_file") else None)
        return cls(str(raw["base_url"]), str(raw["tenant"]), Path(raw["device_key"]), Path(raw["state_dir"]), sources, **known)


def _ldap_setup(raw: Any) -> LdapSetup:
    """The `ldap` block of the settings file, or a SettingsError that says what to add. A plain bind to a host that is not this
    machine is refused here, before any poll declares the capability."""
    from .ldap_read import LdapConfigError, check_transport
    need = ("server", "base_dn", "bind_dn", "directory_label")
    if not isinstance(raw, dict) or any(not str(raw.get(k) or "").strip() for k in need):
        raise SettingsError("ldap needs server (ldaps://host:636), base_dn, bind_dn (a read-only account) and directory_label (the "
                            "name Coriqo shows), plus bind_password_env, bind_password_file or bind_password.")
    if not any(raw.get(k) for k in ("bind_password_env", "bind_password_file", "bind_password")):
        raise SettingsError("ldap: add bind_password_env (the name of an environment variable), bind_password_file or bind_password.")
    starttls = raw.get("starttls", False)
    if not isinstance(starttls, bool):
        raise SettingsError("ldap.starttls must be true or false.")
    try:
        check_transport(str(raw["server"]), starttls)
    except LdapConfigError as exc:
        raise SettingsError(f"ldap: {exc}") from None
    return LdapSetup(str(raw["server"]).strip(), str(raw["base_dn"]).strip(), str(raw["bind_dn"]).strip(),
                     str(raw["directory_label"]).strip()[:80], starttls, str(raw["ca_file"]) if raw.get("ca_file") else None,
                     str(raw["bind_password_env"]) if raw.get("bind_password_env") else None,
                     str(raw["bind_password_file"]) if raw.get("bind_password_file") else None,
                     str(raw["bind_password"]) if raw.get("bind_password") else None)

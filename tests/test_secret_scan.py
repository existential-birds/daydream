"""Fail-closed record egress secret gate (issue #981 M9/M11/M13)."""

import json

from daydream.secret_scan import contains_blocking_secret

TEMPLATES = (
    'SORT_KEY = "created_at"', "PRIMARY_KEY = 'id'", "AUTH=none", "API_TOKEN=${API_TOKEN}",
    "PARTITION_KEY = event.get('pk')", 'FEATURE_FLAG_OVERRIDE_KEY = "override_flag"',
    'return f"{cfg.DB_USER}:{cfg.DB_PASSWORD}@{cfg.DB_HOST}:{cfg.DB_PORT}/{cfg.DB_NAME}"',
    'DSN = f"postgresql://{cfg.DB_USER}:{cfg.DB_PASSWORD}@{cfg.DB_HOST}:{cfg.DB_PORT}/{cfg.DB_NAME}"',
    'REMOTE = f"https://{cfg.GH_USER}:{cfg.GH_PASSWORD}@github.com/{o}/{r}.git"',
    'url = "https://{user}:{password}@registry.example.com/simple"',
    "https://user:[REDACTED_PASSWORD]@github.com/o/r.git",
)
SECRETS = (
    'token = "ghp_canaryfake123"', 'aws_key = "AKIAIOSFODNN7EXAMPLE"', 'openai = "sk-abcdef1234567890"',
    'jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"',
    'url = "https://api.example.com/v1/x?token=s3cr3tvalue"', 'remote = "https://x-access-token@github.com/o/r"',
    "deploy:s3cr3tvalue@host.example.com:/srv/app", "postgresql://real:s3cr3tvalue@db.example.com:5432/app",
    "https://user:s3cr3tvalue@example.com/x",
    "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzk4OcQ+wgUjOtOOg=\n"
    "-----END RSA PRIVATE KEY-----",
)


def test_only_value_shaped_credentials_block_egress() -> None:
    """Templates, name heuristics and redaction markers pass; every credential shape blocks alone."""
    assert not contains_blocking_secret(json.dumps({"config": "\n".join(TEMPLATES)}))
    for secret in SECRETS:
        assert contains_blocking_secret(json.dumps({"evidence": {"lines": ["clean", secret]}})), secret
    # Keys are scanned in the serialized text, not only decoded values.
    assert contains_blocking_secret(json.dumps({SECRETS[0]: "value"}))

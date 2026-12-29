🌐 Language: **English** | [Español](es/MIGRATION_0.6.md)

# Migrating to 0.6.0

> `0.6.0` has not been released yet. This guide covers the upgrade from `0.5.x` and lists the
> breaking changes already merged for that release.

## The `webhook` extra is removed

The `webhook` extra was deprecated in `0.5.0`
([#273](https://github.com/GustavoBaranda/chatflow-agent/issues/273)) and is removed in `0.6.0`
([#288](https://github.com/GustavoBaranda/chatflow-agent/issues/288)). It installed the same
packages as `whatsapp`: `fastapi` and `uvicorn`.

Only the installation shortcut is removed. `WhatsAppChannel`, your own webhooks, and
`examples/webhook_api_service.py` work as before.

Replace `pip install "chatflow-agent[webhook]"` with the command for your case:

- For `WhatsAppChannel`: `pip install "chatflow-agent[whatsapp]"`
- For a custom FastAPI service: `pip install chatflow-agent fastapi uvicorn`
- For `examples/webhook_api_service.py`: `pip install chatflow-agent starlette uvicorn`

Also check `requirements.txt`, `pyproject.toml`, and Dockerfiles. With the old extra, `pip`
does not fail: it prints a warning and installs `chatflow-agent` without `fastapi` and
`uvicorn`. In a new environment, the problem appears only when your service starts and cannot
import them.

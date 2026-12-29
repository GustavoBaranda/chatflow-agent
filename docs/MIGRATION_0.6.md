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

## SQLite errors are `SessionStorageError`

Before `0.6.0`, a failed SQLite operation, such as a database that stays locked or a corrupted
file, raised a plain `sqlite3` error. `except ChatFlowError` did not catch it. Now
`SQLiteSessionStore` raises `SessionStorageError`, a `ChatFlowError`
([#322](https://github.com/GustavoBaranda/chatflow-agent/issues/322)):

```python
from chatflow_agent import SessionStorageError

try:
    response = await runner.run_async(session_id, text)
except SessionStorageError as err:
    print(f"Session storage failed: {err}")
```

Existing `except sqlite3.OperationalError` and `except sqlite3.DatabaseError` handlers keep
working, because the new error is also an instance of the original `sqlite3` class. The
original error is available as `__cause__`.

Check your code in these cases:

- An `except ChatFlowError` placed before an `except sqlite3.Error` now catches these errors
  first.
- Code that compares the exact type (`type(err) is sqlite3.OperationalError`) no longer
  matches.
- The class name in logs changes, for example to `SessionStorageOperationalError`. Update
  alerts that search for the old name.

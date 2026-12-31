🌐 Idioma: [English](../MIGRATION_0.6.md) | **Español**

# Migrar a 0.6.0

> `0.6.0` todavía no se ha publicado. Esta guía cubre la actualización desde `0.5.x` y reúne los
> cambios incompatibles ya fusionados para esa versión.

## Se elimina el extra `webhook`

El extra `webhook` quedó deprecado en `0.5.0`
([#273](https://github.com/GustavoBaranda/chatflow-agent/issues/273)) y se elimina en `0.6.0`
([#288](https://github.com/GustavoBaranda/chatflow-agent/issues/288)). Instalaba los mismos
paquetes que `whatsapp`: `fastapi` y `uvicorn`.

Solo se elimina el atajo de instalación. `WhatsAppChannel`, tus propios webhooks y
`examples/webhook_api_service.py` funcionan igual que antes.

Sustituye `pip install "chatflow-agent[webhook]"` por el comando que corresponda a tu caso:

- Para `WhatsAppChannel`: `pip install "chatflow-agent[whatsapp]"`
- Para un servicio FastAPI propio: `pip install chatflow-agent fastapi uvicorn`
- Para `examples/webhook_api_service.py`: `pip install chatflow-agent starlette uvicorn`

Revisa también `requirements.txt`, `pyproject.toml` y tus Dockerfiles. Con el extra anterior,
`pip` no falla: muestra una advertencia e instala `chatflow-agent` sin `fastapi` ni `uvicorn`.
En un entorno nuevo, el problema solo aparece cuando tu servicio arranca y no puede
importarlos.

## Los errores de SQLite son `SessionStorageError`

Antes de `0.6.0`, una operación fallida de SQLite, como una base que sigue bloqueada o un
archivo dañado, lanzaba un error de `sqlite3`. `except ChatFlowError` no lo capturaba. Ahora
`SQLiteSessionStore` lanza `SessionStorageError`, que es un `ChatFlowError`
([#322](https://github.com/GustavoBaranda/chatflow-agent/issues/322)):

```python
from chatflow_agent import SessionStorageError

try:
    response = await runner.run_async(session_id, text)
except SessionStorageError as err:
    print(f"Falló el almacenamiento de la sesión: {err}")
```

Los manejadores existentes `except sqlite3.OperationalError` y `except sqlite3.DatabaseError`
siguen funcionando, porque el error nuevo también es una instancia de la clase original de
`sqlite3`. El error original está disponible en `__cause__`.

Revisa tu código en estos casos:

- Un `except ChatFlowError` colocado antes de un `except sqlite3.Error` ahora captura primero
  estos errores.
- El código que compara el tipo exacto (`type(err) is sqlite3.OperationalError`) deja de
  coincidir.
- El nombre de la clase en los logs cambia, por ejemplo a `SessionStorageOperationalError`.
  Actualiza las alertas que busquen el nombre anterior.

## `WhatsAppChannel` ignora los mensajes de otro número

Antes de `0.6.0`, un canal procesaba todos los mensajes que recibía, incluso los enviados a otro
número de empresa, y respondía desde el suyo. Ahora, cuando el canal tiene un `phone_number_id` y
el cambio del webhook indica otro distinto, sus mensajes se ignoran con una advertencia
([#370](https://github.com/GustavoBaranda/chatflow-agent/issues/370)).

Si usas un solo canal para dos números, deja de responder en el segundo. Crea un canal, un
`Runner` y un almacén de sesión por número, y entrega los eventos de cada número a su propio
canal, por ejemplo con una [URL de callback por número](https://developers.facebook.com/documentation/business-messaging/whatsapp/webhooks/override/).

Nada cambia cuando el canal no tiene `phone_number_id` o el evento no lo incluye.

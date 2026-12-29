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

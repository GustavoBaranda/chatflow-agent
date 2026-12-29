🌐 Idioma: [English](../MIGRATION_0.5.md) | **Español**

# Migrar a 0.5.0

> Esta guía cubre la actualización de `0.4.x` a `0.5.0`. Las versiones `0.5.x` posteriores se
> describen en el [registro de cambios](../../CHANGELOG.md): `0.5.1` exige `model` en un `Agent`
> con un `provider` que no sea Gemini o con un `base_url`, `0.5.2` cambia varios caminos de
> error y `0.5.3` hace que `Runner.run()` espere los turnos encolados con `spawn_turn()`. Ninguna
> elimina ni renombra una API pública.

## Agotar las iteraciones de herramientas lanza `MaxIterationsError`

En 0.4.x, alcanzar `max_tool_iterations` guardaba un mensaje interno como
respuesta del modelo y lo devolvía en `AgentResponse.content`. En 0.5.0, este
resultado lanza `MaxIterationsError` tras restaurar el historial, el agente
activo y los metadatos previos al turno. Los efectos de las herramientas ya
ejecutadas persisten.

Sustituye las comparaciones con el antiguo mensaje por un manejador de la
excepción. `agent_name`, `max_tool_iterations` y `tool_calls_executed` identifican
el agente, el límite y los nombres de las herramientas ejecutadas.

```python
from chatflow_agent import MaxIterationsError

try:
    reply = (await runner.run_async(session_id, text)).content
except MaxIterationsError:
    reply = "No pude completar la solicitud. Inténtalo de nuevo."
```

Usa un entero de al menos 1 para `max_tool_iterations` y de al menos 0 para
`max_handoffs_per_turn`. Los booleanos y los valores no enteros lanzan
`ConfigurationError`. Con un límite de 0 se desactivan las transferencias.

Telegram y WhatsApp manejan el error con su `fallback_message` configurado.
La CLI muestra el error y continúa leyendo la entrada.

## Extra `webhook` deprecado

El extra opcional `webhook` está deprecado en `0.5.0` y su eliminación está
prevista para `0.6.0`. Durante toda la serie `0.5.x`,
`pip install "chatflow-agent[webhook]"` sigue instalando las mismas dependencias
`fastapi` y `uvicorn` que antes, y `chatflow-agent[all]` (definido ahora como
`chatflow-agent[telegram,whatsapp]`) instala exactamente el mismo conjunto de
paquetes.

Esta depreciación afecta únicamente al extra de empaquetado `webhook`, no a la
funcionalidad de webhooks (`WhatsAppChannel` no cambia). Actualiza tu comando de
instalación antes de migrar a `0.6.0`:

- Para `WhatsAppChannel`: `pip install "chatflow-agent[whatsapp]"`
- Para un servicio FastAPI propio: `pip install chatflow-agent fastapi uvicorn`
- Para `examples/webhook_api_service.py`: `pip install chatflow-agent starlette uvicorn`

## Números no finitos en los metadatos de sesión de SQLite

En 0.4.x, `SQLiteSessionStore` guardaba `float("nan")`, `float("inf")` y
`float("-inf")` en los metadatos de sesión como `NaN`, `Infinity` y `-Infinity`.
Esos símbolos no son JSON válido (RFC 8259), por lo que los parsers estrictos que
leían la columna `metadata_json` rechazaban la fila. En 0.5.0, escribir un número
no finito en los metadatos de sesión de SQLite lanza `JsonCodecError`, tanto en
el nivel superior como anidado en listas y diccionarios:

- `store.get_or_create(..., metadata=...)` lanza el error antes de crear la sesión.
- `session.update_metadata(...)` y `session.set_active_agent(agent, context_updates)`
  llamados fuera de un turno lanzan el error y no modifican la memoria ni la base
  de datos.
- Durante un turno de `Runner`, el argumento `metadata` de `run_async()` / `run()`,
  los `context_updates` de una transferencia y los cambios directos en
  `session.metadata` se comprueban al confirmar el turno. El turno lanza
  `JsonCodecError` y se revierten su historial, su agente activo y sus metadatos.

Las filas escritas por versiones anteriores se siguen cargando. Un valor no
finito guardado se conserva mientras ninguna escritura reemplace su clave de
nivel superior; volver a escribir esa clave requiere un valor finito. El
`SessionStore` en memoria no codifica los metadatos como JSON y no cambia.

Guarda en su lugar un número finito, `None` o una cadena:

```python
import math

score = compute_score()
await runner.run_async(
    session_id,
    text,
    metadata={"score": score if math.isfinite(score) else None},
)
```

## Deduplicación de mensajes en tiendas de sesión personalizadas

En 0.4.x, una tienda personalizada basada en `BaseSessionStore` heredaba
`is_message_processed()`, que siempre devolvía `False`, y
`record_processed_message()`, que siempre devolvía `True`. Todos los ids de
mensaje se trataban como nuevos, así que `WhatsAppChannel` nunca descartaba una
entrega duplicada de Meta. En 0.5.0
([#261](https://github.com/GustavoBaranda/chatflow-agent/issues/261)), ambos
métodos heredados lanzan `MessageDedupNotSupportedError` y no guardan el id, y
`BaseSessionStore.supports_message_dedup` vale `False`.

`SessionStore`, `SQLiteSessionStore` y las subclases que heredan sus
implementaciones ya registran los ids y no necesitan cambios. Una tienda
personalizada que nunca llama a estos métodos (por ejemplo, una que solo se usa
con `CLIChannel` o `TelegramChannel`) tampoco necesita cambios.

Una tienda personalizada que se usa con `WhatsAppChannel` tiene que implementar
la deduplicación: si no, el webhook responde HTTP 500 con `detail`
`Message deduplication is not available`, no encola el mensaje y no registra el
id. Para implementarla, sobrescribe ambos métodos y activa el indicador. Asignar
`supports_message_dedup = True` sin sobrescribirlos sigue lanzando el error, y
sobrescribir solo uno deja al otro lanzándolo. `record_processed_message()` tiene
que comprobar y registrar el id de forma atómica y devolver `True` solo para un
id nuevo:

```python
import threading
from typing import ClassVar

from chatflow_agent import BaseSessionStore


class MyStore(BaseSessionStore):
    supports_message_dedup: ClassVar[bool] = True

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._seen_lock = threading.Lock()

    def is_message_processed(self, message_id: str) -> bool:
        with self._seen_lock:
            return message_id in self._seen

    def record_processed_message(self, message_id: str) -> bool:
        with self._seen_lock:
            if message_id in self._seen:
                return False
            self._seen.add(message_id)
            return True

    # get_or_create(), get(), delete(), list_sessions() y clear() como antes.
```

Este ejemplo guarda los ids en un solo proceso y sin vencimiento. Una tienda
compartida por varios procesos necesita una comprobación y registro atómicos en
su backend, como una clave única con inserción condicional, y una política de
retención para los ids antiguos.

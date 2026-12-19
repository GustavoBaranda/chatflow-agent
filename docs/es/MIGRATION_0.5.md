🌐 Idioma: [English](../MIGRATION_0.5.md) | **Español**

# Migrar los turnos agotados a 0.5.0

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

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

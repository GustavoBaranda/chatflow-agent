🌐 Idioma: [English](../MIGRATION_0.4.md) | **Español**

# Guía de Migración: `v0.3.4` → `0.4.0`

Esta guía describe todo lo que necesitas saber al actualizar **`chatflow-agent`** desde **`v0.3.4`** hacia **`0.4.0`**.

> **Última versión de la línea `0.4`: `0.4.1` (2026-12-07).** La línea `0.4` ya no tiene soporte ([Estado de las versiones](../../README.es.md#estado-de-las-versiones)). Instálala con `pip install chatflow-agent==0.4.1`. `pip install chatflow-agent` ahora instala la última versión `0.5.x` (Beta); para actualizar desde `0.4.x`, lee la [guía de migración a 0.5](MIGRATION_0.5.md). Los cuatro cambios incompatibles de abajo siguen siendo el camino de actualización desde `0.3.4` hacia la línea `0.4`, y las llamadas posicionales de `0.4.0` siguen funcionando. `0.4.1` agrega opciones compatibles solo por palabra clave (ajustes de reintento y `attempt_timeout_seconds` en `OpenAIEngine` / `AnthropicEngine`, `Runner.run(..., *, turn_timeout=None)`, `TelegramChannel(..., *, turn_timeout=None)`). Un cambio de comportamiento puede afectar código que ya corría en `0.4.0`: `SessionStore` y `SQLiteSessionStore` rechazan `dedup_ttl_hours` fuera del rango finito `(0, 1000000]` con `ConfigurationError`, incluidos `0`, negativos, bools y cadenas numéricas como `"48"`. Convierte los valores de entorno con `float(...)` antes de pasarlos. `/reset` de `CLIChannel` ahora limpia el historial mediante `Runner.reset_session()`. El detalle está en el [registro de `0.4.1`](../../CHANGELOG.md#041---2026-12-07-1).

* **[1. ¿Quiénes deben realizar cambios?](#1-quiénes-deben-realizar-cambios)**
* **[2. Cambios incompatibles confirmados (`v0.3.4` → `0.4.0`)](#2-cambios-incompatibles-confirmados-v034--040)**
  * [2.1. `GeminiEngine` utiliza la API REST de Gemini mediante `httpx` en lugar de `google-genai`](#21-geminiengine-utiliza-la-api-rest-de-gemini-mediante-httpx-en-lugar-de-google-genai)
  * [2.2. Eliminación del atributo `GeminiEngine.client`](#22-eliminación-del-atributo-geminiengineclient)
  * [2.3. Rechazo de nombres de `Agent` duplicados entre instancias distintas](#23-rechazo-de-nombres-de-agent-duplicados-entre-instancias-distintas)
  * [2.4. Eliminación del argumento `dedup_ttl_hours` no usado en `WhatsAppChannel`](#24-eliminación-del-argumento-dedup_ttl_hours-no-usado-en-whatsappchannel)
* **[3. Otros cambios relevantes y mejoras de `0.4.0`](#3-otros-cambios-relevantes-y-mejoras-de-040)**
  * [3.1. Nuevas funcionalidades](#31-nuevas-funcionalidades)
  * [3.2. Cambios de comportamiento compatibles y validaciones fail-closed](#32-cambios-de-comportamiento-compatibles-y-validaciones-fail-closed)
  * [3.3. Validación de argumentos de herramientas en tiempo de ejecución](#33-validación-de-argumentos-de-herramientas-en-tiempo-de-ejecución)
  * [3.4. Correcciones de bugs](#34-correcciones-de-bugs)
  * [3.5. Mejoras internas que no requieren migración](#35-mejoras-internas-que-no-requieren-migración)
* **[4. Documentación relacionada](#4-documentación-relacionada)**

---

## 1. ¿Quiénes deben realizar cambios?

Para la mayoría de las aplicaciones, actualizar de `v0.3.4` a `0.4.0` es una **actualización directa que no requiere cambios en el código**. Utiliza la siguiente tabla de resumen para verificar si tu proyecto se ve afectado por alguno de los cuatro cambios incompatibles de `0.4.0`.

| Patrón de uso | ¿Requiere acción? | Detalles |
| :--- | :--- | :--- |
| Uso estándar de `Agent`, `Runner`, `@tool`, `SessionContext` o `SQLiteSessionStore` | **No requiere cambios** | Los archivos de base de datos existentes, definiciones de agentes, herramientas y APIs de sesión mantienen compatibilidad. |
| `GeminiEngine` / `provider="gemini"` con `GEMINI_API_KEY`, `GOOGLE_API_KEY` o `api_key=...` | **No requiere cambios de código** | Ahora se ejecuta sobre `httpx` sin dependencias adicionales de SDK (`google-genai` ya no es necesario). |
| `OpenAIEngine`, `AnthropicEngine`, Groq, xAI Grok, DeepSeek, Ollama o vLLM | **No requiere cambios** | Todos los motores compatibles con OpenAI y Anthropic mantienen compatibilidad de código fuente. |
| `TelegramChannel` o `CLIChannel` | **No requiere cambios** | Los constructores y manejadores de webhooks existentes continúan funcionando sin modificaciones. |
| `WhatsAppChannel` sin `dedup_ttl_hours` | **No requiere cambios** | Las llamadas al constructor y los manejadores de webhooks que no pasan `dedup_ttl_hours` continúan funcionando sin modificaciones. |
| `WhatsAppChannel(..., dedup_ttl_hours=...)` | **Sí — Requiere migración** | Configura el TTL en `SessionStore` o `SQLiteSessionStore`. Consulta la [Sección 2.4](#24-eliminación-del-argumento-dedup_ttl_hours-no-usado-en-whatsappchannel). |
| `GeminiEngine` basado en **Google Cloud Vertex AI / Application Default Credentials (ADC)** sin clave de API | **Sí — Requiere migración** | Consulta la [Sección 2.1](#21-geminiengine-utiliza-la-api-rest-de-gemini-mediante-httpx-en-lugar-de-google-genai). |
| Código o pruebas que acceden directamente a **`GeminiEngine.client`** | **Sí — Requiere migración** | Consulta la [Sección 2.2](#22-eliminación-del-atributo-geminiengineclient). |
| Grafos multiagente que registran **instancias distintas de `Agent` con el mismo `name`** | **Sí — Requiere migración** | Consulta la [Sección 2.3](#23-rechazo-de-nombres-de-agent-duplicados-entre-instancias-distintas). |

> [!NOTE]
> Los cambios de seguridad y aislamiento ya publicados en **`v0.3.3`** (validación estricta de host local para `OpenAIEngine(base_url=...)` sin clave de API, PRs #74/#75) y **`v0.3.4`** (aislamiento estricto de variables de entorno de claves de API por proveedor, PR #126 / `GHSA-mcgm-q29p-3984`) ya forman parte de `v0.3.4` y no constituyen nuevos cambios incompatibles en `0.4.0`.

---

## 2. Cambios incompatibles confirmados (`v0.3.4` → `0.4.0`)

### 2.1. `GeminiEngine` utiliza la API REST de Gemini mediante `httpx` en lugar de `google-genai`

* **Origen:** PR #130 (`308fbfc`, Issue #116)
* **Comportamiento anterior (`v0.3.4`):**
  * `google-genai>=0.3.0` era una dependencia principal del paquete en `pyproject.toml`.
  * `GeminiEngine` inicializaba `genai.Client(api_key=resolved_key)`. Cuando no se configuraba `api_key`, `GEMINI_API_KEY` ni `GOOGLE_API_KEY`, `GeminiEngine` emitía una advertencia en el log y permitía que `genai.Client()` recurriera a Google Cloud Vertex AI / Application Default Credentials (`GOOGLE_GENAI_USE_VERTEXAI` / ADC).
* **Comportamiento actual (`0.4.0`):**
  * `google-genai` fue eliminado de `pyproject.toml`. Las dependencias principales son ahora únicamente `pydantic>=2.6.0` y `httpx>=0.27.0,<1.0` (la cota superior `<1.0` evita que instalaciones prerelease resuelvan versiones de desarrollo incompatibles de `httpx` 1.x, PR #206).
  * `GeminiEngine` se comunica directamente con la API REST de Google Gemini (`https://generativelanguage.googleapis.com/v1beta` por defecto, o reemplazada mediante `GOOGLE_GEMINI_BASE_URL`) mediante `httpx.AsyncClient` usando el encabezado `x-goog-api-key` (o `api_key_in_query=True`), y acepta `http_client: httpx.AsyncClient | None = None`.
  * Si no se proporciona una clave mediante `api_key=...` y tampoco están definidas `GEMINI_API_KEY` ni `GOOGLE_API_KEY` en el entorno, `GeminiEngine.generate_turn_async()` lanza `ProviderError` en el primer turno (fail-closed) en lugar de intentar autenticación mediante Vertex AI ADC.
* **Usuarios afectados:**
  * Aplicaciones que utilizaban `GeminiEngine` sin clave de API apoyándose en Application Default Credentials de Vertex AI (`GOOGLE_GENAI_USE_VERTEXAI=true`).
  * Entornos cuyos scripts de dependencias esperaban que `chatflow-agent` instalara `google-genai` de forma transitiva para código externo al framework.
* **Acción de migración requerida:**
  1. Para el uso estándar de la API de Gemini, proporciona una clave de API mediante `GEMINI_API_KEY` (o `GOOGLE_API_KEY`, o `Agent(..., api_key="...")` / `GeminiEngine(api_key="...")`).
  2. Para cargas de trabajo en Google Cloud Vertex AI, utiliza el endpoint compatible con OpenAI de Vertex AI mediante `OpenAIEngine(base_url=..., api_key=...)`, o bien implementa una subclase personalizada de `BaseEngine` que encapsule `google-genai` (declarando `google-genai` directamente en las dependencias de tu proyecto).

**Antes (`v0.3.4` — fallback implícito a Vertex AI ADC sin clave de API):**

```python
import os
from chatflow_agent import Agent

# En v0.3.4, omitir GEMINI_API_KEY/GOOGLE_API_KEY registraba un warning
# y dependía de las variables de entorno ADC de google-genai para Vertex AI:
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant.",
    provider="gemini",
    model="gemini-3.5-flash-lite",
)
```

**Después (`0.4.0` — clave explícita de Gemini API o `http_client` personalizado):**

```python
from chatflow_agent import Agent, GeminiEngine

# Opción A: Clave estándar de Gemini API (vía variable GEMINI_API_KEY o parámetro api_key)
agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant.",
    provider="gemini",
    model="gemini-3.5-flash-lite",
    api_key="AIzaSyYourGeminiKey",
)

# Opción B: Instancia directa de GeminiEngine
engine = GeminiEngine(
    api_key="AIzaSyYourGeminiKey",
    timeout_seconds=30.0,
)
assert engine.api_key == "AIzaSyYourGeminiKey"
```

---

### 2.2. Eliminación del atributo `GeminiEngine.client`

* **Origen:** PR #130 (`308fbfc`, Issue #116)
* **Comportamiento anterior (`v0.3.4`):**
  * `GeminiEngine.__init__()` creaba `self.client = genai.Client(...)`. Algunas suites de pruebas o extensiones personalizadas aplicaban monkeypatching sobre `engine.client.aio.models.generate_content` para simular respuestas de Gemini.
* **Comportamiento actual (`0.4.0`):**
  * `GeminiEngine` ya no posee el atributo `.client` (acceder a `engine.client` lanza `AttributeError`).
  * En su lugar, `GeminiEngine` acepta `http_client: httpx.AsyncClient | None = None` en su constructor (y además soporta el `_ClientPool` por bucle de eventos de `Runner` al entrar mediante `async with runner:`).
* **Usuarios afectados:**
  * Código o pruebas unitarias que leen, simulan (mock) o aplican monkeypatching sobre `engine.client` o `engine.client.aio.models.generate_content`.
* **Acción de migración requerida:**
  * Reemplaza los mocks que apuntaban a `engine.client` por una de las siguientes alternativas:
    1. Un stub personalizado de `BaseEngine` pasado a `Runner(starting_agent=..., engine=...)`, o
    2. Un `httpx.AsyncClient(transport=httpx.MockTransport(...))` inyectado mediante `GeminiEngine(..., http_client=client)`.

**Antes (`v0.3.4` — monkeypatching sobre `engine.client`):**

```python
from unittest.mock import AsyncMock
from chatflow_agent import GeminiEngine

# Patrón legado de v0.3.4 (lanza AttributeError en 0.4.0):
# engine = GeminiEngine(api_key="test-key")
# engine.client.aio.models.generate_content = AsyncMock(...)
```

**Después (`0.4.0` — inyección de `http_client` con `httpx.MockTransport`):**

```python
import asyncio
import httpx
from chatflow_agent import Agent, GeminiEngine, Message, Role


def mock_gemini_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Mocked Gemini 0.4 response"}],
                    }
                }
            ]
        },
    )


async def main() -> None:
    agent = Agent(name="Assistant", instructions="You are a concise assistant.")
    transport = httpx.MockTransport(mock_gemini_handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        engine = GeminiEngine(
            api_key="test-gemini-key",
            http_client=http_client,
        )
        turn_result = await engine.generate_turn_async(
            agent=agent,
            history=[Message(role=Role.USER, content="Hello!")],
        )
        assert turn_result.text == "Mocked Gemini 0.4 response"


asyncio.run(main())
```

---

### 2.3. Rechazo de nombres de `Agent` duplicados entre instancias distintas

* **Origen:** PR #128 (`a3bcd02`, Issue #123)
* **Comportamiento anterior (`v0.3.4`):**
  * `Runner._register_agent_tree()` indexaba los agentes por `agent.name` en `self._agents_registry` usando `if agent.name in self._agents_registry: return`.
  * Si dos instancias **distintas** de `Agent` compartían el mismo `name` dentro de un grafo de handoffs, la segunda instancia era **ignorada silenciosamente**, redirigiendo los handoffs hacia la primera instancia e ignorando las instrucciones, herramientas y sub-handoffs de la segunda.
* **Comportamiento actual (`0.4.0`):**
  * `Runner` compara la identidad de objeto (`existing is agent`):
    * Las **referencias cíclicas o compartidas** a la **misma** instancia de `Agent` (`a1 -> a2 -> a1`, o grafos en diamante que comparten un único objeto `Agent`) siguen estando completamente soportadas.
    * **Dos instancias distintas de `Agent`** (`existing is not agent`) con el mismo `name` en el grafo de handoffs ahora lanzan `ValueError: Duplicate agent name '<name>' detected in handoff graph. Each distinct Agent instance must have a unique name.` durante la inicialización de `Runner(...)` o el registro dinámico posterior.
* **Usuarios afectados:**
  * Aplicaciones multiagente que instancian múltiples objetos `Agent(name="...")` separados con nombres idénticos dentro del mismo grafo de `Runner`.
* **Acción de migración requerida:**
  * Asigna un `name` único a cada instancia distinta de `Agent`, o reutiliza la misma instancia de `Agent` cuando múltiples agentes padres deriven hacia el mismo especialista.

**Antes (`v0.3.4` — dos objetos `Agent` distintos con el mismo `name`):**

```python
from chatflow_agent import Agent, Runner

specialist_v1 = Agent(name="Support", instructions="Tier 1 support")
specialist_v2 = Agent(name="Support", instructions="Tier 2 support")
triage = Agent(
    name="Triage",
    instructions="Route requests to support.",
    handoffs=[specialist_v1, specialist_v2],
)

# En v0.3.4, specialist_v2 era descartado silenciosamente.
# En 0.4.0, esto lanza ValueError inmediatamente:
try:
    Runner(starting_agent=triage)
except ValueError as exc:
    assert "Duplicate agent name 'Support'" in str(exc)
```

**Después (`0.4.0` — nombres únicos para agentes distintos, o instancia compartida):**

```python
from chatflow_agent import Agent, Runner

# Solución 1: Asignar nombres únicos a instancias distintas de Agent
tier1_support = Agent(name="Tier1Support", instructions="Tier 1 support")
tier2_support = Agent(name="Tier2Support", instructions="Tier 2 support")
triage = Agent(
    name="Triage",
    instructions="Route requests to support.",
    handoffs=[tier1_support, tier2_support],
)
runner = Runner(starting_agent=triage)

# Solución 2: Reutilizar exactamente la misma instancia de Agent en grafos cíclicos/diamante
shared_billing = Agent(name="Billing", instructions="Shared billing specialist")
tier1_support.add_handoff(shared_billing)
tier2_support.add_handoff(shared_billing)
runner_shared = Runner(starting_agent=triage)
```

---

### 2.4. Eliminación del argumento `dedup_ttl_hours` no usado en `WhatsAppChannel`

* **Origen:** PR #154
* **Comportamiento anterior (`v0.3.4`):**
  * `WhatsAppChannel.__init__` aceptaba `dedup_ttl_hours` (valor por defecto 192) entre `on_24h_window_expired` y `max_body_size`.
  * El constructor guardaba ese valor. La deduplicación siempre usaba el TTL de `SessionStore` o `SQLiteSessionStore` (también 192 horas por defecto).
* **Comportamiento actual (`0.4.0`):**
  * Pasar `dedup_ttl_hours` a `WhatsAppChannel` lanza `TypeError`.
  * `max_body_size`, `enable_docs` y `queue_timeout_seconds` solo se aceptan por nombre. Un valor posicional en el antiguo lugar de `dedup_ttl_hours` lanza `TypeError`.
* **Usuarios afectados:**
  * Código que pasa `dedup_ttl_hours` a `WhatsAppChannel`, por nombre o por posición.
* **Migración requerida:**
  * Quita `dedup_ttl_hours` de la llamada a `WhatsAppChannel`.
  * Pasa ese mismo número al almacén de sesión y entrega ese almacén al runner. Para un bot en memoria, usa `SessionStore(dedup_ttl_hours=...)` de la misma forma.

**Antes (`v0.3.4`):**

```python
channel = WhatsAppChannel(
    verify_token="token",
    app_secret="secret",
    dedup_ttl_hours=48,
)
```

**Después (`0.4.0`):**

```python
from chatflow_agent import Agent, Runner, SQLiteSessionStore, WhatsAppChannel

agent = Agent(name="Bot", instructions="Help the user.")
store = SQLiteSessionStore("chatflow.db", dedup_ttl_hours=48)
runner = Runner(starting_agent=agent, session_store=store)
channel = WhatsAppChannel(verify_token="token", app_secret="secret")
channel.attach(runner)
```

---

## 3. Otros cambios relevantes y mejoras de `0.4.0`

Las siguientes mejoras, validaciones y correcciones de errores se incorporaron entre `v0.3.4` y `0.4.0`. Ninguna de ellas rompe configuraciones válidas de `v0.3.4`.

### 3.1. Nuevas funcionalidades

1. **Context Manager asíncrono en `Runner` para pooling compartido de conexiones HTTP (`async with runner:`):**
   * Entrar en `async with runner:` crea un `_ClientPool` asociado al bucle de eventos (`contextvars.ContextVar`) que reutiliza conexiones `httpx.AsyncClient` entre turnos para `GeminiEngine` en ese bucle, cerrando limpiamente el cliente compartido al salir (PR #130).
   * Llamar a `runner.run_async()` sin `async with runner:` sigue siendo 100% compatible (cada intento HTTP crea y cierra su propio cliente como fallback).
2. **Timeout de turno completo (`turn_timeout`) y `Runner.spawn_turn()`:**
   * `Runner.run_async(..., turn_timeout: float | None = None)` acota la ejecución activa del turno (comenzando una vez adquirido el lock de la sesión), cancelando y revirtiendo el turno y lanzando `TimeoutError` al expirar (PRs #120, #131).
   * `Runner.spawn_turn(session_id, user_message, metadata=None) -> asyncio.Task[AgentResponse]` encola un turno de seguimiento independiente como tarea en segundo plano en el bucle de eventos activo (PR #120).
3. **Timeout de espera en cola independiente en `WhatsAppChannel` (`queue_timeout_seconds`):**
   * `WhatsAppChannel.__init__(..., queue_timeout_seconds: float = 120.0)` limita cuánto tiempo espera un mensaje entrante de webhook por el lock de sesión de manera independiente al presupuesto de ejecución activa `llm_timeout_seconds`; el argumento es opcional y vale `120.0` por defecto, y cualquier valor pasado debe ser un `float` positivo y finito (`TypeError` para `None`, `ValueError` para cero, negativos o valores no finitos) (PR #131).
4. **`SQLiteSessionStore(db_path=":memory:")` en memoria y métodos de ciclo de vida:**
   * `SQLiteSessionStore` ahora soporta `db_path=":memory:"` utilizando una única conexión persistente compartida protegida por lock de hilos, además de `store.close()` explícito y soporte de context manager (`with SQLiteSessionStore(...) as store:`) (PRs #107, #120, #133).
5. **Método público `Tool.to_openai_parameters()`:**
   * `Tool.to_openai_parameters()` forma ahora parte de la API pública de `Tool`, devolviendo el objeto `parameters` de JSON Schema estricto compartido entre los adaptadores de OpenAI, Anthropic y Gemini (PR #118).
6. **Comando interactivo `/reset` en `CLIChannel`:**
   * Los usuarios de `CLIChannel` pueden escribir `/reset` durante una sesión interactiva para limpiar el historial de conversación sin reiniciar el proceso; el agente activo y `metadata` se conservan (PR #119).
7. **Autodetección del prefijo de modelo `deepseek-*` en `resolve_engine()`:**
   * Configurar `model="deepseek-chat"` o `model="deepseek-reasoner"` sin un `provider` explícito selecciona automáticamente `provider="deepseek"` (`https://api.deepseek.com`, `DEEPSEEK_API_KEY`) (PR #55).
8. **`AnthropicEngine(max_tokens=...)` configurable y registro de truncamiento:**
   * `AnthropicEngine` acepta el parámetro solo por nombre `max_tokens: int = 4096` (reemplazando el valor fijo del payload), lanza `ConfigurationError` ante valores no positivos o booleanos y registra una advertencia cuando Anthropic responde con `stop_reason == "max_tokens"` (PR #193).
9. **Actualizaciones concurrentes en Telegram y reset seguro por sesión (`concurrent_updates`, `Runner.reset_session_async()`, `Runner.reset_session()`):**
   * `TelegramChannel` acepta la opción solo por nombre `concurrent_updates` (`False` por defecto; admite `bool`, un `int` positivo o un `BaseUpdateProcessor`, lanzando `ConfigurationError` ante valores inválidos). El comando `/reset` de Telegram delega en `Runner.reset_session_async(session_id)`, coordinando la limpieza del historial con el lock de sesión, la barrera de trabajo síncrono, la guarda de reentrada (`ReentrantTurnError`) y la descarga a hilos trabajadores de SQLite (PR #189).
10. **Nuevas excepciones públicas exportadas en `chatflow_agent` y `chatflow_agent.exceptions`:**
    * `ConfigurationError` (subclase de `ChatFlowError` y `ValueError`, PR #183)
    * `JsonCodecError` (subclase de `ChatFlowError`, PR #188)
    * `ToolSchemaError` (subclase de `ChatFlowError`, PRs #118, #136)
    * `ToolArgumentValidationError` (subclase de `ToolExecutionError`, PR #160)
    * `ReentrantTurnError` (subclase de `ChatFlowError` y `RuntimeError`, PR #120)
    * `SessionDeletedError` (subclase de `ChatFlowError`, PR #120)

```python
import asyncio
import httpx
from chatflow_agent import (
    Agent,
    ChatFlowError,
    ConfigurationError,
    GeminiEngine,
    JsonCodecError,
    ReentrantTurnError,
    Runner,
    SQLiteSessionStore,
    SessionDeletedError,
    Tool,
    ToolArgumentValidationError,
    ToolExecutionError,
    ToolSchemaError,
)


def lookup_order(order_id: str) -> str:
    """Look up an order status by ID."""
    return f"Order {order_id}: shipped"


tool_obj = Tool(func=lookup_order)
schema = tool_obj.to_openai_parameters()
assert schema["required"] == ["order_id"]
assert issubclass(ConfigurationError, ChatFlowError)
assert issubclass(ConfigurationError, ValueError)
assert issubclass(JsonCodecError, ChatFlowError)
assert issubclass(ToolSchemaError, ChatFlowError)
assert issubclass(ToolArgumentValidationError, ToolExecutionError)
assert issubclass(ReentrantTurnError, ChatFlowError)
assert issubclass(SessionDeletedError, ChatFlowError)


async def demo_new_features() -> None:
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Order is shipped!"}]}}]},
        )
    )
    async with httpx.AsyncClient(transport=transport) as client:
        engine = GeminiEngine(api_key="demo", http_client=client)
        agent = Agent(
            name="OrderBot",
            instructions="Help users check their order status.",
            tools=[lookup_order],
        )
        with SQLiteSessionStore(db_path=":memory:") as store:
            runner = Runner(starting_agent=agent, session_store=store, engine=engine)
            async with runner:
                reply = await runner.run_async("user-1", "Check order #42", turn_timeout=10.0)
                assert reply.content == "Order is shipped!"


asyncio.run(demo_new_features())
```

---

### 3.2. Cambios de comportamiento compatibles y validaciones fail-closed

* **Detección fail-fast de reentrada en la misma sesión (`ReentrantTurnError`):** Llamar a `runner.run_async(session, ...)` recursivamente desde dentro de una herramienta ejecutándose sobre el **mismo** `session_id` ahora lanza inmediatamente `ReentrantTurnError` en lugar de producir un deadlock infinito sobre el lock de la sesión (PR #120).
* **Validación fail-closed de esquemas de herramientas (`ToolSchemaError`):** Registrar una función `@tool` cuya anotación de unión contiene un miembro no representable (por ejemplo, `MiClase | None`) ahora lanza `ToolSchemaError` en el momento de decoración/registro en lugar de convertir silenciosamente ese miembro a `"type": "string"` (PRs #118, #136). Las anotaciones no soportadas que no son uniones conservan el fallback compatible `STRING`, y una `tuple` sin parámetros se representa como un esquema de array.
* **Protección ante sesiones eliminadas (`SessionDeletedError`):** Si una `SQLiteSessionContext` es eliminada mediante `store.delete(session_id)` mientras un turno está en cola o en ejecución, el turno en curso falla con `SessionDeletedError` y hace rollback sin dejar filas detrás, y un turno en cola arranca después una sesión nueva y vacía (PR #120).
* **Logs estructurados de timeouts en `WhatsAppChannel`:** Los mensajes de advertencia de timeout en `WhatsAppChannel` fueron refinados para distinguir entre contención en la cola del lock (`"Session busy for %s after %ss; skipping turn."`), timeouts de ejecución del turno (`"Turn timed out for %s after %ss."`) y expiración del backstop (`"Dispatch backstop expired for %s after %ss"` / `"TimeoutError raised while dispatching message from %s"`) (PR #131).
* **`Runner.run()` dentro de un bucle de eventos activo:** Llamar al helper síncrono `Runner.run()` desde dentro de un bucle de eventos `asyncio` ya en ejecución ahora lanza un error claro `RuntimeError("Runner.run() cannot be called from a running event loop. Use `await runner.run_async(...)` instead.")` (PR #57).
* **Validación estricta de proveedores y endpoints (`ConfigurationError`):** Pasar un `provider` no soportado a `Agent`, combinar `provider="gemini"`/`"google"` con `base_url`, configurar un `base_url` remoto personalizado sin `api_key` explícita o pasar un `provider` no reconocido a `OpenAIEngine` sin `base_url` ahora lanza `ConfigurationError` (subclase de `ValueError`) al configurar en lugar de recurrir silenciosamente a heurísticas o fallar a mitad del turno (PR #183).
* **Serialización JSON estricta de metadatos de sesión (`JsonCodecError`):** Los metadatos de sesión se codifican mediante un `json_codec` compartido que serializa `datetime`/`date`/`time` como ISO-8601 y lanza `JsonCodecError` ante objetos no soportados en lugar de convertirlos silenciosamente a texto o fallar de forma inconsistente; la codificación en cable de resultados de herramientas conserva la coerción a cadena para valores hoja no JSON (PR #188).
* **Contratos de envío, tamaño de payload y timeout en `WhatsAppChannel`:** Valores inválidos de `max_outbound_retries` (`0..10`), `outbound_base_delay` (`>= 0`, finito), `outbound_max_delay` (`>= 0`, finito) o `max_body_size` (`int` positivo; se rechazan booleanos y flotantes como `2e6`) ahora fallan tempranamente con `ConfigurationError` en el constructor (PR #198). `llm_timeout_seconds` se anota como `float | None = 120.0` para coincidir con su comportamiento en tiempo de ejecución donde `None` desactiva el límite de turno (PR #205).
* **Validación de argumentos en constructores (`ValueError`):**
  * `Agent(name="", instructions="...")` o un `Agent.name` compuesto solo por espacios en blanco lanza `ValueError` (PR #86).
  * `SQLiteSessionStore(..., default_max_turns=0)` o `SessionContext(..., max_turns=0)` (o `< 0`) lanza `ValueError` (PR #63).
  * `split_message(text, max_len=0)` (o `< 0`) lanza `ValueError` (PR #46).

---

### 3.3. Validación de argumentos de herramientas en tiempo de ejecución

* **Validación activa por defecto (`validate_args=True`):** En `0.4.0`, los argumentos provistos por los LLM son validados y convertidos conforme a las anotaciones de tipos de los parámetros de la función antes de su ejecución (tanto en herramientas síncronas como asíncronas). La misma validación se aplica cuando la aplicación o las pruebas llaman directamente a una `Tool` decorada; las llamadas directas no válidas ahora lanzan `ToolArgumentValidationError` (un `ToolExecutionError`) en lugar del `TypeError` nativo que algunos llamadores podían recibir antes.
* **Política de coerción de cadenas (`str`):**
  * Los proveedores LLM suelen emitir identificadores numéricos sin entrecomillar (como `order_id` o `code`). Dichos enteros y flotantes se convierten automáticamente a `str` (por ejemplo, `12345` -> `"12345"`).
  * Valores booleanos (`True`, `False`) y contenedores (`list`, `dict`) son **estrictamente rechazados** para anotaciones de tipo `str` y nunca se convierten silenciosamente a texto.
* **Política de coerción booleana (`bool`):**
  * Los parámetros booleanos siguen la coerción booleana estándar de Pydantic (admitiendo booleanos nativos, representaciones comunes en cadena para valores lógicos como `"true"`/`"false"` y valores enteros `0` y `1`), rechazando cadenas inválidas, números distintos de 0 y 1 y tipos contenedor.
* **Rigor numérico y rechazo de valores no finitos:**
  * Tipos numéricos (`int`, `float`) rechazan estrictamente valores booleanos (en Python los booleanos son subclases de `int`, pero pasar `True` para un parámetro entero falla la validación).
  * `NaN`, infinito positivo (`Infinity`, `+inf`) e infinito negativo (`-Infinity`, `-inf`) son rechazados (`allow_inf_nan=False`).
* **Nulabilidad de esquemas y representaciones por proveedor:**
  * Parámetros con valor por defecto `None` (como `x: int = None`) aceptan automáticamente tanto valores omitidos como `None` explícito, y se marcan como nulables en los esquemas de herramientas.
  * En declaraciones canónicas para Google Gemini (OpenAPI 3.0), esto se representa como `"nullable": true` sobre tipos en mayúsculas (ej. `{"type": "INTEGER", "nullable": true}`).
  * En declaraciones para OpenAI y Anthropic (`to_openai_parameters()`), los tipos se convierten a minúsculas conforme a JSON Schema y la nulabilidad se expresa mediante uniones de tipo o una lista `anyOf` con `{"type": "null"}` (ej. `{"anyOf": [{"type": "integer"}, {"type": "null"}]}`).
* **Anotaciones no soportadas y contrato de fallback:**
  * Tipos sin mapeo de esquema concreto (como `TypedDict`, `Enum`, `dataclass`, `BaseModel` y `Literal`) retienen el fallback compatible hacia atrás (Gemini OpenAPI 3.0 `{"type": "STRING"}` / OpenAI JSON Schema `{"type": "string"}`) para parámetros no unión y aceptan valores bajo `Any` en validación de runtime. En uniones, tipos no mapeables fallan tempranamente con `ToolSchemaError` al registrarse.
* **Firmas de Python y valores por defecto:**
  * Parámetros con guiones bajos iniciales (ej. `_id`, `_query`), parámetros nombrados `model_config` y parámetros llamados `self` o `cls` en funciones comunes se conservan y validan como parámetros ordinarios sin colisiones ni advertencias (PR #191). Los métodos de instancia y de clase deben registrarse como métodos enlazados.
  * `Tool.__call__` preserva la semántica de llamada de Python en todos los tipos de parámetros (posicionales puros, variádicos, sólo por nombre), manteniendo espacios de nombres independientes cuando parámetros posicionales puros comparten nombre con entradas en `**kwargs`.
  * Pasar argumentos posicionales puros como palabras clave falla tempranamente con el error específico `positional-only argument passed as keyword` cuando la función no tiene `**kwargs`. Con `**kwargs`, esas palabras clave se reenvían a `**kwargs`, como en Python nativo. La aceptación y el rechazo son idénticos en todas las versiones de Python soportadas.
  * Parámetros omitidos con valores por defecto (incluyendo valores por defecto mutables como `tags: list[str] = []` u objetos centinela) preservan el enlace nativo de Python y la identidad de los objetos.
* **Despacho de hilos, contrato de error sanitizado y errores acotados:**
  * Las herramientas síncronas nunca se despachan al pool de hilos cuando la validación falla, previniendo sobrecarga y efectos secundarios externos.
  * `ToolArgumentValidationError` impone un contrato de error sanitizado: instancias crudas de `ValidationError` de Pydantic nunca se retienen en `exc.original_error` ni en tracebacks, impidiendo la exposición de datos o secretos del modelo. `exc.original_error` contiene un `ValueError(message)` sanitizado y se suprimen `__cause__` y `__context__`.
  * Los mensajes de error de validación integrados están acotados en cantidad (máximo 3) y longitud total (máximo 300 caracteres). Solo se muestran etiquetas de parámetros seguras y declaradas; claves no confiables provistas por el modelo y rutas anidadas se omiten estrictamente.
* **Desactivación y aislamiento de herramientas compartidas (`validate_args`):**
  * Si una herramienta personalizada requiere argumentos crudos sin validar, puede desactivarse la validación mediante `@tool(validate_args=False)`, `agent.tool(validate_args=False)`, `agent.add_tool(func, validate_args=False)` o `Tool(func, validate_args=False)`.
  * `Agent.add_tool(tool_instance, validate_args=False)` crea una copia configurada independientemente cuando el ajuste difiere, sin mutar la instancia compartida. La copia (`Tool.clone()`) es superficial y conserva la subclase concreta de `Tool` y sus métodos sobrescritos; los atributos mutables propios se comparten con el original, pero la configuración de validación no. Un `__copy__()` de una subclase que devuelve la instancia original o un objeto que comparte sus atributos se rechaza con `TypeError`, y no se registra nada.
  * Modificar `tool.validate_args` directamente en una herramienta publica la nueva configuración de manera atómica sin estados intermedios inseguros.

```python
from chatflow_agent import ToolArgumentValidationError, tool


@tool
def process_order(order_id: str, quantity: int, notify: bool = False) -> str:
    """Procesa una orden con argumentos validados."""
    return f"Order {order_id} x{quantity} (notify={notify})"


# Coerción automática de enteros a cadena:
assert process_order(order_id=12345, quantity="3", notify="true") == "Order 12345 x3 (notify=True)"

# Tipos inválidos fallan inmediatamente sin ejecutar la función:
try:
    process_order(order_id=True, quantity=1)
except ToolArgumentValidationError as exc:
    assert "parameter 'order_id'" in str(exc)
```

---

### 3.4. Correcciones de bugs

* **Concurrencia de sesiones SQLite y diario transaccional de turno (`SQLiteSessionStore`):**
  * Los turnos concurrentes dirigidos al mismo `session_id` a través de distintas instancias envoltorio de `SQLiteSessionContext` ahora se serializan mediante un registro débil de locks por `(event_loop, session_id)` y recargan automáticamente el último estado confirmado en SQLite (`session.refresh()`) al adquirir el lock (PR #120).
  * `SQLiteSessionContext.restore_history()` se ejecuta ahora dentro de una única transacción `BEGIN IMMEDIATE` utilizando el turn journal en memoria, evitando condiciones de carrera y preservando filas insertadas concurrentemente (PR #120).
* **Rollback atómico del turno ante errores y cancelación:**
  * Cuando un turno falla con una excepción no controlada, expira su timeout (`turn_timeout`) o es cancelado (`asyncio.CancelledError`), `Runner` restaura atómicamente el checkpoint completo previo al turno: historial de mensajes (incluyendo mensajes antiguos podados por `SessionContext.max_turns`), `session.active_agent` y una copia profunda de `session.metadata` (PRs #34, #52, #69).
* **Normalización determinista de IDs de llamadas a herramientas entre proveedores:**
  * `replacement_tool_call_id(call_id)` devuelve `"call_"` seguido de los primeros 24 dígitos hexadecimales del SHA-256 de `call_id`. Se usa cuando un proveedor rechazaría un ID de llamada a herramienta emitido por otro proveedor tras un handoff; el mismo ID siempre produce el mismo reemplazo, de modo que una llamada y su resultado siguen coincidiendo, y `session.history` conserva el ID original (PR #130).
* **Reenvío de mensajes `Role.SYSTEM` del historial:**
  * Los mensajes `Role.SYSTEM` almacenados en mitad del historial de sesión ahora se fusionan y reenvían junto con `system_prompt` en `GeminiEngine`, `OpenAIEngine` y `AnthropicEngine` en lugar de ser descartados silenciosamente (PR #100).
* **Encapsulamiento resiliente en `ProviderError` ante respuestas malformadas del proveedor:**
  * Respuestas HTTP que no contienen JSON válido, ausencia de `choices`/`candidates` y argumentos JSON de herramientas malformados provenientes del proveedor ahora se encapsulan consistentemente en `ProviderError` en lugar de propagar `JSONDecodeError`, `IndexError` o `KeyError` crudos (PR #124).
* **Endurecimiento del webhook y entregas salientes de `WhatsAppChannel`:**
  * Las notificaciones de webhook de tipo `reaction` y `system` ignoradas y las estructuras anidadas malformadas ya no provocan excepciones no controladas, y los cuerpos JSON que no son objetos (`[]`, `"str"`, `123`) ahora devuelven HTTP `400 Bad Request` (PRs #110, #117, #129).
  * Las respuestas HTTP JSON del webhook ahora enmascaran el número `sender` con `_mask_phone()` (PR #192); los mensajes de Meta que omiten `"id"` generan un `wamid` fallback determinista mediante SHA-256 (`gen_<sha256>`) sobre JSON canónico (PR #204); la entrega saliente detiene los fragmentos restantes ante un fallo, envía `fallback_message` ante respuestas vacías o solo con espacios y advierte al construirse si faltan credenciales salientes (PR #180); y `on_24h_window_expired` espera cualquier valor de retorno awaitable (PR #196).
* **Resiliencia ante flood-control y fallback en `TelegramChannel`:**
  * `TelegramChannel` captura `telegram.error.RetryAfter` por fragmento no enviado y reintenta hasta 3 veces sin duplicar fragmentos ya entregados, envía `fallback_message` ante respuestas vacías o solo con espacios, protege el envío del fallback frente a errores secundarios (sin agregar `fallback_message` tras una entrega parcial) y registra únicamente el nombre de la clase de excepción en errores de handlers (PRs #180, #203).
  * `TelegramChannel` incorpora además el parámetro solo por palabra clave `max_retry_after_seconds: float = 60.0` (validado con `ConfigurationError`, rechazando booleanos, valores negativos y números no finitos) (#211). El límite se aplica **a cada evento `RetryAfter` individual** — no es un timeout global del turno ni del envío: con hasta 3 reintentos por fragmento y el valor predeterminado de `60.0`, pueden acumularse hasta 180 segundos de `sleep` por fragmento (sin incluir los tiempos de las solicitudes HTTP), y las respuestas con varios fragmentos pueden acumular esperas adicionales. Las demoras superiores a `max_retry_after_seconds` abortan de inmediato sin dormir ni reintentar, sin duplicar fragmentos ya entregados ni agregar `fallback_message` tras una entrega parcial (`0.0` permite retrasos de cero segundos y rechaza cualquier espera positiva). Esto modifica el comportamiento anterior para demoras `RetryAfter` mayores a 60 segundos; aumenta `max_retry_after_seconds` explícitamente si necesitas tolerar esperas mayores.
* **Manejo consistente de `Retry-After` entre proveedores y WhatsApp:**
  * Los encabezados `Retry-After` negativos o no finitos en `WhatsAppChannel`, `OpenAIEngine` y `AnthropicEngine` ahora recurren al backoff exponencial en lugar de disparar un reintento inmediato, igualando el comportamiento de `GeminiEngine` (PR #194).
* **Desambiguación de nombres de handoff y registro dinámico:**
  * Los nombres de agentes no ASCII (por ejemplo, `"Política"`, `"Müller"`) se transliteran limpiamente a nombres de herramientas de handoff válidos `[a-z0-9_]`, las colisiones tras la sanitización se desambiguan automáticamente (`transfer_to_support_2`), y llamar a `agent.add_handoff()` después de inicializar `Runner` registra dinámicamente el subárbol de destino (PRs #49, #108, #112).
* **Precedencia de `resolve_engine()` con `prefer_default_engine=True`:**
  * Cuando un `Agent` no define `engine`, `provider` ni `base_url` (`Agent.provider` vale `None` por defecto), un motor pasado explícitamente con `Runner(engine=...)` ahora tiene prioridad sobre las heurísticas por prefijo del nombre del modelo y el fallback predeterminado a Gemini (PR #39).
* **Introspección de `Tool` y casos borde de JSON Schema:**
  * Se corrigió la generación de esquemas para módulos que usan `from __future__ import annotations` (PR #72), uniones PEP 604 (`str | int`, `str | None`, PRs #26, #118), `typing.Annotated[T, ...]` (PR #62), contenedores tipados (`list[int]`, `set[str]`, `dict[str, int]`, PRs #40, #87), callables `functools.partial` síncronos y asíncronos (PRs #43, #111), parámetros variádicos `*args`/`**kwargs` (PR #35) y parámetros de herramienta llamados literalmente `default` (PR #68).

---

### 3.5. Mejoras internas que no requieren migración

* **I/O no bloqueante para SQLite basado en archivo y menor sobrecarga de conexiones:** Las instancias de `SQLiteSessionStore` basadas en archivo delegan las operaciones bloqueantes de SQLite a un `ThreadPoolExecutor` dedicado de 4 workers mediante `_run_blocking()` cuando se invocan desde un contexto asíncrono, evitando bloqueos del bucle de eventos bajo carga (PR #133). `SQLiteSessionStore.get()` lee los metadatos de sesión y los mensajes en una única transacción, y `Runner.run_async()` activa el turn journal directamente a partir del estado cargado por `get_or_create()` sin una consulta `refresh()` redundante (PR #190).
* **Deduplicación atómica de `wamid`:** `SQLiteSessionStore.record_processed_message()` registra el id del mensaje con un único upsert condicional, `INSERT INTO chatflow_processed_messages ... ON CONFLICT(message_id) DO UPDATE SET processed_at = CURRENT_TIMESTAMP WHERE processed_at < datetime('now', ?)`: un id registrado dentro del TTL no se toca (0 filas cambiadas) y un registro expirado se renueva. Los registros expirados se purgan después con un `DELETE` separado dentro de la misma transacción (PR #120).
* **Gestión automática del pool en canales y `Runner.run()`:** `Runner.run()`, `TelegramChannel.run()` y el ciclo de vida (`lifespan`) de `WhatsAppChannel` entran automáticamente en `async with runner:` para que el pooling de conexiones esté activo sin configuración adicional (PR #130).
* **Compatibilidad total hacia atrás del esquema SQLite:** Los archivos de base de datos SQLite existentes creados en `v0.3.x` funcionan en `0.4.0` sin necesidad de migración manual de esquema.

---

### 3.6. Valores booleanos en la configuración numérica

`True` y `False` generan `ValueError` en `Runner.run_async(turn_timeout=...)`,
`WhatsAppChannel(queue_timeout_seconds=...)` y los argumentos `max_turns` /
`default_max_turns` de `SessionContext`, `SQLiteSessionContext`, `SessionStore`
y `SQLiteSessionStore`. Utiliza límites de turnos enteros positivos y tiempos
numéricos positivos y finitos, en lugar de valores booleanos.
`turn_timeout=None` sigue desactivando el límite de tiempo del turno activo.
No cambian los valores predeterminados, las entradas numéricas válidas ni los
esquemas de SQLite.

## 4. Documentación relacionada

* **[Guía de Arquitectura](ARCHITECTURE.md):** Desglose detallado del bucle de ejecución de `Runner`, resolución de motores, introspección de herramientas, handoffs, concurrencia en SQLite y canales.
* **[README en Español](../../README.es.md):** Inicio rápido, tabla de referencia de proveedores y descripción completa de funcionalidades.
* **[Changelog](../../CHANGELOG.md):** Notas de versión cronológicas.

# Solución de Problemas

🌐 **Idioma:** [English](../TROUBLESHOOTING.md) | **Español**

Problemas frecuentes al instalar y ejecutar `chatflow-agent`, con los mensajes exactos que produce la biblioteca y cómo resolverlos. Para los detalles de diseño, consulta la [Guía de Arquitectura](ARCHITECTURE.md); para actualizar desde `0.4.x`, la [guía de migración a 0.5](MIGRATION_0.5.md), y desde `0.3.x` empieza por la [guía de migración a 0.4](MIGRATION_0.4.md).

- [Instalación](#instalación)
- [API keys y configuración de proveedores](#api-keys-y-configuración-de-proveedores)
- [Webhook de WhatsApp](#webhook-de-whatsapp)
- [Timeouts](#timeouts)
- [Almacenes de sesión SQLite](#almacenes-de-sesión-sqlite)
- [Observabilidad por turno (`turn_id`)](#observabilidad-por-turno-turn_id)
- [Logs de dependencias HTTP (`httpx` y `httpcore`)](#logs-de-dependencias-http-httpx-y-httpcore)

---

## Instalación

### Una API documentada no existe después de `pip install chatflow-agent`

**Causa:** hay instalada una versión anterior de la serie `0.3.x` en el entorno activo, que no incluye todas las APIs de `0.4.0`.

**Solución:** actualiza a la última versión, como se indica en la sección [Instalación y requisitos](../../README.es.md#instalación-y-requisitos) del README:

```bash
pip install --upgrade chatflow-agent
pip install --upgrade "chatflow-agent[whatsapp]"   # con un extra opcional
```

### `DependencyError` al usar un canal

```text
The feature '<feature>' requires optional dependencies from '<extra>'. Please install them using: pip install "chatflow-agent[<extra>]"
```

**Causa:** el paquete base no instala las dependencias de los canales. `WhatsAppChannel` necesita el extra `whatsapp` (FastAPI, Uvicorn) y `TelegramChannel` el extra `telegram` (`python-telegram-bot`).

**Solución:** ejecuta el comando que indica el mensaje (por ejemplo, `pip install "chatflow-agent[all]"` instala todos los extras).

---

## API keys y configuración de proveedores

### `ProviderError: Gemini API client is not configured`

```text
Gemini API client is not configured. Set GEMINI_API_KEY environment variable or pass api_key to Runner.
```

**Causa:** no se encontró ninguna clave en `api_key` (del `Runner` o del `Agent`), `GEMINI_API_KEY` ni `GOOGLE_API_KEY`. El error se produce cuando el primer turno llama a Gemini, no al crear el `Runner`.

**Solución:** define `GEMINI_API_KEY` (o `GOOGLE_API_KEY`), o pasa `api_key` al `Runner` o al `Agent`. Vertex AI y Application Default Credentials no están soportados.

### `ProviderError: Gemini API key is invalid`

**Causa:** la clave contiene espacios, caracteres de control o caracteres no ASCII. Los espacios en los extremos, como el salto de línea final de un archivo de secretos, ya se eliminan.

**Solución:** revisa el valor de `GEMINI_API_KEY` o de la `api_key` que pasas.

### `ProviderError: Anthropic API key is not configured`

**Causa:** `AnthropicEngine` no encontró ninguna clave en `api_key` ni en `ANTHROPIC_API_KEY`.

**Solución:** define `ANTHROPIC_API_KEY` o pasa `api_key`. Pasar `api_key=""` indica a propósito que no se envíe ninguna credencial (por ejemplo, a un gateway sin autenticación).

### `ProviderError: OPENAI API key is not configured`

El mismo mensaje nombra `XAI`, `GROQ` o `DEEPSEEK`, con la variable correspondiente, para esos proveedores.

**Causa:** `OpenAIEngine` apunta al endpoint oficial del proveedor y no encontró ninguna clave en `api_key` ni en la variable de entorno del proveedor (`OPENAI_API_KEY`, `XAI_API_KEY`, `DEEPSEEK_API_KEY` o `GROQ_API_KEY`). El motor falla antes de enviar la solicitud.

**Solución:** define la variable que nombra el mensaje o pasa `api_key`. Pasar `api_key=""` indica a propósito que no se envíe ninguna credencial. Ollama y los demás endpoints locales no necesitan clave.

### `ConfigurationError` al crear un `Agent` o el `Runner`

Una configuración de proveedor inválida falla al crear el `Agent`. El `Runner` además valida la configuración de motor de cada agente al crearse. Mensajes frecuentes:

| Mensaje (inicio) | Lo lanza | Causa | Solución |
|---|---|---|---|
| `Unsupported provider '...'. Supported providers are: ...` | `Agent(...)` | `provider` no es un nombre de proveedor soportado. | Usa uno de los nombres listados, u omite `provider` y deja que decidan `base_url` o el nombre del modelo. |
| `Provider '...' does not support a custom 'base_url'.` | `Agent(...)` | Se combinó `provider="gemini"` (o `"google"`) con `base_url`. | Quita `base_url`. Para un endpoint personalizado de Gemini, define la variable de entorno `GOOGLE_GEMINI_BASE_URL`. |
| `A custom or unofficial base_url was provided (...) without an explicit api_key.` | `Runner(...)` | Una clave del entorno (por ejemplo `OPENAI_API_KEY`) solo se envía al endpoint oficial de su proveedor, nunca a un `base_url` personalizado. | Pasa `api_key` explícitamente, o `api_key=""` si el endpoint no requiere autenticación. |

`ConfigurationError` también es subclase de `ValueError`.

---

## Webhook de WhatsApp

### `ConfigurationError` al crear `WhatsAppChannel`

```text
WhatsAppChannel requires 'app_secret' when verify_signature=True (the default). ...
```

**Causa:** la verificación de firmas del webhook está activada por defecto y falla de forma cerrada si no hay secreto de la app de Meta.

**Solución:** pasa `app_secret` (por ejemplo desde `WHATSAPP_APP_SECRET`). Solo para desarrollo local o pruebas, pasa `verify_signature=False`, que registra:

```text
SECURITY WARNING: Webhook signature verification is DISABLED (verify_signature=False). Do NOT use this in production.
```

### Se rechazan las solicitudes al webhook

| Estado | `detail` | Causa |
|---|---|---|
| 403 | `Verification token mismatch` | El `hub.verify_token` que envía Meta al verificar el webhook no coincide con `verify_token`. |
| 403 | `Missing or malformed X-Hub-Signature-256 header` | La solicitud no tiene el encabezado `X-Hub-Signature-256: sha256=...`. |
| 403 | `Invalid X-Hub-Signature-256 signature` | El HMAC-SHA256 del cuerpo original no coincide; suele ser un `app_secret` incorrecto o un proxy que modifica el cuerpo antes de que llegue a la aplicación. |
| 411 | `Missing Content-Length header` | La solicitud no tiene `Content-Length`. |
| 400 | `Invalid Content-Length header` | `Content-Length` no es un número válido. |
| 413 | `Payload size exceeds maximum limit of ... bytes` / `Payload body exceeds maximum limit of ... bytes` | El cuerpo supera `max_body_size` (1 MiB por defecto). |
| 400 | `Invalid JSON payload` / `JSON payload must be an object` | El cuerpo no es JSON válido o no es un objeto JSON. |
| 500 | `Message deduplication is not available` | El `BaseSessionStore` asociado no registra ids de mensaje. `supports_message_dedup` vale `False` salvo que la tienda sobrescriba `is_message_processed()` y `record_processed_message()` y asigne `supports_message_dedup = True`. Poner solo el indicador sigue lanzando `MessageDedupNotSupportedError`. `SessionStore` y `SQLiteSessionStore` ya registran ids. El webhook no encola el mensaje y no guarda el id, así que un reintento no se trata como duplicado. |
| 500 | `Message deduplication failed` | La tienda lanzó un error al registrar un id de mensaje, por ejemplo una base SQLite bloqueada más allá de `busy_timeout`. Ese mensaje y los siguientes de la misma entrega no se encolan y sus ids no se guardan. Los mensajes de la entrega registrados antes del fallo se ejecutan igual; `messages_queued` en el cuerpo los cuenta. El reintento de Meta procesa solo los que faltan. El log nombra la clase de la tienda y la clase del error, no el texto del error. |

### Los turnos se ejecutan pero no se envían respuestas

```text
WhatsAppChannel created without outbound credentials (access_token and/or phone_number_id missing); turns will run but no WhatsApp replies will be sent.
```

**Solución:** pasa tanto `access_token` como `phone_number_id`.

### Los mensajes a uno de varios números de empresa no reciben respuesta

**Log:** `Ignoring WhatsApp messages sent to another business number`

**Causa:** el canal tiene un `phone_number_id` y el cambio del webhook indica otro distinto en
`metadata.phone_number_id`. El canal ignora esos mensajes, porque los respondería desde el número
equivocado. Los eventos de ejemplo enviados desde el panel de Meta pueden llevar un ID de número
ficticio y se ignoran por el mismo motivo.

**Solución:** comprueba que `phone_number_id` sea el ID del número que recibe los mensajes, no el
número de teléfono. Para atender varios números, crea un canal, un `Runner` y un almacén de
sesión por número, y entrega los eventos de cada número a su propio canal. Meta permite una
[URL de callback por número](https://developers.facebook.com/documentation/business-messaging/whatsapp/webhooks/override/).
Con una sola URL y un solo canal, los demás números no reciben respuesta.

### Un usuario sin número de teléfono visible empieza una conversación nueva

**Causa:** Meta omite el campo `from` cuando un usuario ha adoptado un nombre de usuario y su
número de teléfono no está disponible. El canal usa entonces como ID de sesión el ID de usuario de
`from_user_id` (*business-scoped user ID*), por ejemplo `US.13491208655302741918`, y envía la
respuesta a ese ID. Los metadatos tienen `user_id` en lugar de `phone`, y `on_24h_window_expired`
recibe el mismo ID. El canal no vincula ese ID con un número de teléfono, así que si Meta deja de
enviar el número de un usuario, o empieza a enviarlo, ese usuario tiene una sesión nueva. Meta
también cambia el ID cuando el usuario cambia su número de teléfono.

**Solución:** si tu código lee `phone` de los metadatos, o trata el ID de sesión como un número de
teléfono, contempla los dos tipos de remitente. Para mantener un solo historial por persona, vincula
los dos IDs en tu aplicación.

### Un mensaje de WhatsApp no recibe respuesta

**Log:** `Ignoring a WhatsApp message without a sender phone number or user ID`

**Causa:** el mensaje no tiene `from` ni un `from_user_id` válido, así que no hay a quién responder.
No se ejecuta ningún turno y el webhook responde HTTP 200.

**Solución:** revisa el payload que llega a tu webhook y cualquier servicio entre Meta y tu servidor
que lo modifique.

### Un mensaje de WhatsApp ya registrado no recibe respuesta después de un reinicio

**Causa:** la admisión es *at-most-once* cuando hay un `Runner` vinculado. El canal llama a `record_processed_message(wamid)` antes del turno en segundo plano y después responde HTTP 200. Si el proceso se detiene después de ese registro y antes de que el turno termine, el id queda guardado. Una entrega posterior del mismo `wamid` se omite, y el turno no se vuelve a ejecutar. No es una entrega *exactly-once*.

**Solución:** trata la respuesta ausente como un turno perdido. No esperes que el reintento de Meta de ese `wamid` lo ejecute. Los fallos del proveedor durante el turno en segundo plano son otro caso: la respuesta HTTP ya fue 200, y el usuario recibe `fallback_message`. Un HTTP 500 de una tienda que no implementa deduplicación, o de un bloqueo de SQLite que supera `busy_timeout`, significa que el id no se guardó, así que el reintento no se omite. Ver [Alcance y límites](ARCHITECTURE.md#alcance-y-límites).

---

## Timeouts

### Mensajes de WhatsApp respondidos con `fallback_message`

Cada mensaje de WhatsApp tiene dos límites separados, y cada uno registra un error distinto:

| Log (inicio) | Límite | Significado |
|---|---|---|
| `Session busy: wamid=... waited ...s (queue_timeout_seconds) behind earlier turns of the same session; its turn was not run.` | `queue_timeout_seconds` (120 por defecto) | El mensaje esperó demasiado detrás de turnos anteriores del mismo usuario. Su turno nunca se ejecutó y no se agregó nada al historial. |
| `Turn timed out after ...s (llm_timeout_seconds) ...; the turn was rolled back.` | `llm_timeout_seconds` (120 por defecto) | El turno en sí (llamadas al modelo, herramientas, handoffs) tardó demasiado. Se canceló y se revirtieron sus cambios en la sesión. |
| `Dispatch backstop expired after ...s ...` | `queue_timeout_seconds + llm_timeout_seconds` más un margen | `dispatch_async()` no terminó a tiempo; suele deberse a una sobrescritura que no llama a `Runner.run_async()`. |

La espera en la cola no consume `llm_timeout_seconds`, así que un mensaje puede tardar hasta `queue_timeout_seconds + llm_timeout_seconds` antes de su respuesta. Aumenta el límite que corresponda al log. `llm_timeout_seconds=None` o `inf` no pone límite al turno.

### `TimeoutError` desde `Runner.run_async(..., turn_timeout=...)` o `Runner.run(..., *, turn_timeout=...)`

**Causa:** el turno superó `turn_timeout` segundos y lanzó `asyncio.TimeoutError` (el `TimeoutError` integrado en Python 3.11+). `Runner.run()` reenvía el mismo valor, solo por palabra clave, y lanza el mismo error. El límite empieza cuando el turno obtiene su sesión, así que la espera detrás de otros turnos de la misma sesión no cuenta. El turno se cancela y la sesión (historial, agente activo, metadatos) se restaura antes de lanzar el error.

**Solución:** aumenta `turn_timeout`, o pasa `None` (el valor por defecto) para no tener límite. Una herramienta síncrona (`def`) que ya estaba en ejecución sigue corriendo en su hilo de trabajo después del timeout (y en `Runner.run()`, el cierre del event loop privado espera a ese hilo en el executor por defecto antes de lanzar `TimeoutError`, como máximo 300 segundos en Python 3.12+); consulta [Resiliencia y concurrencia en producción](../../README.es.md#resiliencia-y-concurrencia-en-producción) en el README.

### El turno siguiente de la misma sesión espera después de una tool síncrona

**Causa:** una tool `def` que ya empezó corre en un hilo de trabajo. `turn_timeout`, el `llm_timeout_seconds` de WhatsApp y la cancelación no la detienen. `Runner` protege esa sesión hasta que el callable retorna o lanza. Las demás sesiones no quedan protegidas por ese trabajo. `TimeoutError` o `fallback_message` pueden devolverse mientras la tool sigue en ejecución.

**Solución:** pon timeouts en la propia E/S de la tool y haz idempotentes los efectos externos. El rollback conversacional no los deshace. En `Runner.run()`, Python 3.12+ corta la espera del executor a los 300 segundos; la sesión sigue protegida hasta que el callable termina. Ver [Alcance y límites](ARCHITECTURE.md#alcance-y-límites).

### Una llamada al motor tarda más que `timeout`

**Causa:** `GeminiEngine(timeout_seconds=...)` (`30.0` por defecto) acota cada intento HTTP en total con `asyncio.wait_for`. `OpenAIEngine(timeout=...)` y `AnthropicEngine(timeout=...)` (`60.0` por defecto) pasan ese número a `httpx`, que lo aplica por separado a connect, read, write y pool. Un proveedor que sigue enviando el cuerpo de a poco puede permanecer dentro de cada ventana de lectura y terminar después de más tiempo de reloj que `timeout`. Ese fallo es un `ProviderError` cuyo mensaje incluye el nombre del tipo subyacente (`ReadTimeout`, `WriteTimeout`, `PoolTimeout` o `TimeoutError` en `GeminiEngine` o `attempt_timeout_seconds`). Los timeouts de lectura, escritura, pool y `attempt_timeout_seconds` no se reintentan. `ConnectError` y `ConnectTimeout` sí. Con el `max_retries` por defecto de 3, un contador compartido permite como máximo 3 reintentos después del primer intento (4 intentos). `GeminiEngine`, `OpenAIEngine` y `AnthropicEngine` lanzan `ConfigurationError` cuando `max_retries`, `base_delay` o `max_delay` es un booleano, negativo o no finito (`0` sigue siendo válido; `max_retries` tiene que ser un entero exacto). `GeminiEngine` también lanza `ConfigurationError` cuando `timeout_seconds` es un booleano, `0`, negativo, `None` o no finito. `OpenAIEngine` y `AnthropicEngine` reciben los ajustes de reintento solo por palabra clave (por defecto 3, `1.0` y `10.0`). La espera entre intentos queda fuera del timeout del motor y nunca supera `max_delay`. Gemini reintenta un timeout del intento completo solo cuando la traza muestra que la solicitud no había empezado a enviarse.

**Solución:** para acotar en total cada intento HTTP individual de `OpenAIEngine` o `AnthropicEngine` (sin incluir el backoff entre reintentos), pasa `attempt_timeout_seconds=...` solo por palabra clave (`None` por defecto). Para cancelar todo el trabajo asíncrono del turno (intentos al motor, el backoff entre ellos, tools asíncronas y handoffs), pasa `turn_timeout` a `Runner.run_async()` o a `Runner.run(..., *, turn_timeout=...)`, o configura `WhatsAppChannel(llm_timeout_seconds=...)` (`None` o `inf` no ponen límite de turno en WhatsApp). La espera del lock de la sesión no consume ese límite. Al vencer se restaura la sesión y se lanza `TimeoutError`. Una tool síncrona (`def`) que ya empezó no se detiene; la sesión queda protegida hasta que retorna. `CLIChannel(turn_timeout=None)` no tiene límite por defecto; pasa `turn_timeout`, solo por palabra clave, para reenviar un límite a `run()` en cada turno. Al vencer, el CLI muestra el timeout y lee la línea siguiente. `TelegramChannel(turn_timeout=None)` también queda sin límite hasta que configures un número positivo y finito; al vencer, el bot envía `fallback_message` y sigue en polling. Configúralo en producción cuando `concurrent_updates` es `False` o las tools son síncronas. Un `http_client` que pases conserva el timeout configurado en ese cliente: OpenAI y Anthropic entonces ignoran su parámetro `timeout` para la solicitud (aunque `attempt_timeout_seconds`, si está configurado, sigue acotando cada intento), y Gemini sigue aplicando `timeout_seconds` como límite total y también puede cortar antes por el timeout propio del cliente.

---

## Almacenes de sesión SQLite

### `sqlite3.OperationalError: database is locked`

**Causa:** cada conexión SQLite espera hasta 10 segundos (`busy_timeout`) a que termine otro escritor, como otro proceso o una herramienta externa con una transacción de escritura abierta. Pasado ese tiempo, la operación falla.

- En un turno del `Runner`, el error se propaga desde `run_async()`.
- Desde `0.6.0` el error es un `SessionStorageError`, que también es un `sqlite3.OperationalError`: puedes capturar cualquiera de los dos.
- En el webhook de WhatsApp, falla la escritura de deduplicación y la solicitud termina con HTTP 500 (`Message deduplication failed`). Ese mensaje y los siguientes de la entrega no se registran; los mensajes anteriores de la misma entrega se ejecutan igual, y el reintento de Meta procesa solo los que faltan.

**Solución:** evita transacciones de escritura largas de otras herramientas sobre el mismo archivo de base de datos. `SQLiteSessionStore` serializa los turnos de una sesión dentro de un mismo almacén y bucle de eventos; no coordina varios procesos. Los despliegues con varios procesos o nodos necesitan un almacén externo provisto por la aplicación.

### Las sesiones desaparecen después de reiniciar

**Causa:** `SQLiteSessionStore(":memory:")` guarda los datos en una base en memoria con caché compartida. No usa WAL, y sus datos se pierden al cerrar el almacén o al terminar el proceso.

**Solución:** usa una ruta de archivo, como `SQLiteSessionStore("sessions.db")`, para tener persistencia. Los almacenes en archivo usan WAL.

### Una caída durante un turno dejó la conversación anterior

**Causa:** un turno de `Runner` sobre `SQLiteSessionStore` acumula el historial, el agente activo y los metadatos, y los escribe una vez en `commit_turn()` cuando el turno está por retornar. Una caída antes de ese commit deja el turno ya commiteado. Las escrituras hechas fuera de un turno igual se commitean de inmediato. Los datos `:memory:` también se pierden al salir el proceso, incluso después de un commit dentro de ese proceso.

**Solución:** usa una ruta de archivo cuando la conversación tenga que sobrevivir a un reinicio. No esperes que varios procesos sobre un mismo archivo SQLite serialicen las sesiones. `busy_timeout` espera 10 segundos por una operación y no es un lock distribuido. Ver [Alcance y límites](ARCHITECTURE.md#alcance-y-límites).

### Quedan hilos o archivos abiertos después de cerrar la aplicación

**Solución:** cierra los almacenes de forma determinista con `with SQLiteSessionStore(...) as store:` o `store.close()`.

---

## Observabilidad por turno (`turn_id`)

### Cómo rastrear un turno completo en los logs

Cada turno activo ejecutado por `Runner` recibe un UUIDv4 único `turn_id` en el logger `chatflow_agent.runner`. El ID se genera una vez adquirido el candado de la sesión (después de cualquier espera en cola), y `duration_ms` mide únicamente la ejecución activa del turno, no la espera en cola.

Todos los registros del turno incluyen `[turn_id: <uuid>]` en el mensaje formateado y atributos estructurados en `LogRecord` (`extra`):

- `event`: `turn.start` (`INFO`), `turn.handoff` (`INFO`, con `target_agent_name`), `turn.end` (`INFO` en `success`, `WARNING` en `timeout` / `cancelled`, `ERROR` en `error`, con `outcome` y `duration_ms`), `turn.llm_call` (`DEBUG`, incluyendo los campos opcionales de `TurnUsage` `input_tokens`, `output_tokens`, `total_tokens`, `reasoning_tokens` solo cuando el proveedor los informa), `turn.tool_call` (`DEBUG`, con `tool_name`), `turn.tool_validation_error` (`WARNING`), `turn.tool_error` (`ERROR`) y `turn.rollback_error` (`ERROR`).
- `turn_id`, `session_id` y `agent_name` en cada evento.
- `error_type` (nombre de la clase de excepción) en fallos, timeouts, cancelaciones y errores de rollback.

Para reconstruir un turno en tus logs, habilita `INFO` (o `DEBUG` para ver `TurnUsage` por llamada LLM y eventos de ejecución de tools) en `chatflow_agent.runner` y filtra por `turn_id`:

```python
import logging

logging.getLogger("chatflow_agent.runner").setLevel(logging.INFO)
```

Cuando una tool falla con una excepción no manejada, el `[trace_id: <uuid>]` devuelto al modelo en el mensaje de error reutiliza exactamente el mismo UUID que el `turn_id` del turno, por lo que puedes buscar en los logs por `turn_id` o `trace_id`.

> [!NOTE]
> `turn_id` no se agrega a `AgentResponse` ni se persiste en el historial de la sesión. Los nuevos registros por turno nunca emiten mensajes del usuario, respuestas del modelo, argumentos de tools, claves API, mensajes crudos de excepciones ni tracebacks. El enmascaramiento automático cubre únicamente `session_id` numéricos con formato telefónico (7–15 dígitos, con `+` inicial opcional, como los de WhatsApp; por ejemplo `5491***432`). Otros formatos —como teléfonos con prefijo o separadores, direcciones de correo electrónico o tokens arbitrarios— no se enmascaran automáticamente.

---

## Logs de dependencias HTTP (`httpx` y `httpcore`)

### Aparecen tokens de bots o claves API en logs `INFO` o `DEBUG`

**Causa:** `chatflow-agent` no modifica los niveles globales de logging de bibliotecas de terceros. Cuando una aplicación configura el logger raíz en nivel `INFO` (por ejemplo con `logging.basicConfig(level=logging.INFO)`), `httpx` registra cada URL de solicitud, lo que expone credenciales presentes en la URL —en particular las rutas de la Bot API de Telegram en `TelegramChannel` (`/bot<TOKEN>/...`), `GeminiEngine(..., api_key_in_query=True)` (`?key=...`) o valores de `base_url` con credenciales embebidas. Habilitar `DEBUG` en `httpcore` emite eventos de conexión y transporte de bajo nivel y puede incluir cabeceras o metadatos de respuesta potencialmente sensibles según el servicio remoto y la versión de la dependencia.

**Solución:** eleva el nivel de los loggers `httpx` y `httpcore` al iniciar tu aplicación:

```python
import logging

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
```

En `GeminiEngine`, mantén `api_key_in_query=False` (el valor por defecto) siempre que tu proveedor o proxy admita la cabecera `x-goog-api-key`.

**Limitaciones:** esta configuración suprime los registros de solicitudes de `httpx`/`httpcore` en tu proceso Python, pero no redacta secretos en logs de acceso de proxies reversos, hooks personalizados de `httpx`, captura de variables locales (`locals()`) en herramientas APM ni otros loggers de terceros.

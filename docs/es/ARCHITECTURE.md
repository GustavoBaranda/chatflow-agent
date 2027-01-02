🌐 Idioma: [English](../ARCHITECTURE.md) | **Español**

# Descripción de Arquitectura — `chatflow-agent`

`chatflow-agent` es un framework Python asíncrono y multiproveedor para construir sistemas de IA conversacional con transferencias (*handoffs*) entre múltiples agentes, generación de esquemas y ejecución encapsulada de herramientas, persistencia transaccional de sesiones y canales de mensajería con salvaguardas integradas.

Este documento describe la arquitectura interna, las invariantes en tiempo de ejecución, el modelo de concurrencia y los límites entre subsistemas implementados en `src/chatflow_agent/`.

---

## Alcance y límites

`chatflow-agent` 0.5.3 garantiza un turno completo dentro de un proceso. Los puntos siguientes son límites de esta implementación. No son una lista de trabajo comprometido para una versión posterior. El README enuncia el mismo contrato en [Alcance y limitaciones](../../README.es.md#alcance-y-limitaciones). Las secciones posteriores describen los mecanismos; esta sección es el límite.

### Turnos completos

`Runner.run_async()` ejecuta el turno hasta poder devolver `AgentResponse`, o restaura el checkpoint y lanza. El único método de proveedor es [`BaseEngine.generate_turn_async()`](../../src/chatflow_agent/core/engines/base.py). Devuelve un [`EngineTurnResult`](../../src/chatflow_agent/core/engines/base.py) con `text`, `tool_calls`, `raw_response` y `usage` opcional ([`TurnUsage`](../../src/chatflow_agent/core/engines/base.py) o `None`) cuando la respuesta HTTP está completa. Los motores no aceptan un indicador de streaming, no entregan tokens y no exponen un callback de resultado parcial. La secuencia está en la [sección 3](#3-ciclo-de-vida-de-un-turno-y-flujo-de-ejecución).

### Concurrencia

Un lock de sesión cubre una instancia de almacén y un bucle de eventos en ejecución. Los turnos de otras sesiones no quedan retenidos por ese lock. `SessionStore` lanza [`CrossLoopTurnError`](../../src/chatflow_agent/exceptions.py) cuando la misma sesión ya está en uso en otro bucle, y descarta el lock ocioso cuando termina el último turno de ese bucle. `SQLiteSessionStore` mantiene un lock por `(bucle de eventos, session_id)` y no lanza `CrossLoopTurnError`; los turnos de bucles distintos pueden intercalarse. Ninguno de los dos almacenes serializa procesos separados ni instancias de almacén separadas. El `busy_timeout` de SQLite, de 10 segundos, espera una operación de base. No es un lock distribuido. Una tool, o una tarea o hilo que esa tool inicie, no puede empezar otro turno de la misma sesión: `run_async()` y `run()` lanzan `ReentrantTurnError`. `spawn_turn()` encola un turno posterior al actual. El detalle está en la [sección 4.2](#42-orquestación-concurrencia-y-ciclo-de-vida-del-turno-corerunnerpy) y en [Alcance de los locks](#46-tiendas-de-sesiones-concurrencia-en-sqlite-y-descarga-a-hilos-corememorypy).

### SQLite

Durante un turno de `Runner`, `SQLiteSessionContext` solo cambia la memoria. `commit_turn()` escribe el historial, el agente activo y los metadatos una vez, en una transacción `BEGIN IMMEDIATE`, cuando el turno está por retornar. Una caída antes de ese commit deja el turno ya commiteado. `add_message()`, `update_metadata()` y `set_active_agent()` fuera de un turno igual se commitean de inmediato. Un almacén en archivo usa WAL y `synchronous=NORMAL` y conserva ese archivo entre reinicios del proceso. `SQLiteSessionStore(":memory:")` usa caché compartida, no activa WAL y pierde sus datos al cerrar el almacén o al salir el proceso. Solo un `SQLiteSessionStore` exacto y en archivo (`type(store) is SQLiteSessionStore`) descarga esas llamadas a sus cuatro hilos de trabajo. Las subclases, las tiendas personalizadas y los almacenes `:memory:` no se descargan. El journal está en la [sección 4.3](#43-checkpoints-atomicidad-ante-fallos-y-rollback-corerunnerpy-corememorypy).

Los nombres de agente guardados en SQLite se resuelven en cada carga, no mediante un único callback del almacén. `Runner` pasa el grafo de agentes propio a `SQLiteSessionStore.get()` y `get_or_create()` (parámetro `agent_resolver`, solo por nombre), y el contexto conserva ese resolver para las llamadas posteriores a `refresh()`. Así, varios runners con grafos distintos pueden compartir un mismo almacén sin cambiar los agentes activos de los demás. Un nombre guardado que el runner que llama no puede resolver se registra como advertencia con el ID de sesión enmascarado. En ese caso, `get_or_create()` y `refresh()` usan el agente por defecto; `get()` devuelve un agente provisorio con el nombre guardado y sin instrucciones. `set_agent_resolver()` se mantiene como alternativa a nivel de almacén para llamadas directas que no pasan resolver.

### Tools síncronas

Una tool `def` corre en un hilo de trabajo. Cancelar la tarea que espera, `turn_timeout` o el `llm_timeout_seconds` de WhatsApp no detienen ese callable después de haber empezado. `Runner` protege el mismo `(store, session_id)` hasta que el callable retorna o lanza, incluso después de haber informado el timeout. Las demás sesiones no quedan protegidas por ese trabajo. `Runner.run()` espera después al executor por defecto de su bucle privado antes de lanzar `TimeoutError`; en Python 3.12+ esa espera se corta a los 300 segundos y puede lanzar mientras el callable sigue en ejecución. La sesión sigue protegida hasta que el callable termina. Ver [Barrera de cancelación de tools síncronas](#42-orquestación-concurrencia-y-ciclo-de-vida-del-turno-corerunnerpy).

### Admisión de WhatsApp

Con un `Runner` vinculado, `WhatsAppChannel` llama a `store.record_processed_message(wamid)` antes de encolar el turno en segundo plano y después responde HTTP 200. `Runner` siempre tiene un almacén de sesión. Si el proceso se detiene después de ese registro y antes de que el turno en segundo plano termine, el id permanece guardado. Una entrega posterior del mismo `wamid` se omite y el turno no se vuelve a ejecutar. Esa admisión es *at-most-once*, no una entrega *exactly-once*. Los fallos del proveedor dentro del turno en segundo plano se capturan, se responden al usuario con `fallback_message` y no cambian el HTTP 200 ya devuelto. Los fallos de admisión son distintos: `MessageDedupNotSupportedError` responde HTTP 500 con `detail` `Message deduplication is not available`, y cualquier otra excepción de la escritura de deduplicación, como una escritura que sigue bloqueada más allá de `busy_timeout`, responde HTTP 500 con `detail` `Message deduplication failed`. En ambos casos el id que falló y los siguientes de la misma entrega no se registran, así que un reintento posterior no los omite como duplicados. Los mensajes de esa entrega registrados antes del fallo siguen encolados y se ejecutan una vez; el reintento los omite como duplicados. El cuerpo de la respuesta también incluye `messages_queued`. Ver la [sección 4.7](#47-canales-y-seguridad-en-webhooks-channels). El canal registra en los logs solo los primeros 12 caracteres hexadecimales del hash SHA-256 de cada `wamid`. La deduplicación y los metadatos del mensaje siguen usando el identificador original.

### Tiendas de sesión personalizadas

`BaseSessionStore.supports_message_dedup` vale `False`. Los métodos heredados `is_message_processed()` y `record_processed_message()` lanzan [`MessageDedupNotSupportedError`](../../src/chatflow_agent/exceptions.py) y no aceptan el id. Una tienda personalizada que registra ids sobrescribe ambos métodos y asigna `supports_message_dedup = True`. Poner el indicador sin sobrescribir los métodos sigue lanzando. Sobrescribir solo uno deja al otro lanzando. Una tienda que nunca llama a esos métodos puede dejar el indicador en `False`; construirla no exige una implementación de deduplicación. `SessionStore`, `SQLiteSessionStore` y las subclases que heredan esos métodos ya ponen el indicador y conservan su TTL y su SQL actuales. El párrafo de deduplicación de la [sección 4.6](#46-tiendas-de-sesiones-concurrencia-en-sqlite-y-descarga-a-hilos-corememorypy) es el mismo contrato.

### Voz y audio

El paquete no tiene una API de voz a texto, de texto a voz ni de audio. Los canales no transcriben audio. Un ítem `messages` de WhatsApp cuyo `type` no es `text` no se envía al motor. Cuando `access_token` y `phone_number_id` están configurados, la tarea en segundo plano envía `unsupported_media_message`. Los eventos `reaction` y `system` se confirman y se ignoran.

---

## 1. Principios Arquitectónicos

1. **Ejecución Asíncrona con Protección del Bucle de Eventos:** La evaluación central (`Runner.run_async`, motores, herramientas y canales) se ejecuta de forma nativa sobre `asyncio`. Las operaciones bloqueantes de disco se descargan a un pool dedicado de hilos trabajadores únicamente para una instancia exacta de `SQLiteSessionStore` basada en archivo (`type(store) is SQLiteSessionStore`); las subclases y tiendas personalizadas no se descargan automáticamente.
2. **Agnosticismo Multiproveedor (Cero Lock-In):** Cada `Agent` resuelve su motor LLM de forma independiente. Un agente de triaje ejecutándose en Gemini REST puede transferir la conversación en medio de un turno a un especialista ejecutándose en Claude (Anthropic REST), GPT/serie-o (OpenAI), Grok (xAI), DeepSeek, Groq o un modelo local mediante Ollama/vLLM.
3. **Resultados de herramientas y metadatos serializables en JSON:** Los valores devueltos por las herramientas y los metadatos de sesión deben ser compatibles con JSON. `datetime`/`date`/`time` se convierten a cadenas ISO-8601 y los modelos Pydantic usan `model_dump(mode="json")`. La persistencia de metadatos de sesión es estricta: los objetos no soportados lanzan `JsonCodecError` (un `ChatFlowError`) en lugar de guardarse como cadenas, y `SQLiteSessionStore` rechaza `NaN`, `Infinity` y `-Infinity` en los metadatos que escribe (las filas guardadas por versiones anteriores se siguen cargando). La codificación hacia el proveedor puede seguir convirtiendo hojas restantes con `str(...)`. Un resultado de herramienta que aun así no se puede codificar, como uno con una referencia circular o una clave de diccionario que no es cadena, se convierte en un `ToolResult` de error con el `trace_id` del turno, igual que los demás fallos de herramientas, y el turno continúa; el valor original no se registra ni se envía al modelo. Los motores comparten este códec para que OpenAI-compatible, Anthropic y Gemini codifiquen el mismo payload de la misma forma.
4. **Checkpoints de Turno y Rollback Consciente de Conflictos:** Antes de evaluar un turno, `Runner` captura una instantánea (*checkpoint*) del historial de mensajes, el agente activo y los metadatos de la sesión. Si ocurre una excepción no controlada o `asyncio.CancelledError` a mitad del turno, `Runner` solicita el rollback mediante `session.restore_history(...)`. En SQLite, la restauración es completa cuando ningún escritor externo concurrente modificó la sesión; de lo contrario, las reglas conscientes de conflictos de la sección 4.3 preservan los cambios externos y pueden producir una restauración parcial.
5. **Serialización por Sesión y Prevención de Interbloqueos (*Deadlocks*):** Los mensajes concurrentes para un mismo `session_id` se serializan en orden de llegada mediante un `asyncio.Lock` por sesión dentro de una instancia de tienda y un bucle de eventos en ejecución. No es un lock entre procesos ni entre bucles de eventos. En `SessionStore`, `Runner.run_async()` y `Runner.reset_session_async()` lanzan [`CrossLoopTurnError`](../../src/chatflow_agent/exceptions.py) cuando esa sesión ya está en uso en otro bucle de eventos, en lugar de esperar el lock compartido (una espera que puede colgarse en Python 3.13). Cuando termina el último turno de ese bucle, la tienda descarta el lock ocioso para que el bucle siguiente cree uno nuevo. `SQLiteSessionStore` mantiene un lock por `(bucle de eventos, session_id)` y sigue sin serializar turnos entre bucles. La reentrada en línea sobre la misma sesión desde dentro de una herramienta se detecta de inmediato mediante seguimiento de linaje en `ContextVar` y se rechaza con `ReentrantTurnError`.
6. **Fronteras Seguras Donde Corresponden:** `WhatsAppChannel` aplica por defecto validación de firmas *fail-closed*, comparación de tokens en tiempo constante, límites de tamaño de payload, deduplicación atómica de mensajes y enmascaramiento de teléfonos para privacidad. Los motores de proveedor aplican por separado el aislamiento de credenciales; estas garantías específicas de WhatsApp no se aplican automáticamente a todos los canales.

---

## 2. Diagrama de Componentes del Sistema

```mermaid
flowchart TD
    subgraph Channels["Canales de Comunicación (channels/)"]
        CLI["CLIChannel<br/>Terminal Interactiva"]
        WA["WhatsAppChannel<br/>Webhook FastAPI + HMAC-SHA256"]
        TG["TelegramChannel<br/>Polling Asíncrono y Guardas Admin"]
    end

    subgraph Orchestration["Orquestación Central (core/runner.py)"]
        Runner["Runner<br/>Bucle de Turno, Timeouts y Rollback"]
        Pool["_ClientPool<br/>Pool HTTP por Loop (async with runner)"]
        Registry["Registro de Agentes<br/>Descubrimiento de Árbol y Auth de Handoff"]
    end

    subgraph Memory["Persistencia de Sesiones (core/memory.py)"]
        MemStore["SessionStore / SessionContext<br/>RAM en Memoria + asyncio.Lock"]
        SQLStore["SQLiteSessionStore / SQLiteSessionContext<br/>WAL en Archivo / Memoria con Caché Compartida + Diario"]
    end

    subgraph Agents["Agentes y Herramientas (core/agent.py, core/tools.py)"]
        Agent["Agent<br/>Instrucciones, Modelo y Configuración"]
        Tool["Tool / @agent.tool<br/>Generación de Esquema y Ejecución Encapsulada"]
        Handoff["Herramienta Sintética de Handoff<br/>transfer_to_&lt;agent_name&gt;"]
    end

    subgraph Engines["Capa de Motores LLM (core/engines/)"]
        Factory["resolve_engine()<br/>Resolutor de 7 Niveles de Precedencia"]
        Gemini["GeminiEngine<br/>Gemini REST API (httpx)"]
        OpenAI["OpenAIEngine<br/>OpenAI-Compatible REST API (httpx)"]
        Anthropic["AnthropicEngine<br/>Anthropic Messages REST API (httpx)"]
    end

    CLI --> Runner
    WA --> Runner
    TG --> Runner

    Runner --> Pool
    Runner --> Registry
    Runner --> MemStore
    Runner --> SQLStore
    Runner --> Agent

    Agent --> Tool
    Agent --> Handoff
    Runner --> Factory

    Factory --> Gemini
    Factory --> OpenAI
    Factory --> Anthropic
    Pool -.->|"Presta httpx.AsyncClient compartido"| Gemini
```

---

## 3. Ciclo de Vida de un Turno y Flujo de Ejecución

El siguiente diagrama de secuencia ilustra la ruta de ejecución exacta de `Runner.run_async(session_id, user_message)` desde la entrada hasta su finalización o reversión (*rollback*):

```mermaid
sequenceDiagram
    autonumber
    participant Caller as Canal / Invocador
    participant Runner as Runner
    participant Store as SessionStore / SQLiteSessionStore
    participant Session as SessionContext / SQLiteSessionContext
    participant Engine as BaseEngine (Gemini / OpenAI / Anthropic)
    participant Tool as Tool / Handoff

    Caller->>Runner: await run_async(session_id, user_message, metadata, turn_timeout)
    Runner->>Runner: Verificar ContextVar _turn_lineage (lanzar ReentrantTurnError si está activo)

    alt type(store) is SQLiteSessionStore y store está basado en archivo
        Runner->>Store: Adquirir lock compartido del loop vía _session_lock(session_id) (con queue_timeout opcional)
        Runner->>Store: get_or_create(session_id, starting_agent, metadata) vía _run_blocking
        Store-->>Runner: session
    else tienda en memoria o personalizada
        Runner->>Store: get_or_create(session_id, starting_agent, metadata)
        Store-->>Runner: session
        Runner->>Session: Adquirir session.lock (con queue_timeout opcional)
    end

    Runner->>Runner: Esperar trabajo síncrono residual de esta sesión (dentro del límite de cola)

    opt session soporta refresh() (SQLiteSessionContext)
        Runner->>Session: session.refresh() (vía _run_blocking)
    end

    Runner->>Runner: Capturar checkpoint (history, active_agent, metadata)
    Note over Session: SQLiteSessionContext deja las escrituras del turno en memoria hasta commit_turn()
    Runner->>Session: add_message(Message(role=USER, content=user_message))

    loop Hasta max_tool_iterations (por defecto 10)
        Runner->>Engine: resolve_engine(current_agent) y await generate_turn_async(current_agent, session.history)
        Engine-->>Runner: EngineTurnResult(text, tool_calls)

        alt Sin tool_calls devueltos
            Runner->>Session: add_message(Message(role=MODEL, content=text))
            Runner-->>Caller: Devolver AgentResponse
        else Contiene tool_calls
            Runner->>Session: add_message(Message(role=MODEL, content=text, tool_calls=tool_calls))
            loop Para cada tool_call en el lote
                Runner->>Tool: await tool.execute_async(**args)
                alt El resultado es Handoff(target_agent_name)
                    Runner->>Runner: _resolve_handoff_target(current_agent, target_agent_name)
                    alt Destino no declarado en current_agent.handoffs
                        Runner-->>Runner: Lanzar AgentHandoffError (activa rollback, antes de comprobar el límite)
                    else Destino autorizado
                        Runner->>Runner: handoff_counter += 1
                        alt handoff_counter > max_handoffs_per_turn
                            Runner-->>Runner: tool_results.append(ToolResult(is_error=True,<br/>content="Maximum agent transfers exceeded..."))
                            Note over Runner: Los tool_calls restantes del lote reciben ToolResults de error por omisión (se sale del loop)
                        else Dentro del límite de handoffs
                            Runner->>Session: set_active_agent(target_agent, raw_output.context_updates)
                            Runner-->>Runner: tool_results.append(ToolResult({status: HANDOFF_SUCCESS,<br/>transferred_to: target_agent.name,<br/>reason: raw_output.reason or "Specialist routing"}))
                            Note over Runner: Las tool_calls restantes de la respuesta reciben ToolResults de error por omisión (el bucle termina); el agente nuevo responde en la siguiente iteración
                        end
                    end
                else Resultado de herramienta estándar
                    Runner-->>Runner: content = to_jsonable(raw_output, max_bytes=max_tool_output_bytes)
                    Runner-->>Runner: tool_results.append(ToolResult(content=content))
                end
            end
            Runner->>Session: add_message(Message(role=TOOL, tool_results=tool_results))
        end
    end

    opt Excepción no controlada o asyncio.CancelledError en cualquier paso posterior al checkpoint
        Runner->>Session: restore_history(checkpoint_history, active_agent=checkpoint_agent, metadata=checkpoint_metadata)
        Runner-->>Caller: Relanzar Exception / CancelledError / TimeoutError
    end
```

---

## 4. Análisis Profundo de Subsistemas Centrales

### 4.1. Agentes y Registro de Capacidades (`core/agent.py`)

[`Agent`](../../src/chatflow_agent/core/agent.py) es una entidad ligera y componible que representa un rol o habilidad especialista:

- **Parámetros de Configuración:** `name` (obligatorio y validado como no vacío), `instructions` (cadena o invocable sin argumentos), `model` (opcional solo para Gemini: sin `provider` ni `base_url`, o con `provider="gemini"`/`"google"`, toma el valor interno `DEFAULT_GEMINI_MODEL`, `"gemini-3.5-flash-lite"`; con cualquier otro `provider` o con un `base_url`, omitirlo lanza `ConfigurationError` al crear el agente, [#296](https://github.com/GustavoBaranda/chatflow-agent/issues/296)), `tools`, `handoffs`, `provider`, `base_url`, `api_key`, `engine` y el parámetro solo por palabra clave `handoff_description` (cadena opcional no vacía ni solo espacios, o `None`; los valores inválidos lanzan `ConfigurationError`). El constructor no expone parámetros `temperature` ni `timeout` y no valida que `model` sea no vacío.
- **Registro de Herramientas:** Las herramientas pueden pasarse a `Agent(tools=[...])` como instancias de [`Tool`](../../src/chatflow_agent/core/tools.py) o funciones puras de Python (envueltas automáticamente en `Tool(fn)`), o bien registrarse declarativamente mediante el decorador `@agent.tool` (`@agent.tool` o `@agent.tool(name="...", description="...")`).
- **Herramientas Sintéticas de Handoff (`get_all_tools`, `_create_handoff_tool`):** Por cada [`Agent`](../../src/chatflow_agent/core/agent.py) destino listado en `agent.handoffs`, el agente sintetiza una instancia dedicada de [`Tool`](../../src/chatflow_agent/core/tools.py) llamada `transfer_to_<sanitized_target_name>` (con desambiguación determinista ante colisiones). Cuando `target_agent.handoff_description` está definido, se usa literalmente como descripción de la herramienta; cuando es `None`, la descripción usa solo el nombre del agente destino (`Hand off the dialogue to '<target_agent.name>'.`) sin leer `target_agent.instructions` ni evaluar instrucciones invocables. Al invocarla devuelve un valor [`Handoff`](../../src/chatflow_agent/types.py) sin mutar estado compartido.

### 4.2. Orquestación, Concurrencia y Ciclo de Vida del Turno (`core/runner.py`)

[`Runner`](../../src/chatflow_agent/core/runner.py) coordina las sesiones, los motores, la ejecución de herramientas y las transiciones multiagente:

- **Registro del Grafo de Agentes e Integridad (`_register_agent_tree`, `_resolve_handoff_target`):**
  - Al inicializarse, `Runner` recorre y registra el grafo alcanzable desde `starting_agent`. Un destino añadido posteriormente solo se autoriza si está declarado en el agente actual; su grafo se valida y registra al resolver ese handoff.
  - **Rechazo de Nombres Duplicados:** Si dos instancias distintas y alcanzables de `Agent` comparten un `name`, el registro o la resolución tardía lanza `ValueError` sin actualizar parcialmente el registro.
  - **Protección del Registro Manual:** Los nombres registrados mediante `runner.register_agent(agent)` se rastrean en `_manual_agent_names` y no pueden ser reemplazados silenciosamente por una mutación tardía de handoff.
- **Detección de Reentrancia (`_turn_lineage`) y Turnos Diferidos (`spawn_turn`):**
  - `Runner` rastrea los pares `(session_store, session_id)` activos en la `ContextVar` `_turn_lineage`.
  - Si una herramienta o callback invoca `await runner.run_async(session_id, ...)` para una sesión que ya se está ejecutando en la cadena de llamadas actual, `Runner` lanza [`ReentrantTurnError`](../../src/chatflow_agent/exceptions.py) de inmediato en lugar de bloquearse indefinidamente esperando `session.lock`. En `SessionStore`, una llamada que llega desde otro bucle de eventos mientras la sesión está en uso lanza [`CrossLoopTurnError`](../../src/chatflow_agent/exceptions.py); `turn_timeout` no se aplica a ese rechazo, y el mismo bucle sigue encolando en `session.lock` bajo `queue_timeout`.
  - Las herramientas que necesiten programar un turno de seguimiento para su misma sesión pueden invocar `runner.spawn_turn(session_id, user_message, metadata=...)`. `spawn_turn` limpia `_turn_lineage` y `_dispatch_limits` en una copia del contexto y programa una `asyncio.Task` independiente (retenida en `runner._spawned_turns`) que esperará a que el turno actual libere `session.lock`.
  - `Runner.run()` es dueño de su bucle de eventos, así que antes de cerrarlo espera todos los turnos encolados en él con `spawn_turn()`, incluidos los que encola otro turno de seguimiento. Devuelve la respuesta del primer turno. `turn_timeout`, si está definido, también limita esa espera en su conjunto. `run()` deja de esperar cuando ese tiempo vence, cuando el primer turno falla (se revirtió, y su error debe llegar sin demora a quien llamó) o cuando se interrumpe: cancela y revierte los turnos de seguimiento que no terminaron, y los cuenta por motivo en un `WARNING` sin IDs de sesión. Sin `turn_timeout`, los turnos de seguimiento que nunca dejan de encolar otros mantienen a `run()` esperando indefinidamente. Las demás tareas en segundo plano se siguen cancelando cuando terminan los turnos, y `run()` espera su limpieza. En un cierre normal, un turno encolado por una de esas limpiezas se completa solo si termina durante esa espera, por ejemplo porque la limpieza lo espera; si no, se cancela y se cuenta en el mismo `WARNING`. Tras una interrupción, puede cancelarse antes de empezar. `CLIChannel` despacha mediante `run()`, así que se aplica lo mismo. `run_async()` no espera los turnos de seguimiento.
- **Timeout de Cola vs. Timeout de Ejecución del Turno:**
  - `Runner` distingue entre el tiempo de espera por una sesión ocupada y la ejecución del turno en sí:
    - **Timeout de Cola (`_SessionWaitTimeout`):** Limita cuánto tiempo espera un invocador para adquirir el lock de sesión y, después de adquirirlo, por trabajo síncrono residual de un turno anterior cancelado o vencido (configurado mediante `_dispatch_limits` desde los canales).
    - **Timeout de Turno (`_TurnTimeout`):** Limita la ejecución de `_execute_turn()` una vez adquirido `session.lock` (configurado mediante `run_async(..., turn_timeout=...)`, `TelegramChannel(turn_timeout=...)` o `llm_timeout_seconds` de WhatsApp). Ambos lanzan `TimeoutError` al expirar.
- **Barrera de Cancelación para Herramientas Síncronas:** Las herramientas síncronas se ejecutan en hilos trabajadores y no pueden detenerse a la fuerza al cancelar la tarea que las espera. `Runner` rastrea su vida real por `(session_store, session_id)` e impide que comience el siguiente turno de esa sesión hasta que termine el trabajo síncrono residual. Esta barrera es independiente del `asyncio.Lock` de la sesión y no serializa sesiones distintas.
- **Tamaño de los resultados de herramientas.** `Runner(agent, max_tool_output_bytes=4096)` mide cada valor devuelto al convertirlo a JSON, incluidas las comillas, los espacios y los escapes de caracteres no ASCII de `json.dumps`. Si supera el límite, solo se guarda y se envía al modelo `{"truncated": true}`. La herramienta ya se ejecutó con éxito. El mínimo de 19 bytes permite incluir este marcador. Los valores inválidos provocan `ConfigurationError`. El límite no se aplica a transferencias, errores del framework ni mensajes anteriores.
- **Verificación de Handoffs y Guardas de Bucle (`_resolve_handoff_target`):**
  - Cuando una herramienta devuelve un [`Handoff`](../../src/chatflow_agent/types.py), `Runner` verifica que su destino esté declarado actualmente en `current_agent.handoffs` y coincida con la instancia autorizada. Los destinos no autorizados o desconocidos lanzan [`AgentHandoffError`](../../src/chatflow_agent/exceptions.py).
  - Si un turno excede `max_handoffs_per_turn` (por defecto `5`), `Runner` registra un [`ToolResult`](../../src/chatflow_agent/types.py) de error, **omite las llamadas a herramientas restantes de ese lote** preservando la paridad llamada/resultado y permite que el agente actual genere una respuesta final.
  - Después de un handoff exitoso, las llamadas a herramientas restantes de la misma respuesta del modelo no se ejecutan, ni con el agente anterior ni con el nuevo. Cada una recibe un `ToolResult` de error que indica que se omitió por la transferencia, preservando la paridad llamada/resultado, y el agente nuevo decide en la siguiente iteración. Con dos handoffs en una misma respuesta, solo vale el primero.
  - Si se agota `max_tool_iterations` (por defecto `10`) antes de una respuesta de texto final, `Runner` lanza `MaxIterationsError` y restaura la sesión al estado previo al turno. La excepción incluye el agente activo, el límite y los nombres de las herramientas ejecutadas. Los efectos de las herramientas persisten.
- **Observabilidad por turno (`turn_id`):** Una vez obtenido el candado de la sesión, `run_async()` crea un `turn_id` UUIDv4 y registra `turn.start`; después registra `turn.end` con `outcome` (`success`, `timeout`, `cancelled` o `error`) y `duration_ms`, medido con `time.monotonic()` solo alrededor del turno, así que la espera en la cola queda excluida. Dentro de `_execute_turn()`, `turn.llm_call` (`DEBUG`) sigue a cada llamada al motor con los contadores de [`TurnUsage`](../../src/chatflow_agent/core/engines/base.py) del proveedor que no son `None`; `turn.tool_call`, `turn.tool_validation_error`, `turn.tool_error` y `turn.handoff` siguen a la ejecución de herramientas; `turn.rollback_error` informa una restauración fallida. Todos los eventos van al logger `chatflow_agent.runner` mediante `_log_turn_event()`, que agrega `event`, `turn_id`, `session_id` y `agent_name` como atributos del `LogRecord`, enmascara los IDs de sesión con forma de número de teléfono e ignora los fallos de logging, para que el logging no pueda romper un turno. Los eventos llevan nombres de clase de excepción, nunca mensajes de excepción, tracebacks, contenidos de mensajes ni argumentos de herramientas. El `[trace_id: ...]` de un error de herramienta es el mismo UUID que el `turn_id`. `turn_id` no forma parte de `AgentResponse` ni del historial guardado. La tabla de eventos está en el README ([Registro por turno y uso de tokens](../../README.es.md#registro-por-turno-y-uso-de-tokens)) y en [Solución de problemas](TROUBLESHOOTING.md#observabilidad-por-turno-turn_id).

### 4.3. Checkpoints, Atomicidad ante Fallos y Rollback (`core/runner.py`, `core/memory.py`)

`Runner` crea un checkpoint para cada turno e intenta revertirlo ante fallos de la siguiente manera:

1. **Refresco Previo y Checkpoint:** Tras adquirir `session.lock` (y llamar a `session.refresh()` en `SQLiteSessionContext`), `Runner._execute_turn()` captura:
   - `checkpoint_history = list(session.history)`
   - `checkpoint_agent = session.active_agent`
   - `checkpoint_metadata = copy.deepcopy(session.metadata)`
2. **Reversión Automática mediante `session.restore_history(...)`:**
   - Si una `Exception` no controlada (como [`ProviderError`](../../src/chatflow_agent/exceptions.py), [`AgentHandoffError`](../../src/chatflow_agent/exceptions.py) o [`SessionDeletedError`](../../src/chatflow_agent/exceptions.py)), `asyncio.CancelledError` u otra `BaseException`, como `SystemExit` o `KeyboardInterrupt` lanzada por una herramienta, sale del cuerpo del turno, `_execute_turn()` la captura, llama a `Runner._roll_back()` y luego vuelve a lanzarla. Cuando vence el timeout configurado del turno, `_within()` cancela `_execute_turn()`; esa ruta interna de `CancelledError` realiza el rollback antes de que `_within()` lance `TimeoutError` al llamador. `GeneratorExit` es la única excepción que se vuelve a lanzar sin rollback, porque una corrutina que se está cerrando no puede esperar la restauración.
     ```python
     session.restore_history(
         checkpoint_history,
         active_agent=checkpoint_agent,
         metadata=checkpoint_metadata,
     )
     ```
   - El rollback se ejecuta con `must_run=True` dentro de `_run_blocking()`, protegiendo la restauración hasta su finalización incluso si la tarea que espera es cancelada durante el proceso. Si `restore_history` falla por sí mismo, su excepción se registra en el log y se propaga para que un turno nunca se reporte como revertido si su estado almacenado quedó inconsistente.
   - Los fallos de llamadas a herramientas normalmente se capturan dentro del turno, se registran con un ID de traza y se devuelven al modelo como valores `ToolResult` de error. El rollback restaura el estado de sesión administrado por el framework, pero no puede deshacer efectos externos ya producidos por una herramienta.
   - *(Nota: `SessionContext.rollback_to(checkpoint_len)` y `SQLiteSessionContext.rollback_to(checkpoint_len)` también existen en las clases de sesión para truncar el historial por longitud, pero `Runner._roll_back()` invoca `session.restore_history(...)` para solicitar conjuntamente la restauración de los mensajes podados por `max_turns`, `active_agent` y `metadata`. `SessionContext` reemplaza la instantánea; SQLite sigue las rutas completa o consciente de conflictos descritas a continuación.)*
3. **Diario por Turno en `SQLiteSessionContext`:**
   - Durante un turno de `Runner`, `add_message()`, `update_metadata()`, `set_active_agent()` y `clear_history()` cambian solo la memoria. La poda de `max_turns`, que conserva cada mensaje `Role.SYSTEM`, también queda en memoria. El archivo no se actualiza y no hay una transacción de escritura abierta durante la llamada al proveedor ni durante las tools. `get()` y un `get_or_create()` nuevo durante el turno cargan el commit anterior, no este buffer. `SessionStore` en memoria no cambia: no tiene un archivo que pueda quedar a medias.
   - Cuando el turno devuelve una respuesta de texto final, `commit_turn()` escribe esa memoria en una transacción `BEGIN IMMEDIATE`. Primero actualiza `chatflow_sessions` y lanza `SessionDeletedError` si esa fila ya no está, antes de modificar cualquier fila de `chatflow_messages`. Si el turno no llamó a `clear_history()`, inserta solo los mensajes agregados durante el turno y aplica la misma poda de `max_turns` que `add_message()` (cada fila `Role.SYSTEM` se conserva), así las filas anteriores mantienen su `id` y `created_at`. Si el turno sí llamó a `clear_history()`, borra los mensajes previos e inserta el historial escrito después de ese clear. Un crash antes de ese commit deja el turno commiteado anterior: historial, agente activo y metadata. Las llamadas directas fuera de un turno siguen commiteando al instante.
   - Si `commit_turn()` lanza (`SessionDeletedError`, `OperationalError`, `CancelledError` o cualquier otra excepción), esa transacción hace rollback, `restore_history()` devuelve la memoria al checkpoint y un bloque `finally` deja el journal inactivo.
   - `restore_history()` sigue comprobando si hubo otro escritor dentro de `BEGIN IMMEDIATE`. Un turno que no commiteó no reescribe un checkpoint que sigue coincidiendo, así que los `id` y `created_at` de las filas no cambian. Si otro escritor modificó la sesión, solo se revierten los cambios en disco de este turno (no hay ninguno hasta `commit_turn()`), se registra la misma advertencia y una sesión eliminada no se recrea.
   - Las filas que este turno habría podado siguen en disco hasta `commit_turn()`. Un turno fallido no tiene que reinsertarlas. La ruta de conflicto de abajo sigue aplicando cuando un turno sí escribió filas:
     - **Sin escrituras externas concurrentes:** Reemplaza las filas de la sesión con `checkpoint_history` y restaura `active_agent` y `metadata`.
     - **Con escrituras externas concurrentes detectadas:** Elimina los `_turn_inserted_ids` del turno que todavía estén presentes. Reinserta `_turn_pruned_rows` con sus IDs de fila originales (su `created_at` se regenera mediante `DEFAULT CURRENT_TIMESTAMP`, no se restaura) solamente cuando `removed_by_others` está vacío; si otro escritor eliminó filas del checkpoint, deja esas filas podadas sin restaurar. Restaura el agente activo o los metadatos únicamente cuando el valor almacenado actual todavía coincide con el último valor escrito por este turno, y no recrea una sesión eliminada por otro escritor. Esta ruta consciente de conflictos prioriza preservar los cambios externos en vez de garantizar una restauración completa del checkpoint.

**Los metadatos del primer turno se guardan antes de ese checkpoint.** `Runner.run_async()` pasa `metadata` a `get_or_create()` antes de que `_execute_turn()` tome la instantánea anterior. Si la sesión todavía no existe, esa llamada guarda los metadatos recibidos y el agente inicial, y el checkpoint copia ambos. Esos valores permanecen si ese primer turno falla, se cancela o supera `turn_timeout`: la sesión queda creada, con esos metadatos iniciales, el agente inicial y el historial vacío. `run_async()` vuelve a fusionar los mismos metadatos dentro del turno; esa segunda fusión no agrega nada respecto del checkpoint. Las claves que aparecen solo después del checkpoint —`context_updates` de un handoff, o los metadatos pasados a un `run_async()` posterior— se eliminan cuando ese turno se revierte. Un turno posterior que falla, se cancela o vence el timeout restaura los metadatos, el historial y el agente activo capturados en su propio checkpoint.

`WhatsAppChannel` y `TelegramChannel` envían metadatos del canal en cada despacho (`channel`, `phone` y `wamid`; `channel`, `chat_id` y `username`). Un interlocutor nuevo cuyo primer turno no termina conserva esos valores. En un `SQLiteSessionStore` respaldado por archivo permanecen en `chatflow_sessions` después de cerrar y reabrir el store, sin filas en `chatflow_messages`. Una aplicación que no deba conservar esa sesión llama a `store.delete(session_id)`.

### 4.4. Resolución Multiproveedor y Ejecución de Motores (`core/engines/`)

Todas las integraciones LLM implementan [`BaseEngine`](../../src/chatflow_agent/core/engines/base.py) (`async def generate_turn_async(agent, history) -> EngineTurnResult`).

> [!NOTE]
> `Agent(engine=...)` y `Runner(engine=...)` se anotan como `BaseEngine | None`. En tiempo de ejecución comprueban `isinstance(engine, BaseEngine)`, por lo que se acepta un motor registrado de forma virtual con `BaseEngine.register()`. Los verificadores de tipos estáticos como Mypy no reconocen las subclases virtuales e informan un error `arg-type` para ese motor. Para evitarlo, conviene heredar explícitamente de `BaseEngine` (recomendado) o pasar `cast(BaseEngine, engine)`.

#### Precedencia de 7 Niveles en la Resolución de Motores (`resolve_engine`)

Cuando `Runner` evalúa un turno para `current_agent`, [`resolve_engine()`](../../src/chatflow_agent/core/engines/factory.py) selecciona el motor siguiendo este orden estricto, con validación fail-fast temprana al inicializar `Agent` y `Runner`:

1. **Motor Explícito en el Agente (`agent.engine`):** Utiliza la instancia de `BaseEngine` asignada directamente al agente (debe ser instancia de `BaseEngine`, de lo contrario levanta [`ConfigurationError`](../../src/chatflow_agent/exceptions.py)).
2. **Nombre de Proveedor Explícito (`agent.provider`):** Se valida estrictamente contra el conjunto de proveedores soportados (`gemini`, `google`, `openai`, `grok`, `xai`, `deepseek`, `groq`, `ollama`, `gemma`, `anthropic`, `claude`). Proveedores no soportados levantan [`ConfigurationError`](../../src/chatflow_agent/exceptions.py) inmediatamente y nunca derivan a heurísticas de prefijo de modelo.
   - `"gemini"`, `"google"` → [`GeminiEngine`](../../src/chatflow_agent/core/engines/gemini.py). Combinar con un `base_url` personalizado levanta `ConfigurationError` (utiliza `GOOGLE_GEMINI_BASE_URL` en su lugar).
   - `"openai"`, `"grok"`, `"xai"`, `"deepseek"`, `"groq"`, `"ollama"`, `"gemma"` → [`OpenAIEngine`](../../src/chatflow_agent/core/engines/openai_compatible.py)
   - `"anthropic"`, `"claude"` → [`AnthropicEngine`](../../src/chatflow_agent/core/engines/anthropic.py)
3. **URL Base Personalizada (`agent.base_url`):** Cuando se omite `provider` pero se define `base_url`, enruta hacia [`OpenAIEngine`](../../src/chatflow_agent/core/engines/openai_compatible.py). Endpoints remotos no locales exigen una `api_key` explícita y levantan `ConfigurationError` tempranamente al inicializar el Runner si se omite.
4. **Motor por Defecto Explícito del Runner (`Runner(engine=...)` con `prefer_default_engine=True`):** Tiene prioridad sobre las heurísticas de prefijo de modelo cuando el agente no especificó un `engine`, `provider` o `base_url` explícito.
5. **Heurísticas por Prefijo de Modelo (`agent.model`):**
   - prefijo literal `claude-` → [`AnthropicEngine`](../../src/chatflow_agent/core/engines/anthropic.py)
   - `gpt-*`, `o1*`, `o3*`, `chatgpt-*`, `text-embedding-*`, `dall-e*` → [`OpenAIEngine`](../../src/chatflow_agent/core/engines/openai_compatible.py) (`provider="openai"`)
   - `grok*` → [`OpenAIEngine`](../../src/chatflow_agent/core/engines/openai_compatible.py) (`provider="grok"`)
   - prefijo literal `deepseek-` → [`OpenAIEngine`](../../src/chatflow_agent/core/engines/openai_compatible.py) (`provider="deepseek"`)
   - `gemma*`, `llama*`, `mistral*`, `qwen*`, `phi*` → [`OpenAIEngine`](../../src/chatflow_agent/core/engines/openai_compatible.py) (`provider="ollama"`)
6. **Motor de Fallback:** Utiliza `default_engine` cuando se proporcionó uno y ninguna regla anterior coincidió. Aplica a modelos Gemini y a modelos sin un prefijo de proveedor reconocido (por ejemplo `o4-mini`, que intencionalmente deriva al motor por defecto). Si `agent.api_key` está definida y `default_engine` es un [`GeminiEngine`](../../src/chatflow_agent/core/engines/gemini.py) estándar (como el que `Runner` crea cuando no se le pasa `engine`), se usa una copia de ese motor con la clave del agente en lugar de las credenciales del `Runner` o del entorno; el proveedor sigue siendo Gemini. Cualquier otro `default_engine` (una subclase o un motor personalizado) se usa sin cambios.
7. **Valor por Defecto Final:** Instancia [`GeminiEngine`](../../src/chatflow_agent/core/engines/gemini.py).

#### Implementaciones de Motores y Normalización entre Proveedores

- **[`GeminiEngine`](../../src/chatflow_agent/core/engines/gemini.py):** Invoca directamente la API REST de Google Gemini (`https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`) mediante `httpx.AsyncClient` sin requerir el SDK `google-genai`. Soporta `GEMINI_API_KEY` / `GOOGLE_API_KEY`. Cada mensaje del historial se convierte en su propia entrada `Content` (texto de usuario y resultados de herramientas como `user`, texto del modelo y llamadas a herramientas como `model`); los turnos consecutivos no se fusionan. Las instrucciones del agente, junto con los mensajes `Role.SYSTEM` del historial, se envían como `systemInstruction`. De cada parte `functionCall` de la respuesta se conservan `id`, `name`, `args` y el `thoughtSignature` de esa parte (`ToolCall.thought_signature`, que se guarda con la sesión, también en SQLite). En la petición siguiente cada firma se reenvía sin cambios en la misma parte, como exige Gemini durante las llamadas a tools y las transferencias. Un mensaje del modelo cuyas llamadas no tienen firma (sesiones de versiones anteriores o llamadas generadas por otro proveedor) recibe el valor documentado por Google `skip_thought_signature_validator` solo en su primera llamada. `OpenAIEngine` y `AnthropicEngine` nunca envían la firma, y no se registra en los logs ([#306](https://github.com/GustavoBaranda/chatflow-agent/issues/306)). Lee `candidates[0].finishReason`: `MAX_TOKENS` y `CONTINUATION` lanzan `ProviderError` cuando la respuesta contiene llamadas a funciones (ninguna herramienta se ejecuta) o no tiene texto, y conservan el texto truncado con un `WARNING`; los motivos de bloqueo (`SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII` y los demás que documenta Google) y los de salida mal formada (`MALFORMED_FUNCTION_CALL`, `MISSING_THOUGHT_SIGNATURE` y los demás) lanzan `ProviderError`; los demás valores inesperados se registran. Los mensajes nombran el motivo, nunca el contenido de la conversación ni `finishMessage`.
- **[`OpenAIEngine`](../../src/chatflow_agent/core/engines/openai_compatible.py):** Invoca directamente endpoints REST `/chat/completions` compatibles con OpenAI mediante `httpx.AsyncClient` sin requerir el paquete SDK `openai`. Soporta OpenAI (`OPENAI_API_KEY`), xAI Grok (`XAI_API_KEY`), DeepSeek (`DEEPSEEK_API_KEY`), Groq (`GROQ_API_KEY`), Ollama (`http://localhost:11434/v1`), vLLM y endpoints personalizados compatibles con OpenAI. Aplica aislamiento estricto de credenciales mediante `_resolve_api_key()` e `_is_official_endpoint()`: las claves API de variables de entorno se envían únicamente al endpoint HTTPS oficial de cada proveedor y nunca se filtran a servidores locales en loopback ni a URLs `base_url` de terceros. Lee `choices[0].finish_reason`: `length`, y `insufficient_system_resource` y `aborted` de DeepSeek, lanzan `ProviderError` cuando la respuesta contiene llamadas a herramientas (ninguna se ejecuta) o no tiene texto, y conservan el texto truncado con un `WARNING`; `content_filter` lanza `ProviderError`; los demás valores inesperados se registran. Los mensajes nombran al proveedor y el motivo, nunca el contenido de la conversación.
- **[`AnthropicEngine`](../../src/chatflow_agent/core/engines/anthropic.py):** Invoca directamente la API REST Anthropic Messages (`https://api.anthropic.com/v1/messages`, `anthropic-version: 2023-06-01`) mediante `httpx.AsyncClient` usando `ANTHROPIC_API_KEY`. Lee `stop_reason`: una respuesta cortada por `max_tokens` o `model_context_window_exceeded` lanza `ProviderError` cuando contiene llamadas a herramientas (ninguna se ejecuta) o no tiene texto, y conserva el texto truncado con un `WARNING`; `refusal` y `schema_enforcement_failed` lanzan `ProviderError`; los demás valores inesperados se registran. Los mensajes nombran el motivo, nunca el contenido de la conversación.
- **[`ScriptedEngine`](../../src/chatflow_agent/testing.py) (`chatflow_agent.testing`):** Un doble de prueba público, no un proveedor. Reproduce un guion fijo de turnos del modelo (`reply`, `call_tool`, `call_tools`, `handoff_to`, `fail` o un callable), así los tests ejercitan el `Runner`, las tools, los handoffs y el rollback reales sin conexión. `attach(*agents)` lo asigna como `agent.engine`, la regla 1 de arriba, así que tiene prioridad sobre `provider`, `base_url` y el motor del `Runner`. Los nombres de las tools de handoff se resuelven al momento de la llamada, emparejando `agent.handoffs` con las tools de handoff que `Agent.get_all_tools()` lista después de las tools propias del agente.
- **Normalización del Prompt de Sistema (`system_prompt`):** Para los proveedores con un campo de sistema de nivel superior (`GeminiEngine` y `AnthropicEngine`), [`system_prompt()`](../../src/chatflow_agent/core/engines/base.py) recibe el valor resuelto de `agent.get_instructions()` y lo concatena con cualquier mensaje `Role.SYSTEM` presente en el historial de la sesión.
- **Normalización Determinista de IDs de Tool Calls (`replacement_tool_call_id`):** Cuando una conversación realiza un handoff entre proveedores con reglas incompatibles para los IDs de llamadas a herramientas (por ejemplo, el límite de 40 caracteres de OpenAI o el patrón `^[a-zA-Z0-9_-]{1,64}$` de Anthropic), [`replacement_tool_call_id()`](../../src/chatflow_agent/core/engines/base.py) transforma de manera determinista los IDs no conformes a `"call_" + sha256(id)[:24]` en la petición saliente manteniendo intacto el ID original dentro de `session.history`.
- **Metadatos Opcionales de Uso del Proveedor (`TurnUsage`):** Cada [`EngineTurnResult`](../../src/chatflow_agent/core/engines/base.py) expone el atributo opcional `usage: TurnUsage | None` con el consumo de tokens reportado por el proveedor para esa llamada individual al motor (`input_tokens`, `output_tokens`, `total_tokens`, `reasoning_tokens` y una copia defensiva recursivamente inmutable del objeto de uso del proveedor en `raw`). Se accede directamente desde `result = await engine.generate_turn_async(agent, history)` mediante `result.usage`.
  - `GeminiEngine` lee `usageMetadata` (`promptTokenCount`, `candidatesTokenCount`, `totalTokenCount`, `thoughtsTokenCount`).
  - `OpenAIEngine` lee `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens` y `completion_tokens_details.reasoning_tokens`).
  - `AnthropicEngine` lee `usage` (`input_tokens`, `output_tokens`); Anthropic no reporta `total_tokens` ni un contador separado de `reasoning_tokens`, por lo que esos campos permanecen en `None` (nunca se calculan ni estiman).
  - Los metadatos de uso son opcionales y no están garantizados para todos los motores o proveedores (por ejemplo, `ScriptedEngine`, subclases personalizadas de `BaseEngine` o servidores compatibles con OpenAI que omiten `usage` devuelven `usage=None`). Los campos ausentes o inválidos permanecen en `None` sin lanzar `ProviderError` ni inventar ceros. `AgentResponse` y el historial persistido de la sesión no se modifican.
- **Reintentos y Backoff ante Límites de Tasa:** Los tres motores reintentan fallos transitorios (`429`, `500`, `502`, `503`, `504`, además de `529` en Anthropic) y fallos al establecer la conexión (`ConnectError`, `ConnectTimeout`). Un solo contador empieza en 0 y lo comparten esos estados y los fallos de conexión. Mientras sea menor que `max_retries`, el motor espera y vuelve a intentar. `max_retries`, `base_delay` y `max_delay` valen por defecto 3, `1.0` y `10.0`. `GeminiEngine` los acepta como argumentos normales del constructor. `OpenAIEngine` y `AnthropicEngine` aceptan los mismos tres solo por palabra clave (`OpenAIEngine(api_key=..., max_retries=1, base_delay=0.5, max_delay=4.0)`). En los tres motores un booleano, un valor negativo o un número no finito lanza `ConfigurationError`, y `0` está permitido. `max_retries` tiene que ser un entero exacto. `GeminiEngine(timeout_seconds=30.0)` tiene que ser un número finito mayor que 0; `0`, un booleano, `None` o un número no finito lanza `ConfigurationError`. Sigue siendo el límite total de ese intento. Los valores por defecto son un intento inicial más como máximo 3 reintentos (4 intentos). Las demoras usan backoff exponencial con jitter, con `base_delay` como base exponencial. En un reintento por estado, un `Retry-After` numérico válido reemplaza esa base; Gemini también admite una fecha HTTP. Los `Retry-After` inválidos, negativos y no finitos se ignoran. Los reintentos de conexión no leen `Retry-After`. El sleep queda acotado por `max_delay` y nunca lo supera. Otros fallos de petición, lectura, escritura o pool no se reintentan, porque la petición podría haber llegado al proveedor. Los errores no recuperables o los reintentos agotados lanzan [`ProviderError`](../../src/chatflow_agent/exceptions.py).
- **El timeout de cada intento depende del motor.** `GeminiEngine(timeout_seconds=30.0)` envuelve cada POST en `asyncio.wait_for`, de modo que `timeout_seconds` es un límite total de ese intento; un cuerpo que llega de a poco no puede superarlo. La espera entre reintentos queda fuera de ese límite. Un cliente que el motor abre para un intento se construye con ese timeout de `httpx`. Dentro de `async with runner:`, el pool compartido no tiene un timeout de cliente y cada solicitud pasa `timeout=timeout_seconds`. `OpenAIEngine(timeout=60.0, *, attempt_timeout_seconds=None)` y `AnthropicEngine(timeout=60.0, *, attempt_timeout_seconds=None)` pasan `timeout` a `httpx.AsyncClient`, que lo aplica por separado a connect, read, write y pool; un cuerpo que llega dentro de cada ventana de lectura puede tardar más que `timeout`. Pasar un `attempt_timeout_seconds` positivo y finito envuelve cada POST individual en `asyncio.wait_for` (sin incluir el backoff entre reintentos), cancelando el intento y lanzando `ProviderError` sin reintentar al vencer; los valores inválidos (incluidos booleanos, cero, negativos, `nan` e `inf`) lanzan `ConfigurationError`. Los timeouts de lectura, escritura y pool no se reintentan. En Gemini, un `asyncio.TimeoutError` del intento completo se reintenta solo cuando la traza muestra que el intento todavía estaba conectando y no había empezado a enviar la solicitud. `Runner.run_async(..., turn_timeout=...)` es solo por palabra clave. Acota el trabajo asíncrono del turno, incluidos todos los intentos y su backoff, y empieza solo después de tomar el lock de la sesión. La espera en cola no cuenta. Debe ser un número positivo y finito; `None` no pone límite. Al vencer se cancela el trabajo asíncrono, se restaura la sesión y se lanza `TimeoutError`. Una tool síncrona que ya empezó en su hilo de trabajo no se detiene; la sesión queda protegida hasta que retorna. `WhatsAppChannel(llm_timeout_seconds=120.0)` aplica ese valor como este límite de turno después de tomar el lock; `None` o `inf` no ponen límite, y `queue_timeout_seconds` acota solo la espera. `Runner.run(..., *, turn_timeout=None)` reenvía ese mismo límite, solo por palabra clave, a `run_async()`. `CLIChannel(..., *, turn_timeout=None)` lo reenvía a `run()` en cada turno que despacha. Con su valor por defecto `None`, `CLIChannel` y `TelegramChannel` no fijan un límite de turno. Un `http_client` inyectado conserva su propio timeout y nunca se cierra: OpenAI y Anthropic entonces no aplican `timeout` a la solicitud (aunque `attempt_timeout_seconds`, si se configura, sigue envolviendo cada intento en `asyncio.wait_for`), y Gemini sigue imponiendo `timeout_seconds` con `asyncio.wait_for` sin pisar el timeout del cliente.

### 4.5. Introspección de Herramientas, Generación de Esquemas y Validación (`core/tools.py`)

[`Tool`](../../src/chatflow_agent/core/tools.py) conecta invocables de Python con declaraciones de llamado a funciones para LLMs:

- **Introspección de Firmas:** Resuelve anotaciones pospuestas (`from __future__ import annotations`) mediante `inspect.signature(fn, eval_str=True)`. Si la resolución falla, registra una advertencia, conserva la firma sin resolver y usa el fallback compatible `STRING`. Los metadatos de `typing.Annotated[T, ...]` se ignoran al mapear el esquema; `functools.partial` y las instancias invocables se admiten mediante la inspección normal de firmas y la detección de invocables asíncronos. El docstring del invocable se usa como descripción de la herramienta, pero no se extraen de él descripciones de parámetros.
- **Anotaciones de Tipo Soportadas:**
  - Primitivos: `str`, `int`, `float`, `bool`
  - Colecciones: `list[T]`, `tuple[T, ...]`, tuplas fijas homogéneas como `tuple[float, float]`, `set[T]`, `frozenset[T]`, `Sequence[T]`, `dict[K, V]` y `Mapping[K, V]`. Las colecciones sin parametrizar usan elementos `STRING`; las tuplas heterogéneas omiten `items` y emiten una advertencia.
  - Uniones y Opcionales: `T | None` (`nullable: True`) y uniones multitipo `Union[A, B]` (`anyOf`)
  - Las anotaciones desconocidas fuera de una unión (incluidos `Literal`, `Enum`, `TypedDict`, dataclasses y modelos Pydantic) conservan compatibilidad mapeándose a `STRING`; no se expanden a esquemas estructurados.
- **Validación de Esquemas y Fallbacks Compatibles (`ToolSchemaError`):** Si una unión contiene un miembro no soportado (por ejemplo, `int | Callable`), [`Tool`](../../src/chatflow_agent/core/tools.py) lanza [`ToolSchemaError`](../../src/chatflow_agent/exceptions.py) al registrarse porque esa unión no puede representarse de forma segura. Las anotaciones desconocidas fuera de una unión y las no resueltas conservan el fallback `STRING`.
- **Salida Dual de Esquemas:**
  - `to_gemini_declaration()`: Genera declaraciones OpenAPI 3.0 con nombres de tipo en mayúsculas (`OBJECT`, `STRING`, `INTEGER`, `NUMBER`, `BOOLEAN`, `ARRAY`).
  - `to_openai_parameters()`: Convierte el esquema canónico a JSON Schema estándar con nombres de tipo en minúsculas, transformando `nullable: True` en uniones de tipos o ramas `anyOf`. `AnthropicEngine` reutiliza esta conversión JSON Schema a través de `to_anthropic_tool()`.
- **Ejecución y Validación en Tiempo de Ejecución (`Tool.execute_async`, `Tool.execute`, `Tool.__call__`):** La validación de argumentos en tiempo de ejecución está habilitada por defecto mediante `validate_args=True`. Antes de invocar la herramienta, valida argumentos obligatorios, rechaza argumentos inesperados cuando no existe `**kwargs`, convierte cadenas numéricas a números (rechazando booleanos, NaN e infinito), convierte números a cadenas en parámetros `str` (rechazando booleanos y colecciones), soporta parámetros con guion bajo inicial o llamados `model_config`, y preserva el fallback compatible hacia atrás de esquema/validación (`STRING` / `Any`) para anotaciones no expresables en esquema. Ante fallos de validación, lanza [`ToolArgumentValidationError`](../../src/chatflow_agent/exceptions.py) con entradas redactadas, sin invocar la función ni enviarla a un hilo trabajador. Los parámetros omitidos preservan el enlace nativo de valores predeterminados y la semántica de valores mutables en Python. Con `validate_args=False`, los argumentos se pasan sin cambios y el enlazado normal de llamadas de Python sigue rechazando argumentos faltantes o inesperados. `Tool.execute_async()` invoca directamente los invocables `async def` y envía los invocables síncronos a un hilo trabajador. El valor de retorno no se serializa. En `Tool.execute_async()` y `Tool.execute()`, las excepciones ordinarias de invocación o ejecución derivadas de `Exception` se envuelven en [`ToolExecutionError`](../../src/chatflow_agent/exceptions.py); `Tool.__call__` llama directamente a la función y no agrega ese envoltorio. `asyncio.CancelledError`, `KeyboardInterrupt` y `SystemExit` derivan directamente de `BaseException` y se propagan sin ese envoltorio.

### 4.6. Tiendas de Sesiones, Concurrencia en SQLite y Descarga a Hilos (`core/memory.py`)

`chatflow-agent` proporciona dos backends de almacenamiento de sesiones que comparten la interfaz [`SessionContext`](../../src/chatflow_agent/core/memory.py):

| Característica | `SessionStore` / `SessionContext` | `SQLiteSessionStore` / `SQLiteSessionContext` |
| :--- | :--- | :--- |
| **Medio de Almacenamiento** | Memoria RAM efímera | Base de datos SQLite (archivo en disco o `:memory:`) |
| **Tablas** | Diccionarios Python (`_sessions`, `_processed_ids`) | `chatflow_sessions`, `chatflow_messages`, `chatflow_processed_messages` |
| **Pragmas SQLite** | N/A | Todas las conexiones: `busy_timeout=10000` ms. Solo archivos: `journal_mode=WAL`, `synchronous=NORMAL`. La memoria con caché compartida no habilita WAL. La implementación no configura `foreign_keys=ON`. |
| **Modelo de I/O en el Event Loop** | Ejecución directa en memoria sobre el bucle de eventos | Solo instancia exacta de `SQLiteSessionStore` basada en archivo: descargada a `ThreadPoolExecutor` de 4 hilos (`_run_blocking`)<br>Subclases, tiendas personalizadas y `:memory:`: no se descargan automáticamente; `:memory:` usa una conexión *keeper* con caché compartida y `threading.RLock` en el bucle de eventos |
| **Coordinación de Locks** | `asyncio.Lock` por contexto, descartado cuando la sesión queda ociosa. Un segundo bucle de eventos lanza `CrossLoopTurnError` | Registro débil compartido (`_SessionLockRegistry`) por `(event_loop, session_id)` + `session.refresh()` |
| **Mecanismo de Rollback** | Reemplazo de instantánea vía `restore_history()` | Un turno de `Runner` acumula las escrituras al archivo y las commitea una vez en `commit_turn()` (`BEGIN IMMEDIATE`, la fila de sesión antes que los mensajes). Un fallo restaura la memoria y deja el journal inactivo; el disco se reescribe solo si este turno commiteó filas u otro escritor cambió la sesión |

- **Alcance de los Locks:** Los locks administrados por la tienda serializan una sesión solo dentro de una instancia de tienda y un bucle de eventos en ejecución. No serializan instancias separadas, procesos ni hilos con bucles de eventos distintos; en esos casos las transacciones SQLite siguen protegiendo cada operación individual de base de datos. `SessionStore` no espera entre bucles: el segundo recibe `CrossLoopTurnError`, y el `asyncio.Lock` ocioso se descarta para que el bucle siguiente no quede atado a uno cerrado. `SQLiteSessionStore` no lanza ese error y sigue permitiendo que turnos de distintos bucles se intercalen.
- **I/O de Archivo No Bloqueante (`_offloads_blocking_io` y `_run_blocking`):**
  - Solamente una instancia exacta de `SQLiteSessionStore` basada en archivo (`type(store) is SQLiteSessionStore`) crea de forma perezosa un `ThreadPoolExecutor` de 4 trabajadores (`thread_name_prefix="chatflow-sqlite"`). Las subclases y tiendas personalizadas no se descargan automáticamente.
  - Para ese caso de tienda exacta, `Runner` envuelve las llamadas a la tienda y a la sesión en `_run_blocking()`. Si la tarea que espera es cancelada mientras una operación ya se está ejecutando en un hilo trabajador, `_run_blocking()` protege (`asyncio.shield`) y espera al trabajador hasta que la operación SQLite termine para que sus efectos queden registrados en el diario de rollback antes de relanzar `CancelledError`.
- **Eliminación Concurrente de Sesiones (`SessionDeletedError`):**
  - Esta guarda es específica de [`SQLiteSessionStore`](../../src/chatflow_agent/core/memory.py) y `SQLiteSessionContext`. Si `store.delete(session_id)` o `store.clear()` elimina una sesión SQLite durante un turno, `commit_turn()` actualiza `chatflow_sessions` antes de insertar mensajes. Una actualización de cero filas lanza [`SessionDeletedError`](../../src/chatflow_agent/exceptions.py) y esa transacción hace rollback, así que el turno no deja filas huérfanas en `chatflow_messages` ni revive la sesión. `add_message()`, `update_metadata()` y `set_active_agent()` directos, fuera de un turno, lanzan `SessionDeletedError` cuando la fila de la sesión ya no está, antes de cambiar la memoria. `update_metadata({})` sigue retornando sin tocar la base. `SessionStore` en memoria no ofrece esta guarda de eliminación.
- **Deduplicación de Mensajes:** `SessionStore` protege su mapa TTL basado en tiempo monotónico mediante un lock privado de hilo. `SQLiteSessionStore.record_processed_message()` usa un único *upsert* SQLite atómico para comprobar y registrar, y luego purga los IDs vencidos en la misma transacción de conexión. El valor `dedup_ttl_hours` de cada tienda controla la expiración. `BaseSessionStore.supports_message_dedup` vale `False`. Sus métodos `is_message_processed()` y `record_processed_message()` lanzan [`MessageDedupNotSupportedError`](../../src/chatflow_agent/exceptions.py) y no aceptan el id. Una tienda personalizada que registra ids sobrescribe ambos métodos y asigna `supports_message_dedup = True`. Poner el indicador sin esas sobrescrituras sigue lanzando. Una tienda que nunca llama a esos métodos puede dejar el indicador en `False`; construirla no cambia. `SessionStore`, `SQLiteSessionStore` y sus subclases ya ponen el indicador y conservan sus implementaciones actuales.

### 4.7. Canales y Seguridad en Webhooks (`channels/`)

Los canales provistos heredan de [`BaseChannel`](../../src/chatflow_agent/channels/base.py) (`attach(runner)`, `dispatch(session_id, message, metadata)`, `dispatch_async(session_id, message, metadata, *, turn_timeout=None)` y el método abstracto `run(**kwargs)`) y lanzan [`ChannelError`](../../src/chatflow_agent/channels/base.py) si se despacha un mensaje antes de vincular un `Runner`. `turn_timeout` es solo por palabra clave y vale `None` por defecto, así que los invocadores y las sobrescrituras que no lo pasan siguen sin límite salvo que lo fijen por otro camino. Telegram y WhatsApp usan `split_message(text, max_len=4096)` para fragmentar respuestas largas respetando saltos de párrafo, línea, oración o palabra:

- **[`CLIChannel`](../../src/chatflow_agent/channels/cli.py):** Canal interactivo de terminal (`run()` y `send_message()`). `turn_timeout`, solo por palabra clave (por defecto `None`), acota cada turno despachado; al vencer, `run()` muestra el timeout y lee la línea siguiente. Soporta `/reset` para limpiar la memoria de conversación, muestra indicadores `[Transferred to <agent>]` cuando ocurre un handoff y finaliza limpiamente ante `exit`/`quit`/`salir` o `EOFError`/`KeyboardInterrupt`.
- **[`TelegramChannel`](../../src/chatflow_agent/channels/telegram.py):**
  - **Polling Asíncrono (`run()`):** Construido sobre `python-telegram-bot` (`chatflow-agent[telegram]`, lanzando [`DependencyError`](../../src/chatflow_agent/exceptions.py) si no está instalado). Gestiona `/start`, `/reset` y mensajes de texto con indicadores `ChatAction.TYPING` y fragmentación de mensajes a 4.096 caracteres. Soporta el argumento opcional solo por palabra clave `concurrent_updates` (`False` por defecto para procesamiento secuencial; acepta `bool`, un `int` positivo o una instancia de `BaseUpdateProcessor`, lanzando [`ConfigurationError`](../../src/chatflow_agent/exceptions.py) ante valores inválidos) para que las actualizaciones de distintos chats se procesen concurrentemente mientras la serialización por sesión sigue gobernada por `Runner`. Cuando no se puede enviar la respuesta de un turno exitoso, `TimedOut` y los demás `NetworkError` (entrega en duda) y `Forbidden` no envían `fallback_message`; `BadRequest` y los demás errores lo envían si todavía no se entregó ningún fragmento.
  - **Timeout de turno opcional:** `turn_timeout`, solo por palabra clave (por defecto `None`), lo reenvía `_handle_message()` mediante `dispatch_async(..., turn_timeout=...)` a `Runner.run_async()`. `None` conserva el despacho anterior, sin límite. Cualquier otro valor tiene que ser un número finito de segundos mayor que 0 (no un `bool`); `0`, negativos, `nan`, `inf` y tipos no numéricos lanzan `ConfigurationError`. Al vencer, el runner revierte la sesión, el handler registra `turn_timeout` y `chat_id` sin el texto del usuario ni el token del bot, envía `fallback_message` y retorna, así que el update siguiente se procesa aunque `concurrent_updates` sea `False`. Una tool síncrona que ya empezó no se detiene; `_sync_work` protege solo ese chat, y otro chat sigue recibiendo respuesta. Configura `turn_timeout` en producción, sobre todo con `concurrent_updates=False` y tools síncronos, para que un turno trabado no retenga los updates posteriores.
  - **Protección de `/reset` en Grupos y Reset Seguro por Sesión:** Restringe el comando `/reset` en chats de tipo `group` y `supergroup` a miembros con rol `creator` o `administrator` mediante `get_chat_member` (*fail-closed* ante errores de API) y delega el vaciado de historial a `await runner.reset_session_async(chat_id)`, que coordina la operación con el lock de turno y la barrera de trabajo síncrono de la sesión y descarga `get_session` / `clear_history` vía `_run_blocking()` cuando utiliza una instancia exacta de `SQLiteSessionStore` basada en archivo (`type(store) is SQLiteSessionStore`).
- **[`WhatsAppChannel`](../../src/chatflow_agent/channels/whatsapp.py):**
  - **Verificación *Fail-Closed* de Firma y Token:** Construido sobre FastAPI y Uvicorn (`chatflow-agent[whatsapp]`, con rutas OpenAPI `/docs` y `/redoc` deshabilitadas por defecto mediante `enable_docs=False`). Exige `app_secret` cuando `verify_signature=True` (valor por defecto, lanzando `ConfigurationError` (subclase de `ValueError`) al inicializarse si se omite). Valida `hub.verify_token` en `GET /webhook` y `X-Hub-Signature-256` (`sha256=...`) en `POST /webhook` usando comparación en tiempo constante `hmac.compare_digest`.
  - **Guarda de Tamaño de Payload:** Valida `Content-Length` antes de leer el cuerpo en memoria (devolviendo HTTP `411` si falta la cabecera y HTTP `413` si `Content-Length` o el cuerpo crudo superan `max_body_size=1_048_576` bytes / 1 MiB).
  - **Deduplicación Atómica y Despacho en Segundo Plano:** Registra atómicamente cada `wamid` entrante mediante `store.record_processed_message(wamid)` antes de encolar `BackgroundTasks`, devolviendo un acuse inmediato HTTP `200 OK`. Si esa llamada lanza `MessageDedupNotSupportedError`, el webhook responde HTTP `500` con `detail` `Message deduplication is not available`; cualquier otra excepción de esa llamada responde HTTP `500` con `detail` `Message deduplication failed`. En los dos casos el mensaje que falló y los siguientes de la entrega no se encolan, los registrados antes se ejecutan igual y el cuerpo incluye `messages_queued`. El endpoint devuelve esa respuesta en lugar de lanzar la excepción, porque FastAPI descarta las tareas en segundo plano de una solicitud que lanza. El log nombra la clase de la tienda y, para otras excepciones, la clase del error; omite el texto del error, el `wamid`, el teléfono y el texto del mensaje. Esta llamada a la tienda se descarga vía `_run_blocking()` únicamente para una instancia exacta de `SQLiteSessionStore` basada en archivo (`type(store) is SQLiteSessionStore`); las subclases y tiendas personalizadas no se descargan automáticamente. Esta es una admisión *at-most-once*: una caída del proceso después del registro pero antes o durante el procesamiento en segundo plano puede dejar el mensaje confirmado pero sin procesar. El canal aplica `queue_timeout_seconds` (por defecto `120.0`) y `llm_timeout_seconds` (por defecto `120.0`) mediante `_dispatch_limits` más un `_DispatchBackstopTimeout` (`queue + turn + 1.0s`), enviando `fallback_message` ante timeout o error y enmascarando los números telefónicos (`_mask_phone`) en los logs, incluidos el traceback y las causas encadenadas del error de un turno en segundo plano. Cada entrega se ejecuta como una sola tarea en segundo plano (`_process_delivery_background()`) que agrupa por remitente los mensajes aceptados: los distintos remitentes se procesan a la vez, como máximo `max_concurrent_senders` (`10` por defecto) por entrega, y los mensajes de cada remitente se ejecutan de uno en uno, en el orden recibido. Ninguno de los dos timeouts corre mientras un mensaje espera el lugar de su remitente. El apagado ordenado del servidor espera esa tarea, y cancelarla cancela a todos los remitentes de la entrega.
  - **Entrega Saliente Resiliente:** Fragmenta respuestas con `split_message(..., max_len=4096)` y reintenta respuestas HTTP `429` (respetando `Retry-After`) y errores de conexión (`ConnectError`, `ConnectTimeout`) con backoff exponencial + jitter hasta `max_outbound_retries=3` (sin reintentar `ReadTimeout`/`WriteTimeout` para evitar duplicados), detectando además el vencimiento de la ventana de 24 horas (código Meta `131047`, invocando `on_24h_window_expired`).

### 4.8. Ciclo de Vida de Recursos y Limpieza

- **Pool de Conexiones del Runner (`async with runner:`):**
  - Entrar en `async with runner:` abre un [`_ClientPool`](../../src/chatflow_agent/core/engines/_http_pool.py) con conteo de referencias asociado al bucle de eventos en ejecución.
  - Mientras permanece abierto, `Runner` presta este pool mediante la `ContextVar` `_lent_pool` a los turnos de `GeminiEngine`, `OpenAIEngine` y `AnthropicEngine` que no posean un `http_client` personalizado, reutilizando las conexiones TCP/TLS entre turnos.
  - Al salir del bloque `async with runner:` más externo en ese bucle, se invoca `pool.stop_lending()` y `await pool.aclose()`, esperando a que terminen las peticiones en vuelo antes de cerrar el `httpx.AsyncClient` subyacente.
- **Wrapper Síncrono (`Runner.run()`):**
  - Ejecuta un turno, y después los turnos que este encoló con `spawn_turn()`, en su propio bucle de eventos dentro de un ámbito `async with runner:`.
  - Antes de cerrar el ámbito del pool de conexiones, `run()` cancela y espera cualquier otra tarea en segundo plano pendiente creada en ese bucle (`_cancel_other_tasks`) para que ninguna tarea intente usar el cliente compartido tras su cierre.
  - `turn_timeout`, solo por palabra clave y con valor por defecto `None`, se pasa a `run_async()` y `run()` no lo vuelve a validar. Al vencer, el turno se cancela y se revierte dentro de `run_async()`, y luego el cierre del bucle de eventos privado apaga su executor por defecto; por eso, si una tool síncrona (`def`) iniciada por esa llamada sigue en ejecución, `Runner.run()` espera a que ese hilo termine antes de lanzar `TimeoutError`, por lo que puede retornar bastante después del límite. En Python 3.12+ asyncio corta esa espera a los 300 segundos con un `RuntimeWarning`; la sesión sigue protegida hasta que la tool retorna.
  - Invocar `Runner.run()` desde dentro de un bucle de eventos ya activo lanza `RuntimeError` de inmediato.
- **Cierre de Tienda SQLite (`SQLiteSessionStore.close()`):**
  - `store.close()` (o salir de `with SQLiteSessionStore(...) as store:`) es idempotente: apaga el `ThreadPoolExecutor` de hilos trabajadores (`wait=False`) y cierra la conexión *keeper* de `:memory:`. Las operaciones posteriores de tienda o contexto enrutadas a través de ella lanzan `RuntimeError` indicando que la tienda está cerrada.
- **Integración del Ámbito en Canales:**
  - `WhatsAppChannel` envuelve el `lifespan_context` de FastAPI (`_with_runner_scope`) dentro del ámbito `async with runner:` del Runner vinculado para que todos los turnos del webhook y los manejadores de inicio/apagado reutilicen las conexiones del pool.
  - `TelegramChannel.run()` entra en `async with runner:` dentro de `post_init` y lo cierra en `post_shutdown` (o en `finish_after_polling` si una señal interrumpe el proceso antes de que `post_shutdown` termine).

---

## 5. Jerarquía de Excepciones (`exceptions.py`, `channels/base.py`)

Todos los errores propios del framework heredan de [`ChatFlowError`](../../src/chatflow_agent/exceptions.py) y se exportan en el nivel superior de `chatflow_agent`:

```text
Exception
 └── ChatFlowError
      ├── ConfigurationError        (también hereda de ValueError; lanzada ante configuración inválida de agente/motor/proveedor)
      ├── MaxIterationsError        (.agent_name, .max_tool_iterations, .tool_calls_executed; límite de iteraciones de herramientas alcanzado, turno revertido)
      ├── ProviderError             (lanzada cuando falla la comunicación con un proveedor LLM)
      ├── DependencyError           (.feature, .extra_package; lanzada cuando falta un extra opcional)
      ├── ToolExecutionError        (.tool_name, .original_error; lanzada cuando una herramienta falla en ejecución)
      │    └── ToolArgumentValidationError (los argumentos provistos por el modelo no superaron la validación antes de ejecutar la herramienta)
      ├── ToolSchemaError           (lanzada al registrar una unión cuyo esquema no puede representarse)
      ├── AgentHandoffError         (lanzada ante destinos de handoff no autorizados, desconocidos o inconsistentes)
      ├── CrossLoopTurnError        (también hereda de RuntimeError; turno de SessionStore ya en curso en otro bucle de eventos)
      ├── ReentrantTurnError        (también hereda de RuntimeError; lanzada ante reentrada en línea en la misma sesión)
      ├── SessionDeletedError       (solo SQLite: lanzada cuando una sesión almacenada se elimina durante un turno)
      ├── SessionStorageError       (solo SQLite: falló una operación de la base; también hereda de la clase de error original de sqlite3)
      ├── MessageDedupNotSupportedError (lanzada cuando se pide a una tienda que registre un id que no persiste)
      ├── JsonCodecError            (lanzada cuando un valor no puede prepararse para codificación JSON)
      └── ChannelError              (channels/base.py; lanzada cuando falla una operación de canal o no hay Runner vinculado)
```

---

## 6. Estructura del Paquete (`src/chatflow_agent/`)

```text
src/chatflow_agent/
├── __init__.py                 # Exportaciones de la API pública (__all__)
├── memory.py                   # Reexportaciones públicas de compatibilidad para las clases de sesión
├── types.py                    # Modelos de dominio: Role, Message, ToolCall, ToolResult, Handoff, AgentResponse
├── exceptions.py               # Jerarquía de excepciones con raíz en ChatFlowError
├── core/
│   ├── __init__.py
│   ├── agent.py                # Definición de Agent, decorador @agent.tool, herramientas de handoff sintéticas
│   ├── engine.py               # Reexportaciones de motores para compatibilidad hacia atrás
│   ├── runner.py               # Orquestación de Runner, locks de concurrencia, timeouts, rollback, pool de conexiones
│   ├── tools.py                # Introspección de firmas, generación de esquemas y ejecución encapsulada de Tool
│   ├── memory.py               # SessionContext, SessionStore, SQLiteSessionContext, SQLiteSessionStore, pool de hilos
│   └── engines/
│       ├── __init__.py
│       ├── base.py             # ABC BaseEngine, EngineTurnResult, TurnUsage, system_prompt(), replacement_tool_call_id()
│       ├── factory.py          # Resolución de proveedores resolve_engine() de 7 niveles
│       ├── _http_pool.py       # _ClientPool por bucle y ContextVar _lent_pool compartidos
│       ├── gemini.py           # GeminiEngine (cliente REST httpx)
│       ├── openai_compatible.py# OpenAIEngine (OpenAI, Grok, DeepSeek, Groq, Ollama, vLLM, base_url personalizado)
│       └── anthropic.py        # AnthropicEngine (cliente REST httpx para Anthropic Messages API)
└── channels/
    ├── __init__.py
    ├── base.py                 # Interfaz abstracta BaseChannel
    ├── cli.py                  # Canal interactivo de terminal
    ├── telegram.py             # Canal Telegram Bot API (long polling)
    └── whatsapp.py             # Canal Meta WhatsApp Cloud API (Webhook ASGI, HMAC-SHA256, deduplicación)
```

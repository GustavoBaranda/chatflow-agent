<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GustavoBaranda/chatflow-agent/main/docs/assets/logo-full-dark.svg">
    <img src="https://raw.githubusercontent.com/GustavoBaranda/chatflow-agent/main/docs/assets/logo-full-light.svg" alt="Chatflow-Agent" width="520">
  </picture>
</p>

# chatflow-agent

[![CI](https://github.com/GustavoBaranda/chatflow-agent/actions/workflows/test.yml/badge.svg)](https://github.com/GustavoBaranda/chatflow-agent/actions/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/chatflow-agent.svg)](https://pypi.org/project/chatflow-agent/)
[![Estado: Beta](https://img.shields.io/badge/status-beta-orange.svg)](#alcance-y-limitaciones)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue.svg)](https://mypy-lang.org/)

🌐 **Idioma:** [English](README.md) | **Español** · [Alcance y limitaciones](#alcance-y-limitaciones) · [Arquitectura](docs/es/ARCHITECTURE.md) · [Solución de Problemas](docs/es/TROUBLESHOOTING.md) · [Changelog](CHANGELOG.md) · [Contribuciones](#-contribuciones) · [Paquete en PyPI](https://pypi.org/project/chatflow-agent/) · [Discussions](https://github.com/GustavoBaranda/chatflow-agent/discussions) · [Reportar Issue](https://github.com/GustavoBaranda/chatflow-agent/issues)

> **Construye equipos de agentes autónomos para WhatsApp, Telegram, aplicaciones de webhook personalizadas y CLI en Python con un núcleo ligero y agnóstico al proveedor.**

```bash
pip install chatflow-agent
```

`chatflow-agent` es un framework asíncrono de Python diseñado para orquestar flujos conversacionales multi-agente en canales de mensajería reales. Inspirado en patrones ligeros de transferencia entre agentes (handoffs), combina motores LLM multi-proveedor con candados de concurrencia por sesión, reversión transaccional ante fallos (rollback), persistencia en SQLite y conectores integrados para **WhatsApp (Meta Cloud API)**, **Telegram** y **CLI**, además de una aplicación de ejemplo para webhooks personalizados.

> [!NOTE]
> **Novedades en `0.5.3` (Beta, 2026-12-29):** correcciones para la Beta `0.5`. `Runner.run()` ahora completa los turnos encolados con `spawn_turn()` en lugar de cancelarlos, así que puede tardar más en retornar. El modelo puede llamar a tools con parámetros solo posicionales, cualquier fallo al codificar el resultado de una tool se convierte en un error de la tool en lugar de hacer fallar el turno, y un commit fallido de SQLite restaura la sesión una sola vez. `WhatsAppChannel` rechaza los webhooks cuando `app_secret` queda vacío después de crear el canal, y sus logs ya no contienen IDs de mensaje sin procesar. No se eliminó ni se renombró ninguna API pública. Consulta el [registro de `0.5.3`](CHANGELOG.md#053---2026-12-29-1). Para actualizar desde `0.4.x` sigue siendo necesaria la [guía de migración a 0.5](docs/es/MIGRATION_0.5.md).

![Arquitectura de chatflow-agent: Canales de Entrada (WhatsApp, Telegram, Webhook, CLI) conectados a Runner y Memoria de Sesión, orquestando un Agente Triage y un Especialista con handoff autónomo entre pares y herramientas @agent.tool](https://raw.githubusercontent.com/GustavoBaranda/chatflow-agent/main/docs/images/architecture-es.png)

---

## Tabla de contenidos

1. [Características principales](#características-principales)
2. [Alcance y limitaciones](#alcance-y-limitaciones)
3. [Instalación y requisitos](#instalación-y-requisitos)
4. [Inicio rápido](#inicio-rápido)
5. [Nuestros colaboradores](#nuestros-colaboradores)
6. [Proveedores compatibles y configuración](#proveedores-compatibles-y-configuración)
7. [Agentes, herramientas y handoffs](#agentes-herramientas-y-handoffs)
8. [Sesiones, persistencia y concurrencia](#sesiones-persistencia-y-concurrencia)
9. [Idempotencia de tools y efectos secundarios](#idempotencia-de-tools-y-efectos-secundarios)
10. [Canales disponibles](#canales-disponibles)
11. [Probar tus agentes](#probar-tus-agentes)
12. [Ejemplos de uso](#ejemplos-de-uso)
13. [Documentación técnica](#documentación-técnica)
14. [Contribuciones](#-contribuciones)
15. [Apoyo al proyecto](#-apoyo-al-proyecto)
16. [Licencia](#licencia)

---

## Características principales

* **Núcleo ultraligero:** Solo 2 dependencias de ejecución en el núcleo (`pydantic>=2.6.0`, `httpx>=0.27.0,<1.0`). Todos los motores LLM (**Google Gemini**, **OpenAI**, **Anthropic Claude**, **xAI Grok**, **DeepSeek**, **Groq**, **Ollama** y **vLLM**) funcionan de serie mediante cliente REST `httpx` nativo sin cadenas pesadas de SDKs; las dependencias opcionales de los canales se instalan únicamente cuando se necesitan.
* **Conectores omnicanal:** Adaptadores integrados para **WhatsApp (Meta Cloud API)**, **Telegram** y **CLI** interactiva, además de una aplicación de ejemplo para webhooks personalizados construida con Starlette.
* **Libertad multi-proveedor:** Ejecuta agentes sobre **Google Gemini**, **OpenAI**, **Anthropic Claude**, **xAI Grok**, **DeepSeek**, **Groq** o modelos locales mediante **Ollama** (**Google Gemma**, Llama, Mistral, Qwen, Phi) y **vLLM**, incluso combinando distintos proveedores en un mismo enjambre.
* **Handoffs autónomos entre pares:** Los agentes delegan conversaciones dinámicamente a especialistas según la intención del usuario, conservando el agente activo y los metadatos de la sesión entre turnos y reinicios del servidor.
* **Resiliencia integrada:** Serialización por sesión mediante `asyncio.Lock`, ejecución en pool de hilos de trabajo para bases `SQLiteSessionStore` en disco sin bloquear el event loop, rollback automático de historial/agente/metadatos ante errores o timeouts a mitad de turno y escudo anti-500 para webhooks de Meta Cloud API.

---

## Alcance y limitaciones

`chatflow-agent` 0.5.3 ejecuta un turno completo dentro de un proceso. La lista siguiente es ese contrato. No es un calendario de funciones posteriores. Los mecanismos están en [Alcance y límites](docs/es/ARCHITECTURE.md#alcance-y-límites). Lo que se observa al alcanzar un límite está en [Solución de problemas](docs/es/TROUBLESHOOTING.md).

* **Turnos completos.** `Runner.run_async()` termina un turno y devuelve un `AgentResponse`, o restaura el checkpoint y lanza. `BaseEngine.generate_turn_async()` devuelve un `EngineTurnResult` (`text`, `tool_calls`, `raw_response` y `usage` opcional) cuando la respuesta del proveedor está completa. No hay un método de streaming de tokens.
* **Concurrencia.** Los turnos de una sesión toman un `asyncio.Lock` para una instancia de almacén y un bucle de eventos en ejecución. Otras sesiones pueden avanzar. `SessionStore` lanza `CrossLoopTurnError` cuando esa sesión ya está en uso en otro bucle. `SQLiteSessionStore` no lanza ese error, y los turnos de bucles distintos pueden intercalarse. Los procesos separados y las instancias de almacén distintas no se coordinan.
* **SQLite.** Un turno de `Runner` sobre `SQLiteSessionStore` mantiene el historial, el agente activo y los metadatos en memoria y los escribe una vez, al final, en `commit_turn()`. Una caída antes de ese commit deja el turno ya commiteado. Las escrituras hechas fuera de un turno igual se commitean de inmediato. Un almacén en archivo persiste con ese archivo. `SQLiteSessionStore(":memory:")` se pierde al cerrar el almacén o al salir el proceso. `busy_timeout` es de 10 segundos por operación. No es un lock distribuido.
* **Tools síncronas.** Una tool `def` corre en un hilo de trabajo. Un timeout o una cancelación del turno no la detiene después de haber empezado. Esa sesión queda protegida hasta que el callable retorna o lanza. Las demás sesiones siguen.
* **Admisión de WhatsApp.** Con un `Runner` vinculado, el canal registra el `wamid`, encola el turno en segundo plano y responde HTTP 200. Si el proceso se detiene después de ese registro y antes de que el turno termine, el id queda guardado y una entrega posterior del mismo `wamid` se omite. Eso es *at-most-once*, no *exactly-once*. Un fallo del proveedor durante el turno en segundo plano no cambia ese HTTP 200; el usuario recibe `fallback_message`. Un almacén que no implementa deduplicación, y una escritura de deduplicación que falla (por ejemplo, una que sigue bloqueada más allá de `busy_timeout`), son otra cosa: la solicitud responde HTTP 500, y el id que falló y los siguientes de la misma entrega no se registran. Los mensajes de esa entrega registrados antes del fallo se ejecutan una vez, y el reintento de Meta procesa solo los que faltan. El canal registra en los logs solo los primeros 12 caracteres hexadecimales del hash SHA-256 de cada `wamid`. La deduplicación y los metadatos del mensaje siguen usando el identificador original.
* **Almacenes personalizados.** `BaseSessionStore.supports_message_dedup` vale `False`. Los métodos heredados `is_message_processed()` y `record_processed_message()` lanzan `MessageDedupNotSupportedError` y no guardan el id. Un almacén que registra ids sobrescribe ambos métodos y asigna `supports_message_dedup = True`. Poner el indicador sin esas sobrescrituras sigue lanzando. `SessionStore` y `SQLiteSessionStore` ya registran ids. Un almacén que nunca llama a esos métodos puede dejar el indicador en `False`.
* **Voz y audio.** No hay una API de voz a texto, de texto a voz ni de audio. Un mensaje de WhatsApp cuyo tipo no es texto, incluida una nota de voz, no se transcribe. Cuando hay credenciales de salida, el canal envía `unsupported_media_message`. La voz no está prevista en la instalación base: convierte el audio a texto antes de `Runner.run_async()` y la respuesta a audio después, en el código de la aplicación o en un paquete aparte ([#269](https://github.com/GustavoBaranda/chatflow-agent/issues/269)).

---

## Instalación y requisitos

* **Python:** `3.10`, `3.11`, `3.12` o `3.13`
* **Dependencias del núcleo:** `pydantic>=2.6.0`, `httpx>=0.27.0,<1.0`

Instala únicamente los extras que tu despliegue requiera:

```bash
# Núcleo base (todos los motores LLM vía HTTPX, almacenes SQLite y en memoria, canal CLI)
pip install chatflow-agent

# Con conector de Webhooks para WhatsApp (FastAPI + Uvicorn)
pip install "chatflow-agent[whatsapp]"

# Con conector de Bot para Telegram (python-telegram-bot)
pip install "chatflow-agent[telegram]"

# Paquete completo de canales (extras telegram y whatsapp)
pip install "chatflow-agent[all]"
```

> [!NOTE]
> El extra `webhook`, deprecado en `0.5.0`, se elimina en `0.6.0`. Solo desaparece el atajo de instalación: `WhatsAppChannel` y tus propios webhooks siguen funcionando. Para tu propio servicio FastAPI, usa `pip install chatflow-agent fastapi uvicorn`; para ejecutar [`examples/webhook_api_service.py`](examples/webhook_api_service.py), usa `pip install chatflow-agent starlette uvicorn`. Consulta la [guía de migración a 0.6](docs/es/MIGRATION_0.6.md).

### Estado de las versiones

`chatflow-agent` está en **Beta**, y hoy no hay una línea de versiones estable. `pip install chatflow-agent` instala la última versión `0.5.x`, la única que recibe correcciones.

| Versión | Publicada como | Estado actual |
| :--- | :--- | :--- |
| `0.5.x` | Beta | Línea actual. Solo su última versión tiene soporte. |
| `0.4.0`, `0.4.1` | Production/Stable | Sin soporte. El proyecto pasó a la etiqueta Beta en `0.5.0` ([#262](https://github.com/GustavoBaranda/chatflow-agent/issues/262)). |
| `0.3.x` y anteriores | Alpha | Sin soporte. |

Una versión Beta puede cambiar su comportamiento. En una aplicación desplegada, fija la versión exacta que probaste y lee el [registro de cambios](CHANGELOG.md) antes de actualizar. La política de soporte está en [SECURITY.md](SECURITY.md).

---

## Inicio rápido

### Inicio rápido asíncrono multi-agente (Recomendado para Webhooks y Bots)

```python
import asyncio
from chatflow_agent import Agent, Runner

# 1. Definir agentes especialistas
tech_agent = Agent(
    name="TechSupport",
    model="gemini-3.5-flash-lite",
    instructions="Ayuda a los clientes a resolver problemas técnicos.",
)
billing_agent = Agent(
    name="Billing",
    model="gemini-3.5-flash-lite",
    instructions="Ayuda a los clientes con facturas, suscripciones y pagos.",
)

# 2. Agente recepcionista con handoffs autónomos entre pares
receptionist = Agent(
    name="Receptionist",
    model="gemini-3.5-flash-lite",
    instructions="Saluda cordialmente al cliente y derívalo a TechSupport o Billing según su consulta.",
    handoffs=[tech_agent, billing_agent],
)

async def main() -> None:
    # Usar 'async with Runner(...)' reutiliza el pool de conexiones HTTP entre turnos en GeminiEngine
    async with Runner(starting_agent=receptionist) as runner:
        result = await runner.run_async(
            session_id="usuario_whatsapp_1",
            user_message="¡Hola! Necesito ayuda con un error en la factura de mi cuenta.",
        )
        print(f"[{result.active_agent_name}]: {result.content}")
        # Salida: [Billing]: Con gusto te ayudo a revisar tu factura. ¿Me podrías indicar tu número de cuenta?

if __name__ == "__main__":
    asyncio.run(main())
```

### Inicio rápido síncrono (`runner.run()`)

Para scripts de consola, tareas programadas o aplicaciones síncronas donde no hay un event loop activo, puedes invocar `runner.run()` directamente:

```python
from chatflow_agent import Agent, Runner

agent = Agent(
    name="Asistente",
    model="gemini-3.5-flash-lite",
    instructions="Responde de forma concisa.",
)

runner = Runner(starting_agent=agent)
response = runner.run(session_id="usuario_sync_1", user_message="¡Hola!")
print(f"[{response.active_agent_name}]: {response.content}")
```

> [!NOTE]
> `runner.run()` administra su propio bucle de eventos mediante `asyncio.run()`. Si se invoca `runner.run()` dentro de un event loop que ya está en ejecución (por ejemplo, en un endpoint de FastAPI o dentro de una función `async def`), lanza un `RuntimeError` indicando que debe utilizarse `await runner.run_async(...)`. El parámetro opcional `turn_timeout`, solo por palabra clave, se reenvía a `run_async()`; si se omite o se pasa `None`, no hay límite.

---

## Nuestros colaboradores

`chatflow-agent` se construye gracias al aporte de una comunidad internacional de desarrolladores que contribuyen con código, correcciones de errores, mejoras de seguridad, pruebas automatizadas y documentación. Cada contribución —grande o pequeña— ayuda a mantener la librería sólida y accesible.

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/GustavoBaranda">
          <img src="https://avatars.githubusercontent.com/u/99224470?v=4&s=100" width="64" height="64" alt="@GustavoBaranda" /><br />
          <sub><b>@GustavoBaranda</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/KeuqS">
          <img src="https://avatars.githubusercontent.com/u/50778230?v=4&s=100" width="64" height="64" alt="@KeuqS" /><br />
          <sub><b>@KeuqS</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/mehdimirzafaruk">
          <img src="https://avatars.githubusercontent.com/u/78604694?v=4&s=100" width="64" height="64" alt="@mehdimirzafaruk" /><br />
          <sub><b>@mehdimirzafaruk</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/wzd8888">
          <img src="https://avatars.githubusercontent.com/u/324454403?v=4&s=100" width="64" height="64" alt="@wzd8888" /><br />
          <sub><b>@wzd8888</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/kudala-bharani">
          <img src="https://avatars.githubusercontent.com/u/121555407?v=4&s=100" width="64" height="64" alt="@kudala-bharani" /><br />
          <sub><b>@kudala-bharani</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/mikemikimike">
          <img src="https://avatars.githubusercontent.com/u/186855910?v=4&s=100" width="64" height="64" alt="@mikemikimike" /><br />
          <sub><b>@mikemikimike</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/ganeshmshetty">
          <img src="https://avatars.githubusercontent.com/u/174030451?v=4&s=100" width="64" height="64" alt="@ganeshmshetty" /><br />
          <sub><b>@ganeshmshetty</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/krishna2707">
          <img src="https://avatars.githubusercontent.com/u/104905235?v=4&s=100" width="64" height="64" alt="@krishna2707" /><br />
          <sub><b>@krishna2707</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/jsdhwfmax">
          <img src="https://avatars.githubusercontent.com/u/185589469?v=4&s=100" width="64" height="64" alt="@jsdhwfmax" /><br />
          <sub><b>@jsdhwfmax</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/aazminu">
          <img src="https://avatars.githubusercontent.com/u/203570326?v=4&s=100" width="64" height="64" alt="@aazminu" /><br />
          <sub><b>@aazminu</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/ompatil1906">
          <img src="https://avatars.githubusercontent.com/u/162890913?v=4&s=100" width="64" height="64" alt="@ompatil1906" /><br />
          <sub><b>@ompatil1906</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/sarantez">
          <img src="https://avatars.githubusercontent.com/u/219886830?v=4&s=100" width="64" height="64" alt="@sarantez" /><br />
          <sub><b>@sarantez</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/hyverysmart">
          <img src="https://avatars.githubusercontent.com/u/174257490?v=4&s=100" width="64" height="64" alt="@hyverysmart" /><br />
          <sub><b>@hyverysmart</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/Aaqibhafeezkhan">
          <img src="https://avatars.githubusercontent.com/u/292322256?v=4&s=100" width="64" height="64" alt="@Aaqibhafeezkhan" /><br />
          <sub><b>@Aaqibhafeezkhan</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/SumiRann1">
          <img src="https://avatars.githubusercontent.com/u/183981948?v=4&s=100" width="64" height="64" alt="@SumiRann1" /><br />
          <sub><b>@SumiRann1</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/jay23606">
          <img src="https://avatars.githubusercontent.com/u/4602056?v=4&s=100" width="64" height="64" alt="@jay23606" /><br />
          <sub><b>@jay23606</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/Iqranawaz-debug">
          <img src="https://avatars.githubusercontent.com/u/189026955?v=4&s=100" width="64" height="64" alt="@Iqranawaz-debug" /><br />
          <sub><b>@Iqranawaz-debug</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/dbdefault">
          <img src="https://avatars.githubusercontent.com/u/246079841?v=4&s=100" width="64" height="64" alt="@dbdefault" /><br />
          <sub><b>@dbdefault</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/Erfouni">
          <img src="https://avatars.githubusercontent.com/u/232311059?v=4&s=100" width="64" height="64" alt="@Erfouni" /><br />
          <sub><b>@Erfouni</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/bercedev">
          <img src="https://avatars.githubusercontent.com/u/75228263?v=4&s=100" width="64" height="64" alt="@bercedev" /><br />
          <sub><b>@bercedev</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/Gokulnaath07">
          <img src="https://avatars.githubusercontent.com/u/69805954?v=4&s=100" width="64" height="64" alt="@Gokulnaath07" /><br />
          <sub><b>@Gokulnaath07</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/tyza66">
          <img src="https://avatars.githubusercontent.com/u/83948628?v=4&s=100" width="64" height="64" alt="@tyza66" /><br />
          <sub><b>@tyza66</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/rahul05ranjan">
          <img src="https://avatars.githubusercontent.com/u/11793455?v=4&s=100" width="64" height="64" alt="@rahul05ranjan" /><br />
          <sub><b>@rahul05ranjan</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/MbappeWU">
          <img src="https://avatars.githubusercontent.com/u/41976297?v=4&s=100" width="64" height="64" alt="@MbappeWU" /><br />
          <sub><b>@MbappeWU</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/madhavidayma21">
          <img src="https://avatars.githubusercontent.com/u/98448374?v=4&s=100" width="64" height="64" alt="@madhavidayma21" /><br />
          <sub><b>@madhavidayma21</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/dannyward630">
          <img src="https://avatars.githubusercontent.com/u/71604164?v=4&s=100" width="64" height="64" alt="@dannyward630" /><br />
          <sub><b>@dannyward630</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/IENVYshanks">
          <img src="https://avatars.githubusercontent.com/u/139435017?v=4&s=100" width="64" height="64" alt="@IENVYshanks" /><br />
          <sub><b>@IENVYshanks</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/jamesyshd19-cmyk">
          <img src="https://avatars.githubusercontent.com/u/335269212?v=4&s=100" width="64" height="64" alt="@jamesyshd19-cmyk" /><br />
          <sub><b>@jamesyshd19-cmyk</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/jwalith4418-Mj">
          <img src="https://avatars.githubusercontent.com/u/232281058?v=4&s=100" width="64" height="64" alt="@jwalith4418-Mj" /><br />
          <sub><b>@jwalith4418-Mj</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/helmipradita">
          <img src="https://avatars.githubusercontent.com/u/50313181?v=4&s=100" width="64" height="64" alt="@helmipradita" /><br />
          <sub><b>@helmipradita</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/curforever">
          <img src="https://avatars.githubusercontent.com/u/77817413?v=4&s=100" width="64" height="64" alt="@curforever" /><br />
          <sub><b>@curforever</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/pranaykhodade1922-dot">
          <img src="https://avatars.githubusercontent.com/u/230861847?v=4&s=100" width="64" height="64" alt="@pranaykhodade1922-dot" /><br />
          <sub><b>@pranaykhodade1922-dot</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/saifofficial0778-svg">
          <img src="https://avatars.githubusercontent.com/u/243795448?v=4&s=100" width="64" height="64" alt="@saifofficial0778-svg" /><br />
          <sub><b>@saifofficial0778-svg</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/volkan-creator">
          <img src="https://avatars.githubusercontent.com/u/79569887?v=4&s=100" width="64" height="64" alt="@volkan-creator" /><br />
          <sub><b>@volkan-creator</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/loaff123">
          <img src="https://avatars.githubusercontent.com/u/133622825?v=4&s=100" width="64" height="64" alt="@loaff123" /><br />
          <sub><b>@loaff123</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/DX39062">
          <img src="https://avatars.githubusercontent.com/u/87467200?v=4&s=100" width="64" height="64" alt="@DX39062" /><br />
          <sub><b>@DX39062</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/alarape64">
          <img src="https://avatars.githubusercontent.com/u/323359519?v=4&s=100" width="64" height="64" alt="@alarape64" /><br />
          <sub><b>@alarape64</b></sub>
        </a>
      </td>
    </tr>
  </tbody>
</table>
<!-- ALL-CONTRIBUTORS-LIST:END -->

Colaboradores anteriores cuyas cuentas de GitHub ya no están disponibles: HarshRajSinghania, bfs2021.

Consulta el [listado completo de colaboradores en GitHub](https://github.com/GustavoBaranda/chatflow-agent/graphs/contributors) o revisa la sección de [Contribuciones](#-contribuciones) para sumarte al proyecto.

---

## Proveedores compatibles y configuración

### Configuración de claves de API

Puedes proporcionar tus credenciales mediante cualquiera de estos tres métodos:

#### 1. Directamente en el código Python

Pasa `api_key` al instanciar el `Runner` (compartida con el motor por defecto) o directamente a un `Agent` específico:

```python
# Pasándola al Runner (utilizada por el GeminiEngine predeterminado)
runner = Runner(starting_agent=mi_agente, api_key="AIzaSyTuClaveDeGemini")

# O directamente a un Agente específico
agente_grok = Agent(
    name="GrokSpecialist",
    provider="grok",
    model="grok-4.7",
    api_key="xai-tu-clave-aqui",
    instructions="Eres un especialista en análisis de datos.",
)
```

#### 2. Usando un archivo `.env`

Crea un archivo `.env` en la raíz de tu proyecto y cárgalo con `python-dotenv` (paquete externo opcional: `pip install python-dotenv`):

```env
GEMINI_API_KEY="AIzaSy..."
OPENAI_API_KEY="sk-..."
ANTHROPIC_API_KEY="sk-ant-..."
XAI_API_KEY="xai-..."
DEEPSEEK_API_KEY="sk-..."
GROQ_API_KEY="gsk_..."
```

```python
from dotenv import load_dotenv

load_dotenv()
```

#### 3. Mediante variables de entorno en la terminal

* **Windows (PowerShell):**
  ```powershell
  $env:GEMINI_API_KEY="AIzaSy..."
  ```
* **Linux / macOS (Bash/Zsh):**
  ```bash
  export GEMINI_API_KEY="AIzaSy..."
  ```

### Tabla de referencia de proveedores

| Proveedor | Motor | Variable de Entorno | Configuración en `Agent` |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `GeminiEngine` | `GEMINI_API_KEY` | `model="gemini-3.5-flash-lite"` |
| **OpenAI** | `OpenAIEngine` | `OPENAI_API_KEY` | `provider="openai"`, `model="gpt-5.4-mini"` |
| **Anthropic Claude** | `AnthropicEngine` | `ANTHROPIC_API_KEY` | `provider="anthropic"`, `model="claude-sonnet-4-6"` |
| **xAI Grok** | `OpenAIEngine` | `XAI_API_KEY` | `provider="grok"`, `model="grok-4.7"` |
| **DeepSeek** | `OpenAIEngine` | `DEEPSEEK_API_KEY` | `provider="deepseek"`, `model="deepseek-chat"` |
| **Groq** | `OpenAIEngine` | `GROQ_API_KEY` | `provider="groq"`, `model="llama-3.3-70b-versatile"` |
| **Ollama (Local)** | `OpenAIEngine` | *No requiere clave* | `provider="ollama"`, `model="gemma2:9b"` |
| **vLLM / Servidor Local** | `OpenAIEngine` | *No requiere en `localhost`* | `base_url="http://localhost:8000/v1"`, `model="..."` |

> [!NOTE]
> **Tools con modelos de razonamiento.**
> * [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) y [GPT-6 Sol](https://developers.openai.com/api/docs/models/gpt-6-sol) requieren `reasoning_effort="none"` para llamar a funciones en Chat Completions. Para usar tools y transferencias, pasa el modelo y el motor a `Agent`, por ejemplo `model="gpt-6-luna"` y `engine=OpenAIEngine(reasoning_effort="none")`. Según los informes de usuarios que se citan en [#302](https://github.com/GustavoBaranda/chatflow-agent/issues/302#issuecomment-8079077981), este ajuste también funciona con GPT-5.6.
> * [GPT-6 Astra, GPT-6.1 Sol y GPT-6.1 Terra](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6-astra) requieren la API de Responses para llamar a herramientas. [GPT-6.2 Astra y GPT-6.2 Sol](https://developers.openai.com/api/docs/guides/reasoning) rechazan `"none"`.
> * `AnthropicEngine` no conserva los bloques de thinking de Claude entre llamadas a tools ([#303](https://github.com/GustavoBaranda/chatflow-agent/issues/303)). Con los modelos que piensan por defecto, como Claude Sonnet 5.5 y 5.6, el razonamiento se pierde entre llamadas y la API puede responder HTTP 400. Según la documentación de Anthropic, `claude-sonnet-4-6` se ejecuta sin thinking salvo que una petición lo active.
>
> Recomendados hoy para usar tools, según la documentación de cada proveedor: `gemini-3.5-flash-lite`, `gpt-5.4-mini`, `claude-sonnet-4-6` y `grok-4.7`.

* **Motores HTTPX integrados:** Todos los motores (`GeminiEngine`, `OpenAIEngine` y `AnthropicEngine`) vienen incluidos de serie con `pip install chatflow-agent`, sin necesidad de instalar SDKs adicionales por proveedor.
* **Variables de entorno adicionales:** `GeminiEngine` también acepta `GOOGLE_API_KEY` como alternativa y `GOOGLE_GEMINI_BASE_URL` para endpoints personalizados. `Ollama` lee opcionalmente `OLLAMA_API_KEY`, y cualquier preset de `OpenAIEngine` respeta `<PROVEEDOR>_BASE_URL` (por ejemplo, `OPENAI_BASE_URL`, `OLLAMA_BASE_URL`).
* **Autodetección por prefijo de modelo:** Cuando se omite `provider` en `Agent`, `resolve_engine()` selecciona automáticamente el motor según el prefijo de `agent.model`:
  * **Google Gemini (`GeminiEngine`):** `gemini-*` (o motor por defecto)
  * **OpenAI (`OpenAIEngine`):** `gpt-*`, `o1*`, `o3*`, `chatgpt-*`
  * **Anthropic Claude (`AnthropicEngine`):** `claude-*`
  * **xAI Grok (`OpenAIEngine`):** `grok*`
  * **DeepSeek (`OpenAIEngine`):** `deepseek-*`
  * **Ollama Local (`OpenAIEngine`):** `gemma*`, `llama*`, `mistral*`, `qwen*`, `phi*`
  * **Groq y vLLM / Servidores Locales (`OpenAIEngine`):** Se seleccionan explícitamente mediante `provider="groq"` o `base_url="http://localhost:8000/v1"`.

### Esfuerzo de razonamiento en Chat Completions

`reasoning_effort` es un argumento de `OpenAIEngine` que solo se puede pasar por nombre. Si lo omites o pasas el valor `None` de Python, el motor omite el campo. Si pasas una cadena como `"none"`, el motor la envía en cada solicitud, incluso cuando no hay tools.

El constructor valida el valor según `provider`, incluso si cambias `base_url`. Con `provider="openai"` (valor predeterminado), acepta los [valores de Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) `"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"` y `"max"`. Para otros proveedores, el motor reenvía cualquier cadena no vacía sin espacios en blanco al principio ni al final. El constructor lanza `ConfigurationError` si el valor no es válido. Consulta qué valores admiten el endpoint y el modelo.

### Timeouts de las solicitudes a los motores

Estos límites se aplican a un intento HTTP. Son independientes del límite del turno. La espera entre reintentos queda fuera del timeout del intento.

* **`GeminiEngine(timeout_seconds=30.0)` acota cada intento en total.** `generate_turn_async()` envuelve el POST en `asyncio.wait_for(..., timeout=timeout_seconds)`. Una respuesta lenta o que llega de a poco no puede superar ese valor. El valor tiene que ser un número finito de segundos mayor que 0; un booleano, `0`, un negativo, `None` o un número no finito lanza `ConfigurationError`. Un cliente que el motor abre para ese intento se construye con el mismo timeout de `httpx`. Dentro de `async with runner:`, el pool compartido no tiene un timeout de cliente; cada solicitud pasa `timeout=timeout_seconds`.
* **`OpenAIEngine(timeout=60.0)` y `AnthropicEngine(timeout=60.0)` acotan cada operación HTTP, no el intento completo.** El número se pasa a `httpx.AsyncClient`, que lo aplica por separado a connect, read, write y pool. Una respuesta que sigue entregando bytes dentro de cada ventana de lectura puede tardar más que `timeout`. Para acotar la duración total de cada intento HTTP individual (sin incluir el backoff entre reintentos), pasa el parámetro opcional solo por palabra clave `attempt_timeout_seconds` (número positivo y finito; por defecto `None`, conservando el comportamiento actual). Al vencer, el intento se cancela, se lanza `ProviderError` y no se reintenta.
* **Qué se reintenta.** Un timeout de lectura, escritura o pool lanza `ProviderError` y no se reintenta. El vencimiento de `attempt_timeout_seconds` en `OpenAIEngine` o `AnthropicEngine` también lanza `ProviderError` y no se reintenta. `ConnectError` y `ConnectTimeout` sí se reintentan. En Gemini, un `asyncio.TimeoutError` del intento completo se reintenta solo cuando la traza del intento muestra que la conexión todavía se estaba abriendo y la solicitud no había empezado a enviarse. Los estados HTTP reintentables son `429`, `500`, `502`, `503` y `504`, más `529` en Anthropic. Un solo contador empieza en 0 y lo comparten esos fallos de conexión y esos estados. Mientras sea menor que `max_retries`, el motor espera y vuelve a intentar. `max_retries` vale 3 por defecto: un intento inicial más como máximo 3 reintentos (4 intentos). `GeminiEngine` lo recibe como argumento normal del constructor. `OpenAIEngine` y `AnthropicEngine` lo reciben solo por palabra clave, por ejemplo `OpenAIEngine(api_key=..., max_retries=1)`. Un booleano, un negativo o un valor que no es un entero lanza `ConfigurationError`; `0` está permitido.
* **La espera entre intentos** es backoff exponencial con jitter. La base exponencial es `base_delay` (`1.0` segundos por defecto) y el sleep queda acotado por `max_delay` (`10.0` segundos por defecto), así que nunca supera `max_delay`. `GeminiEngine` recibe ambos como argumentos normales del constructor. En `OpenAIEngine` y `AnthropicEngine` ambos son solo por palabra clave, por ejemplo `AnthropicEngine(api_key=..., base_delay=0.5, max_delay=4.0)`. Un booleano, un número negativo o un número no finito lanza `ConfigurationError`; `0` está permitido. `max_delay` puede ser menor que `base_delay`. En un reintento por estado, un `Retry-After` numérico válido reemplaza la base exponencial; Gemini también acepta una fecha HTTP. Un `Retry-After` inválido, negativo o no finito se ignora. Los reintentos de conexión no leen `Retry-After`. Esa espera no forma parte de `timeout`, `attempt_timeout_seconds` ni `timeout_seconds`.
* **Un turno completo** se acota con `Runner.run_async(..., turn_timeout=...)`, solo por palabra clave. El límite empieza cuando el turno tiene el lock de la sesión, así que la espera en cola no cuenta. Debe ser un número positivo y finito; `None` (el valor por defecto) no pone límite. Al vencer se cancela el trabajo asíncrono del turno, se restaura la sesión y se lanza `TimeoutError`. No detiene una tool síncrona (`def`) que ya empezó en su hilo de trabajo; la sesión queda protegida hasta que esa tool retorna. Consulta [Resiliencia y concurrencia en producción](#resiliencia-y-concurrencia-en-producción). `Runner.run(..., *, turn_timeout=None)` reenvía ese mismo límite, solo por palabra clave, a `run_async()`; el rollback ocurre a tiempo, pero `run()` puede retornar después del límite mientras termina una tool síncrona que ya estaba en ejecución. `CLIChannel(..., *, turn_timeout=None)` reenvía ese valor, solo por palabra clave, a `run()` en cada turno que despacha, desde el bucle interactivo y desde `send_message()` ([#266](https://github.com/GustavoBaranda/chatflow-agent/issues/266)). `None`, el valor por defecto, mantiene el turno del CLI sin límite. Al vencer, el CLI muestra el timeout en stderr y lee la línea siguiente; el runner ya revirtió la sesión. Una tool síncrona que ya empezó sigue ejecutándose, y `run()` la espera como se describe más abajo para `Runner.run()`. `TelegramChannel(..., *, turn_timeout=None)` reenvía ese valor, solo por palabra clave, a `run_async()` ([#239](https://github.com/GustavoBaranda/chatflow-agent/issues/239)). `None`, el valor por defecto, conserva el despacho anterior, sin límite. Un número positivo y finito revierte el turno al vencer y el bot envía `fallback_message`. Configúralo en producción cuando `concurrent_updates` es `False` o las tools son síncronas, para que un turno trabado no retenga los updates posteriores; una tool síncrona que ya empezó sigue protegiendo solo ese chat. `WhatsAppChannel(llm_timeout_seconds=120.0)` aplica ese valor como límite del turno después de tomar el lock; `None` o `inf` no ponen límite, y `queue_timeout_seconds` acota solo la espera de la sesión.
* **Un `http_client` inyectado conserva su propio timeout de `httpx`, y el motor nunca lo cierra.** `OpenAIEngine` y `AnthropicEngine` entonces no aplican su parámetro `timeout` a la solicitud, aunque `attempt_timeout_seconds` (si está configurado) sigue envolviendo cada intento en `asyncio.wait_for`. `GeminiEngine` sigue envolviendo el intento en `asyncio.wait_for(..., timeout=timeout_seconds)` y no reemplaza el timeout configurado en ese cliente, así que el límite del cliente puede dispararse antes.

En resumen: `timeout` es el límite por operación de `httpx`, `attempt_timeout_seconds` acota en total un único intento HTTP (sin incluir backoff ni reintentos) y `Runner.run_async(..., turn_timeout=...)` / `Runner.run(..., *, turn_timeout=...)` acota el trabajo asíncrono del turno completo entre intentos, backoff, tools y handoffs.

### Respuestas truncadas y rechazadas

Los motores leen por qué terminó una respuesta antes de convertirla en un turno. Los errores y los logs nombran al proveedor y el motivo, nunca el contenido de la conversación.

* **`AnthropicEngine` lee `stop_reason`.** `max_tokens` y `model_context_window_exceeded` indican que la respuesta quedó cortada. Si contiene llamadas a herramientas, el motor lanza `ProviderError` y ninguna herramienta se ejecuta. Si no tiene texto, lanza `ProviderError` en lugar de devolver una respuesta vacía. El texto truncado sin llamadas a herramientas se conserva y se registra con nivel `WARNING`. `refusal` y `schema_enforcement_failed` lanzan `ProviderError` y la respuesta se descarta; con `refusal`, el mensaje incluye `stop_details.category` cuando es un identificador corto como `cyber`, nunca la explicación. `end_turn`, `stop_sequence`, `tool_use` y un `stop_reason` ausente no cambian. Cualquier otro valor, como `pause_turn`, se registra con nivel `WARNING` y la respuesta se usa tal como llegó.
* **`OpenAIEngine` lee `choices[0].finish_reason`.** `length` indica que la respuesta quedó cortada; `insufficient_system_resource` y `aborted` de DeepSeek indican que la generación se interrumpió, y se tratan igual. Si una respuesta así contiene llamadas a herramientas, el motor lanza `ProviderError` y ninguna herramienta se ejecuta. Si no tiene texto, lanza `ProviderError` en lugar de devolver una respuesta vacía. El texto truncado sin llamadas a herramientas se conserva y se registra con nivel `WARNING`. `content_filter` lanza `ProviderError` y la respuesta se descarta. `stop`, `tool_calls` y un `finish_reason` ausente no cambian, como tampoco una respuesta sin `choices`. Cualquier otro valor se registra con nivel `WARNING` y la respuesta se usa tal como llegó. Los errores nombran al proveedor configurado, por ejemplo `DEEPSEEK`.
* **`GeminiEngine` lee `candidates[0].finishReason`.** `MAX_TOKENS` y `CONTINUATION` indican que la respuesta quedó cortada. Si una respuesta así contiene llamadas a funciones, el motor lanza `ProviderError` y ninguna herramienta se ejecuta. Si no tiene texto, lanza `ProviderError` en lugar de devolver una respuesta vacía. El texto truncado sin llamadas a funciones se conserva y se registra con nivel `WARNING`. La salida bloqueada (`SAFETY`, `RECITATION`, `LANGUAGE`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, `ESCALATION`, `PUP_LIMITED_DISABLED` y sus equivalentes `IMAGE_*`) y la salida mal formada (`MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`, `TOO_MANY_TOOL_CALLS`, `MISSING_THOUGHT_SIGNATURE`, `MALFORMED_RESPONSE`) lanzan `ProviderError` y la respuesta se descarta; `finishMessage` no se incluye. `STOP`, `FINISH_REASON_UNSPECIFIED` y un `finishReason` ausente no cambian, como tampoco una respuesta sin candidatos. Cualquier otro valor, como `OTHER`, se registra con nivel `WARNING` y la respuesta se usa tal como llegó. Un prompt bloqueado (`promptFeedback.blockReason`) ya lanzaba `ProviderError` antes de este cambio.

Un `ProviderError` lanzado durante un turno revierte el turno. `TelegramChannel` y `WhatsAppChannel` envían entonces `fallback_message`; `CLIChannel` imprime el error.

### Orden de precedencia en la resolución del motor (`resolve_engine`)

Al ejecutar un turno para un `Agent`, el `Runner` resuelve el motor LLM en este orden exacto:

1. **Motor explícito del agente (`agent.engine`):** Si se pasó una instancia de `BaseEngine` a `Agent(engine=...)`, se utiliza siempre.
2. **Proveedor explícito del agente (`agent.provider`):** Se resuelve cuando `agent.provider` está definido (`gemini`/`google`, `anthropic`/`claude`, `openai`, `grok`/`xai`, `ollama`/`gemma`, `deepseek` o `groq`).
3. **Endpoint personalizado del agente (`agent.base_url`):** Si se define `agent.base_url` sin un `provider` explícito, enruta a `OpenAIEngine` (seleccionando el preset oficial si la URL coincide con un endpoint oficial, o exigiendo `api_key` explícita salvo en `localhost`).
4. **Motor explícito del Runner (`Runner(engine=...)`):** Si se pasó un `engine` personalizado al `Runner`, tiene prioridad sobre las heurísticas por prefijo de nombre de modelo.
5. **Heurísticas por prefijo del modelo (`agent.model`):** Detecta automáticamente `claude-*`, `gpt-*`/`o1*`/`o3*`/`chatgpt-*`, `grok*`, `deepseek-*` y `gemma*`/`llama*`/`mistral*`/`qwen*`/`phi*`. Los prefijos `text-embedding-*` y `dall-e*` también se enrutan a `OpenAIEngine`; corresponden a familias de modelos de OpenAI que no son necesariamente modelos conversacionales.
6. **Motor por defecto del Runner / fallback a Gemini:** Utiliza el `GeminiEngine` por defecto del `Runner` (configurado con `Runner(api_key=...)`) o recurre a `GeminiEngine(api_key=agent.api_key)`. Si el agente define su propia `api_key`, se usa el `GeminiEngine` por defecto del `Runner` con esa clave en lugar de la del `Runner`; el proveedor sigue siendo Gemini. Un motor pasado explícitamente con `Agent(engine=...)` o `Runner(engine=...)` nunca se modifica.

> [!IMPORTANT]
> **Aislamiento de credenciales de entorno por host:** Por seguridad, las variables de entorno (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `XAI_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`) solo se envían cuando el cliente se conecta a los endpoints HTTPS oficiales de cada proveedor (`api.openai.com`, `api.anthropic.com`, `api.x.ai`, `api.deepseek.com`, `api.groq.com`). Nunca se reenvían a endpoints `base_url` personalizados ni a servidores locales Ollama/vLLM. Para autenticar contra un proxy compatible con OpenAI propio, pasa `api_key="..."` explícitamente en el `Agent` o en `OpenAIEngine` (o `api_key=""` si no requiere autenticación). En un endpoint oficial, un `OpenAIEngine` sin `api_key` y sin la variable de entorno lanza `ProviderError` con el nombre de la variable antes de enviar nada; `api_key=""` sigue sin enviar credenciales.

> [!WARNING]
> **Vertex AI no está soportado.** `GeminiEngine` invoca únicamente la API de Gemini Developer (Google AI Studio) mediante una clave de API. Application Default Credentials (ADC) y las variables `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT` y `GOOGLE_CLOUD_LOCATION` no se utilizan, por lo que las configuraciones que dependían de ellas fallarán con `ProviderError("Gemini API client is not configured. ...")`. Utiliza una clave de API de Gemini o proporciona tu propio motor mediante `Runner(engine=...)`.
>
> **`GeminiEngine.client` fue eliminado en v0.4.0.** Ese atributo almacenaba el cliente de `google-genai`, que ya no es una dependencia del proyecto. Asignarle un objeto simulado (mock) ya no tiene efecto. Si necesitas invocar el SDK directamente, instala `google-genai` y crea tu propio cliente. Para simular respuestas de Gemini en tests o personalizar el transporte HTTP, pasa un `httpx.AsyncClient` mediante `GeminiEngine(http_client=...)`; el cliente permanece bajo tu control y debe usarse en un único event loop. Consulta el [CHANGELOG](CHANGELOG.md) para ver los pasos de migración.
>
> **Prefiere autenticación por cabecera (`api_key_in_query=False`).** Por defecto, `GeminiEngine` envía la clave API en la cabecera `x-goog-api-key`. Mantén `api_key_in_query=False` siempre que sea compatible con tu endpoint: `api_key_in_query=True` incluye la clave en la URL (`?key=...`), que `httpx` registra en nivel `INFO`. Consulta [SECURITY.md](SECURITY.md#seguridad-operativa-registro-de-dependencias-http) para configurar el logging HTTP de forma segura.

---

## Agentes, herramientas y handoffs

### A. Agente Cloud con herramientas (Tools)

Registra funciones de Python síncronas o asíncronas (incluyendo instancias de clases invocables y objetos `functools.partial`) mediante `@agent.tool`, el decorador independiente `@tool` o `agent.add_tool()`:

```python
import asyncio
from chatflow_agent import Agent, Runner

agente_soporte = Agent(
    name="SoporteTienda",
    model="gemini-3.5-flash-lite",  # O provider="openai", model="gpt-5.4-mini"
    instructions="Eres un asistente cordial de atención al cliente para una tienda online.",
)

@agente_soporte.tool
def consultar_pedido(pedido_id: str, incluir_detalle: bool = False) -> dict:
    """Consulta el estado de despacho y envío de un pedido por su identificador."""
    return {
        "pedido_id": pedido_id,
        "estado": "En distribución",
        "transporte": "Envíos Express",
        "llegada_estimada": "Hoy antes de las 18:00 hs",
        "incluir_detalle": incluir_detalle,
    }

async def main() -> None:
    async with Runner(starting_agent=agente_soporte) as runner:
        respuesta = await runner.run_async(
            session_id="cliente_101",
            user_message="Hola, ¿podrías revisar en qué estado se encuentra mi pedido #PED-9921?",
        )
        print(f"[{respuesta.active_agent_name}]: {respuesta.content}")

if __name__ == "__main__":
    asyncio.run(main())
```

### B. Agente 100% local y gratuito (Google Gemma vía Ollama)

Ejecuta agentes de forma 100% local en tu equipo, sin costos de API y con privacidad total de datos utilizando [Ollama](https://ollama.com):

1. Inicia Ollama con Gemma: `ollama run gemma2:9b` (o `gemma2:2b`)
2. Ejecuta este script (funciona de serie con `pip install chatflow-agent`):

```python
import asyncio
from chatflow_agent import Agent, Runner

# Se conecta a http://localhost:11434/v1 sin requerir claves de API
agente_local = Agent(
    name="AnalistaLocal",
    provider="ollama",
    model="gemma2:9b",
    instructions="Analizas reportes financieros confidenciales de manera local.",
)

@agente_local.tool
def calcular_iva(subtotal: float, tasa_porcentaje: float = 21.0) -> dict:
    """Calcula el impuesto de IVA y el monto total de una operación comercial."""
    iva = subtotal * (tasa_porcentaje / 100.0)
    return {"subtotal": subtotal, "iva": round(iva, 2), "total": round(subtotal + iva, 2)}

async def main() -> None:
    runner = Runner(starting_agent=agente_local)
    respuesta = await runner.run_async(
        session_id="usuario_local",
        user_message="Calcula el IVA de una factura de 450 dólares.",
    )
    print(f"[{respuesta.active_agent_name}]: {respuesta.content}")

if __name__ == "__main__":
    asyncio.run(main())
```

### C. Swarm multi-agente con handoffs autónomos

Los agentes pueden delegar la conversación a especialistas pares declarando `handoffs=[...]` (lo que genera automáticamente herramientas `transfer_to_<agente>`) o devolviendo un objeto `Handoff` con `context_updates` desde una herramienta personalizada:

```python
import asyncio
from chatflow_agent import Agent, Handoff, Runner

agente_tecnico = Agent(
    name="SoporteTecnico",
    model="gemini-3.5-flash-lite",
    instructions="Diagnosticas problemas de hardware y software.",
)

@agente_tecnico.tool
def diagnosticar_dispositivo(dispositivo_id: str) -> str:
    """Verifica la telemetría de un dispositivo."""
    return f"Dispositivo {dispositivo_id}: Todos los sensores nominales. Firmware v2.1 actualizado."

agente_facturacion = Agent(
    name="Facturacion",
    model="gemini-3.5-flash-lite",
    instructions="Gestionas facturas, suscripciones y solicitudes de reembolso.",
    handoff_description="Derivar para facturas, suscripciones y solicitudes de reembolso.",
)

recepcionista = Agent(
    name="Recepcion",
    model="gemini-3.5-flash-lite",
    instructions="Saluda al cliente y transfiere a SoporteTecnico o Facturacion según corresponda.",
    handoffs=[agente_tecnico, agente_facturacion],
)

# Opcional: herramienta personalizada que devuelve un Handoff explícito con actualización de metadatos
@recepcionista.tool
def escalar_facturacion_vip(cuenta_id: str) -> Handoff:
    """Deriva a un cliente VIP a Facturacion y guarda su ID de cuenta en los metadatos de la sesión."""
    # cuenta_id proviene del modelo y no es autorización: comprueba el acceso antes de usarlo.
    return Handoff(
        target_agent_name="Facturacion",
        reason="Consulta de facturación VIP",
        context_updates={"vip_account_id": cuenta_id},
    )

async def main() -> None:
    async with Runner(starting_agent=recepcionista) as runner:
        respuesta = await runner.run_async(
            session_id="cliente_77",
            user_message="Mi dispositivo DEV-42 parpadea en rojo. ¿Pueden ejecutar un diagnóstico?",
        )
        print(f"Agente Activo: {respuesta.active_agent_name}")  # Salida: SoporteTecnico
        print(f"Respuesta: {respuesta.content}")

if __name__ == "__main__":
    asyncio.run(main())
```

> [!NOTE]
> * **Instrucciones dinámicas:** `Agent(instructions=...)` acepta tanto un `str` como un invocable sin argumentos `Callable[[], str]` que se evalúa antes de cada llamada al LLM.
> * **Descripciones de handoff (`handoff_description`):** Pasa el parámetro solo por palabra clave `Agent(..., handoff_description="...")` para definir de forma literal la descripción de la herramienta sintética `transfer_to_<agente>` (debe ser una cadena no vacía ni solo espacios cuando se establece, o `None`; los valores inválidos lanzan `ConfigurationError`). Cuando se omite (`None`), la herramienta sintética usa solo el nombre del agente destino (`Hand off the dialogue to '<nombre>'.`) y no lee ni expone `instructions` (las instrucciones invocables no se evalúan al listar las herramientas de handoff).
> * **Unicidad de nombres de agentes:** Cada instancia distinta de `Agent` en un enjambre (o registrada posteriormente mediante `agent.add_handoff()` / `runner.register_agent()`) debe tener un `name` único y no vacío. Registrar dos instancias distintas de `Agent` con el mismo `name` lanza `ValueError` de forma inmediata.
> * **Llamadas después de un handoff:** cuando una respuesta del modelo contiene un handoff y otras llamadas a herramientas, las llamadas anteriores al handoff se ejecutan normalmente. Después del primer handoff exitoso, las llamadas restantes de esa respuesta no se ejecutan, ni con el agente anterior ni con el nuevo. Cada una recibe un `ToolResult` de error (`is_error=True`) que indica que se omitió por la transferencia, y el agente nuevo decide qué hacer en su propio turno. Con dos handoffs en una misma respuesta, solo vale el primero.

### Esquemas de parámetros de herramientas y `ToolSchemaError`

**Resultados de herramientas y metadatos serializables en JSON.** Los valores devueltos por las herramientas y los metadatos de sesión deben ser compatibles con JSON. En los motores Gemini, OpenAI-compatible y Anthropic, `datetime`/`date`/`time` pasan a cadenas ISO-8601 y los modelos Pydantic usan `model_dump(mode="json")`. La persistencia de metadatos en SQLite es estricta: los objetos no soportados lanzan `JsonCodecError` en lugar de guardarse como cadenas. La codificación hacia el proveedor puede seguir convirtiendo hojas restantes con `str(...)`. Un resultado de herramienta que aun así no se puede codificar, como uno con una referencia circular o una clave de diccionario que no es cadena, se convierte en un `ToolResult` de error con el `trace_id` del turno, igual que los demás fallos de herramientas, y el turno continúa; el valor original no se registra ni se envía al modelo.


`Tool` inspecciona las anotaciones de tipos de Python y genera esquemas compatibles con cada proveedor de forma automática:

* **Tipos primitivos:** `str`, `int`, `float`, `bool`
* **Contenedores:** `list[T]`, `tuple[T, ...]`, `set[T]`, `frozenset[T]`, `Sequence[T]` (mapeados a `ARRAY` con esquema `items`), `dict[K, V]`, `Mapping[K, V]` (mapeados a `OBJECT`)
* **Nulabilidad y uniones:** `Optional[T]` / `T | None` conserva `nullable: True`; `int | float` se amplía a `NUMBER`; las uniones de múltiples tipos (`int | str`) generan `anyOf`.
* **Anotaciones avanzadas:** Soporta `typing.Annotated[T, ...]`, anotaciones pospuestas (`from __future__ import annotations`) y argumentos variádicos `*args` / `**kwargs` (excluidos del esquema).
* **Validación fail-fast (`ToolSchemaError`):** Si una unión o tipo opcional contiene una clase personalizada sin mapeo concreto a JSON Schema (por ejemplo, `MiClase | None`), el registro de la herramienta lanza `ToolSchemaError` inmediatamente en lugar de degradarse silenciosamente a `STRING`.

### Validación de argumentos de tools en tiempo de ejecución

Las tools validan por defecto (`validate_args=True`) los argumentos provistos por el modelo conforme a sus anotaciones de Python antes de una ejecución síncrona o asíncrona. Las cadenas numéricas habituales se convierten a `int` o `float`, los valores numéricos se convierten a `str` para parámetros de cadena y los booleanos, contenedores, `NaN` e infinitos no válidos se rechazan según la anotación de destino. Una llamada rechazada lanza `ToolArgumentValidationError` antes de ejecutar la función subyacente.

La validación también se aplica cuando el código de la aplicación llama directamente a una `Tool` decorada, por lo que las pruebas y los llamadores directos que antes esperaban un `TypeError` nativo ahora pueden recibir `ToolArgumentValidationError`. Desactiva la validación solo para tools que acepten valores sin procesar intencionalmente, mediante `@tool(validate_args=False)` o `agent.add_tool(funcion, validate_args=False)`.

### Identidad, argumentos de tools y autorización

La validación de argumentos comprueba tipos y estructura, no permisos. Distingue estos cuatro conceptos:

| Concepto | Significado |
| :--- | :--- |
| Identidad del remitente | La cuenta de la plataforma que el canal informa como remitente del mensaje. |
| Argumentos de la tool | Valores generados por el modelo. Son solicitudes, no pruebas de identidad. |
| Metadatos de sesión | Estado persistente que pueden escribir el canal, la aplicación o una tool (mediante `Handoff.context_updates`). Puede contener valores que provienen del modelo. |
| Autorización | La decisión de la aplicación sobre qué puede consultar o modificar cada usuario. |

Actualmente, el framework no expone la identidad del remitente del turno ni los metadatos de sesión a través del contexto de ejecución de las tools. Las tools reciben los argumentos declarados, que pueden ser generados por el modelo.

Un `account_id`, `invoice_id` o identificador similar escrito por el modelo no demuestra que el usuario tenga derecho a acceder a esos datos, aunque el registro exista. No devuelvas datos personales solo porque el identificador coincida. Tu aplicación debe verificar al usuario por sus propios medios antes de permitir el acceso, por ejemplo con un código enviado a un contacto registrado previamente.

Las tools de ejemplo de este repositorio que consultan cuentas, facturas o pedidos devuelven datos ficticios fijos y no incluyen esta comprobación.

### Límites del Runner y excepciones públicas

| Parámetro / Excepción | Valor por defecto / Base | Descripción |
| :--- | :--- | :--- |
| `max_tool_iterations` (`Runner`) | `10` | Entero >= 1. Al agotarse, lanza `MaxIterationsError` y restaura el estado previo al turno. Consulta la [guía de migración a 0.5](docs/es/MIGRATION_0.5.md). |
| `max_tool_output_bytes` (`Runner`) | `None` | Límite por resultado de herramienta, solo por palabra clave. Un entero de al menos 19 limita los bytes del JSON codificado. Si se supera, el historial y el modelo reciben `{"truncated": true}`. `None` desactiva el límite. |
| `max_handoffs_per_turn` (`Runner`) | `5` | Entero >= 0. El valor 0 desactiva las transferencias. Cantidad máxima de transferencias entre agentes permitidas en un mismo turno; al superarse, registra un `ToolResult` de error (`is_error=True`) y omite las llamadas a herramientas restantes de ese lote. |
| `turn_timeout` (`run_async`, `run`) | `None` | Límite de tiempo opcional por turno en segundos, solo por palabra clave en ambos. `run()` lo reenvía a `run_async()`. Comienza tras adquirir el lock de la sesión. |
| `ChatFlowError` | `Exception` | Clase base de todas las excepciones públicas de `chatflow_agent`. |
| `ConfigurationError` | `ChatFlowError`, `ValueError` | Lanzada tempranamente ante configuración inválida de agente, motor, proveedor o endpoint (p. ej., proveedor no soportado, base_url contradictorio en Gemini, api_key faltante en endpoint personalizado). |
| `ProviderError` | `ChatFlowError` | Lanzada ante errores de API del proveedor LLM, respuestas bloqueadas o payloads malformados (extractos acotados a 1.000 caracteres). |
| `ToolSchemaError` | `ChatFlowError` | Lanzada al registrar una herramienta cuando un miembro de una unión no puede mapearse a JSON Schema. |
| `ToolExecutionError` | `ChatFlowError` | Lanzada cuando falla la ejecución directa de una herramienta mediante `Tool.execute_async()`. |
| `ToolArgumentValidationError` | `ToolExecutionError` | Lanzada cuando los argumentos provistos por el LLM no superan la validación de esquema antes de ejecutar la herramienta. |
| `AgentHandoffError` | `ChatFlowError` | Lanzada cuando un handoff apunta a un agente destino desconocido o no autorizado (no declarado en `current_agent.handoffs`). |
| `MaxIterationsError` | `ChatFlowError` | Lanzada cuando se alcanza `max_tool_iterations` sin una respuesta final, después de revertir el turno. Expone `agent_name`, `max_tool_iterations` y `tool_calls_executed`. |
| `ReentrantTurnError` | `ChatFlowError`, `RuntimeError` | Lanzada cuando un turno intenta iniciar otro turno de la misma sesión en línea. |
| `CrossLoopTurnError` | `ChatFlowError`, `RuntimeError` | Lanzada por `SessionStore` cuando `run_async()` o `reset_session_async()` apuntan a una sesión que ya está en uso en otro bucle de eventos, en lugar de esperar un candado que no puede compartirse entre bucles. |
| `SessionDeletedError` | `ChatFlowError` | Lanzada cuando la sesión SQLite de un turno en curso se elimina concurrentemente. |
| `SessionStorageError` | `ChatFlowError` | Lanzada por `SQLiteSessionStore` cuando falla una operación de SQLite, como una base bloqueada o un archivo dañado. También es una instancia de la clase original de `sqlite3` (por ejemplo, `sqlite3.OperationalError`), y `__cause__` conserva el error original. |
| `MessageDedupNotSupportedError` | `ChatFlowError` | Lanzada cuando se llama a `is_message_processed()` o `record_processed_message()` en un almacén que no registra ids de mensaje. |
| `DependencyError` | `ChatFlowError` | Lanzada cuando falta instalar un paquete opcional de proveedor o canal. |
| `JsonCodecError` | `ChatFlowError` | Lanzada cuando la codificación JSON de metadatos de sesión u otros valores no puede completarse sin una coerción insegura. |

---

## Sesiones, persistencia y concurrencia

`chatflow-agent` ofrece almacenes de sesión sin dependencias externas adicionales que conservan el historial de conversación, el agente especialista activo y los metadatos de la sesión entre turnos y reinicios del proceso.

### Almacenamiento en memoria (`SessionStore`)

Ideal para scripts locales, pruebas unitarias y sesiones efímeras:

```python
from chatflow_agent import Runner, SessionStore

runner = Runner(
    starting_agent=receptionist,
    session_store=SessionStore(default_max_turns=40),
)
```

### Almacenamiento SQLite en disco y en memoria (`SQLiteSessionStore`)

Basado en el módulo estándar `sqlite3` de Python con transacciones atómicas, poda por ventana deslizante y deduplicación de mensajes de webhooks (`dedup_ttl_hours=192`). Los almacenes en archivo usan Write-Ahead Logging (`WAL`) y persisten entre reinicios; los almacenes `":memory:"` usan una base en memoria con caché compartida, sin WAL, y sus datos se pierden al cerrar el almacén:

```python
from chatflow_agent import Runner, SQLiteSessionStore

# Almacén SQLite en archivo (persiste entre reinicios del servidor)
with SQLiteSessionStore(db_path="conversaciones.db", default_max_turns=30) as session_store:
    runner = Runner(starting_agent=receptionist, session_store=session_store)
    # ... ejecutar la aplicación ...

# O almacén SQLite en memoria compartida para pruebas de integración rápidas y aisladas:
memory_sqlite = SQLiteSessionStore(":memory:")
try:
    runner = Runner(starting_agent=receptionist, session_store=memory_sqlite)
finally:
    memory_sqlite.close()
```

**Ventajas clave de persistencia:**

* **Persistencia del agente activo:** Cuando un cliente es derivado a `Facturacion`, el nombre del agente activo y los `metadata` se guardan en SQLite. Tras reiniciar el servidor, los mensajes siguientes continúan directamente con `Facturacion`.
* **Poda por ventana deslizante (FIFO):** Conserva los últimos `default_max_turns` turnos completos del usuario y descarta mensajes antiguos para acotar la ventana de contexto enviada al LLM.
* **Gestión explícita del ciclo de vida:** Utiliza `with SQLiteSessionStore(...) as store:` o invoca `store.close()` al apagar el servicio para liberar conexiones `:memory:` y cerrar limpiamente el pool de hilos de trabajo.

### Resiliencia y concurrencia en producción

`chatflow-agent` incorpora protecciones nativas diseñadas específicamente para el tráfico real de canales de mensajería:

* **Candado de concurrencia por sesión (`asyncio.Lock`):** Si un usuario envía varios mensajes consecutivos en pocos segundos (mensajes rápidos o transcripciones de notas de voz), los turnos de una misma sesión se ejecutan de a uno. Esto evita condiciones de carrera, ejecuciones cruzadas de herramientas y corrupción de historiales. Se ejecutan en el orden en que empiezan a esperar la sesión (`asyncio.Lock` es justo); ese es el orden en que el canal inicia los turnos, que normalmente, aunque no siempre, coincide con el orden en que se enviaron los mensajes. Con `SQLiteSessionStore`, cada turno en espera vuelve a leer el historial, el agente activo y la metadata confirmados por el turno anterior antes de empezar.
  * **Alcance:** la garantía vale dentro de un proceso, una instancia del store y un event loop en ejecución (por ejemplo, un worker de Uvicorn, un bot de Telegram o llamadas sucesivas a `Runner.run()`). **No** se serializan los turnos de una misma sesión que provienen de varias instancias del store sobre el mismo archivo, de varios procesos o de varios threads con su propio event loop.
  * **Turnos iniciados desde un turno:** el código que inicia un turno (una tool, o una tarea o thread que la tool inicia) no puede iniciar otro turno de la misma sesión mientras ese turno se ejecuta: `runner.run_async()` / `runner.run()` lanzan `ReentrantTurnError` (un `RuntimeError`) en lugar de esperar un cerrojo que el turno actual podría estar esperando. Para encolar un turno posterior de la misma sesión, usa `runner.spawn_turn(session_id, mensaje)`: devuelve una `asyncio.Task` que se ejecuta cuando termina el turno actual. Nunca esperes esa tarea dentro del turno que la creó; espérala (o lee su excepción) después. Los turnos de otras sesiones pueden esperarse desde una tool normalmente.
  * **`spawn_turn()` con `Runner.run()` y `CLIChannel`:** `run()` cierra su bucle de eventos al terminar, así que antes completa los turnos encolados con `spawn_turn()`, y sigue devolviendo la respuesta del primer turno. Con `turn_timeout`, los espera a todos durante esa misma cantidad de segundos adicionales como máximo. Cancela y revierte los que no terminaron, y registra un `WARNING`, si esa espera vence, si el primer turno falla o si `run()` se interrumpe (por ejemplo, con Ctrl-C). Sin `turn_timeout`, los turnos que siguen encolando otros pueden mantener a `run()` esperando indefinidamente. `CLIChannel` usa `run()`: imprime la primera respuesta cuando terminan los turnos encolados, y no imprime las respuestas de estos.
  * **Borrar una sesión SQLite:** `SQLiteSessionStore.delete()` y `clear()` no esperan a los turnos en curso. Un turno que se ejecuta contra `SQLiteSessionStore` cuando se borra su sesión falla con `SessionDeletedError` sin dejar filas de sesión; un turno que esperaba esa sesión inicia una sesión nueva y vacía. Borrar elimina los datos de la sesión SQLite; no bloquea su id, por lo que un mensaje nuevo vuelve a crearla. Esta protección ante eliminaciones es específica de `SQLiteSessionStore` y no debe inferirse para el almacén en memoria `SessionStore`.
  * **SQLite y el event loop:** con un `SQLiteSessionStore` en archivo, las lecturas y escrituras de sesión del `Runner`, del webhook de WhatsApp y del `/reset` de Telegram se ejecutan en un pool de 4 hilos propio del store, por lo que un disco lento o una base bloqueada por otro escritor no detiene otras solicitudes, sesiones ni timeouts. Una llamada SQLite ya iniciada no se puede interrumpir: un turno cancelado o vencido espera su escritura en curso, se revierte y recién entonces lanza la excepción (el timeout se detecta a tiempo, pero se informa cuando el rollback quedó guardado, hasta `busy_timeout`, 10 s, por escritura mientras la base está bloqueada). El webhook de WhatsApp sigue confirmando después de su escritura de deduplicación, y responde HTTP 500 si el bloqueo dura más que `busy_timeout` (Meta reintenta). `SessionStore`, los stores SQLite `:memory:`, las subclases y los stores personalizados siguen ejecutándose en el event loop. Esto no hace seguro un mismo archivo SQLite para varios workers o procesos.
  * **Límite de tiempo del turno:** `await runner.run_async(session_id, mensaje, turn_timeout=30)` limita el turno en sí (solo por nombre, en segundos). `runner.run(session_id, mensaje, turn_timeout=30)` reenvía el mismo límite. El límite empieza cuando el turno tiene la sesión, por lo que el tiempo que espera detrás de turnos anteriores de la misma sesión no cuenta. Al vencer, el turno se cancela, la sesión vuelve al estado previo al turno y se lanza `TimeoutError`. Debe ser un número positivo y finito; el valor por defecto, `None`, no pone límite. `CLIChannel(turn_timeout=...)` reenvía uno a `run()` en cada turno que despacha.
  * **Tools síncronas después de un timeout:** una tool síncrona (`def`) se ejecuta en un thread de trabajo, y Python no puede detener un callable que ya comenzó. Con `Runner.run_async()`, el timeout y el rollback conversacional se informan sin esperar indefinidamente ese callable, mientras la sesión permanece protegida hasta que realmente retorna o lanza una excepción. Con `Runner.run()`, el rollback también ocurre al vencer `turn_timeout`, pero el cierre de su event loop privado espera al executor por defecto donde corre ese callable, por lo que `TimeoutError` normalmente se lanza recién cuando el callable retorna o lanza una excepción. En Python 3.10 y 3.11 esa espera no tiene límite; en Python 3.12+ asyncio deja de esperar a los 300 segundos y emite un `RuntimeWarning`, así que `run()` puede lanzarlo mientras el callable sigue en ejecución. Los turnos posteriores de esa sesión no comienzan mientras siga ejecutándose; para los canales, esta espera por trabajo residual cuenta dentro de `queue_timeout_seconds`. Las demás sesiones continúan normalmente. Si el callable nunca termina, la sesión afectada permanece protegida (las solicitudes de canal acotadas reciben el fallback configurado por timeout de cola); configura timeouts en el I/O de la propia tool y diseña efectos secundarios idempotentes. Las tools asíncronas conservan su cancelación normal.
  * **WhatsApp:** cada mensaje tiene dos límites separados. `queue_timeout_seconds` (120 por defecto) limita la espera detrás de turnos anteriores de la misma sesión: si vence, el usuario recibe `fallback_message` y el turno nunca se ejecuta (el mensaje no se agrega al historial y, como antes, un reintento de Meta con el mismo `wamid` se descarta). `llm_timeout_seconds` (120 por defecto) limita el turno en sí y empieza cuando el turno tiene la sesión: al vencer, el turno se cancela y se revierte, y el usuario recibe `fallback_message`. Por eso una respuesta puede tardar hasta `queue_timeout_seconds + llm_timeout_seconds`. Los logs distinguen los casos: `Session busy ...` (límite de espera), `Turn timed out ...` (límite del turno), `Dispatch backstop expired ...` (un `dispatch_async()` personalizado que nunca llegó a `Runner.run_async()`) y `TimeoutError raised while dispatching ...` (un `TimeoutError` del proveedor u otro código, no un límite del canal). `llm_timeout_seconds=None` o `inf` no pone límite al turno. Cuando una entrega del webhook trae mensajes de varios remitentes, se procesan a la vez hasta `max_concurrent_senders` de ellos (10 por defecto, solo por nombre), y los mensajes de cada remitente mantienen su orden. El límite se aplica a cada entrega, no a todo el canal; redúcelo si el límite de peticiones de tu proveedor es bajo.

* **Escudo Anti-500 para Webhooks de Meta:** Si tu endpoint devuelve un error 500, los servidores de Meta reintentan agresivamente la entrega, saturando el servidor. `WhatsAppChannel` captura caídas o límites de cuota de los LLMs, responde **HTTP 200** a Meta para detener la tormenta de reintentos, envía al cliente el `fallback_message` configurado y registra el diagnóstico de forma limpia.

* **Manejo seguro de multimedia y eventos ignorados:** Los audios, fotos y archivos PDF son interceptados con `unsupported_media_message`, mientras que las reacciones (`reaction`) y eventos de sistema (`system`) de WhatsApp se ignoran limpiamente con HTTP 200 sin invocar el `Runner` ni enviar mensajes salientes.

* **Rollback ante fallas en el turno:** Si una solicitud al LLM excede el tiempo de espera o falla a mitad de turno, ChatFlow revierte automáticamente el historial de conversación al último turno consistente en memoria y SQLite (nota: revierte el historial conversacional; no deshace efectos secundarios externos de tools ya ejecutadas), garantizando un contexto limpio sin turnos huérfanos. Consulta [Idempotencia de tools y efectos secundarios](#idempotencia-de-tools-y-efectos-secundarios) para diseñar tools seguras ante reintentos.
  * Con `SQLiteSessionStore`, el rollback restaura el historial, el agente activo y la metadata con los que empezó el turno, incluidos los mensajes que la ventana deslizante podó durante el turno. Si algo más modificó la sesión durante el turno (otro contexto que cambió su metadata o su agente, un reset, un delete o un escritor fuera del alcance indicado arriba), solo se revierten los cambios del turno fallido, se conservan los mensajes, el agente y la metadata de los otros escritores, y se registra una advertencia.

### Registro por turno y uso de tokens

`Runner` registra cada turno en el logger estándar `chatflow_agent.runner`, sin dependencias adicionales. Cada turno recibe un `turn_id` UUIDv4 en cuanto obtiene el candado de la sesión, así que el tiempo de espera en la cola no forma parte del turno. Cada registro lleva `event`, `turn_id`, `session_id` y `agent_name` como atributos del `LogRecord`, además de los campos siguientes:

| Evento | Nivel | Campos adicionales |
| :--- | :--- | :--- |
| `turn.start` | `INFO` | Ninguno |
| `turn.end` | `INFO` si termina bien, `WARNING` por timeout o cancelación, `ERROR` por error | `outcome`, `duration_ms` y `error_type` cuando el turno falló |
| `turn.handoff` | `INFO` | `target_agent_name` |
| `turn.llm_call` | `DEBUG` | `provider` y `model` cuando se conocen, y los tokens que informó el proveedor |
| `turn.tool_call` | `DEBUG` | `tool_name` |
| `turn.tool_validation_error` | `WARNING` | `tool_name`, `error_type` |
| `turn.tool_error` | `ERROR` | `trace_id` (el mismo UUID que `turn_id`), `tool_name`, `error_type` y `original_error_type` cuando existe |
| `turn.rollback_error` | `ERROR` | `error_type` |

```python
import logging

logging.basicConfig(format="%(levelname)s %(name)s %(message)s")
logging.getLogger("chatflow_agent.runner").setLevel(logging.INFO)  # DEBUG agrega las llamadas al LLM y a tools
```

Estos registros nunca incluyen mensajes del usuario, respuestas del modelo, argumentos de tools, claves de API, mensajes de excepción crudos ni tracebacks. Los IDs de sesión con forma de número de teléfono (de 7 a 15 dígitos, con un `+` inicial opcional) se enmascaran, por ejemplo `5491***432`; los demás IDs de sesión se registran tal cual. `turn_id` no se devuelve en `AgentResponse` ni se guarda en la sesión.

El mismo enmascarado se aplica a las advertencias de `SQLiteSessionStore`. `WhatsAppChannel` registra el error de un turno en segundo plano con su clase y su traceback, causas encadenadas incluidas, con el número del remitente enmascarado. Los errores que llegan a tu código, como `SessionDeletedError`, conservan el ID de sesión completo en su mensaje.

**Uso de tokens:** `EngineTurnResult.usage` es un `TurnUsage` (exportado desde `chatflow_agent`) con `input_tokens`, `output_tokens`, `total_tokens`, `reasoning_tokens` y `raw` (una copia de solo lectura del uso que informó el proveedor), o `None` cuando el proveedor no informa nada. Un campo que el proveedor omite, o informa con un valor inválido, queda en `None`: no se estima ni se suma nada. Por ejemplo, `AnthropicEngine` deja `total_tokens` y `reasoning_tokens` en `None`. `AgentResponse` y el historial guardado no incluyen el uso. Léelo desde `turn.llm_call` en nivel `DEBUG`, o desde `EngineTurnResult.usage` en una subclase de `BaseEngine` que envuelva otro motor.

Más detalle: [Solución de problemas: observabilidad por turno](docs/es/TROUBLESHOOTING.md#observabilidad-por-turno-turn_id) y [ARCHITECTURE, sección 4.2](docs/es/ARCHITECTURE.md#42-orquestación-concurrencia-y-ciclo-de-vida-del-turno-corerunnerpy).

---

## Idempotencia de tools y efectos secundarios

Las tools que interactúan con sistemas externos (procesan pagos, crean registros en base de datos, envían emails o mensajes, llaman a APIs externas, crean recursos remotos o disparan operaciones de negocio persistentes) pueden ejecutarse nuevamente después de un turno fallido o de un reintento del usuario. Esta sección explica cómo diseñarlas para que una llamada repetida no repita el efecto real.

### Rollback conversacional vs. efectos externos

Cuando un turno falla, ChatFlow restaura lo siguiente al último turno consistente, en memoria y en SQLite:

* el historial de la sesión;
* el agente activo;
* los metadatos de la sesión.

Esto **no** deshace operaciones realizadas fuera de `chatflow-agent`. Una tool puede ejecutarse con éxito y producir un efecto secundario externo, y el mismo turno puede fallar después por un error del proveedor o de red. Como el historial se revierte, el reintento ya no contiene evidencia de que la tool se ejecutó, por lo que la misma operación de negocio puede solicitarse otra vez.

Este es un comportamiento esperado en sistemas distribuidos. Se resuelve con un diseño idempotente de las tools, no con deduplicación automática en el `Runner`.

### Diseño de tools idempotentes

Identifica cada operación de negocio con un identificador de negocio estable, como:

```text
order_id
payment_id
request_id
operation_id
```

Úsalo para construir una clave de idempotencia (un ID de operación de negocio) que se mantenga igual entre reintentos:

```python
operation_id = f"refund:{order_id}"
```

Una clave de idempotencia identifica una operación de negocio. Reutilízala para los reintentos de esa misma operación, con los mismos parámetros semánticos (por ejemplo, el mismo pedido y el mismo monto); una operación distinta necesita una clave distinta.

> Una tool solo recibe los argumentos que entrega el modelo, por lo que no dejes que el modelo genere la clave. Usa un identificador que ya exista en tu sistema.

### Diseño de tools seguras ante reintentos

Reserva la clave de forma atómica, ejecuta el efecto secundario y luego registra el resultado. `payment_gateway` es un marcador de posición para tu sistema externo.

```python
import json
import sqlite3

DB_PATH = "operations.db"

with sqlite3.connect(DB_PATH) as conn:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS operations (
            operation_id TEXT PRIMARY KEY,
            status       TEXT NOT NULL,   -- 'pending' | 'done'
            result       TEXT
        )
        """
    )


@agente_facturacion.tool
def create_refund(order_id: str, amount: float) -> dict:
    """Reembolsa un pedido. Es seguro llamarla más de una vez para el mismo pedido."""
    operation_id = f"refund:{order_id}"

    with sqlite3.connect(DB_PATH) as conn:
        try:
            # 1. Reservar la clave de forma atómica.
            conn.execute(
                "INSERT INTO operations (operation_id, status) VALUES (?, 'pending')",
                (operation_id,),
            )
        except sqlite3.IntegrityError:
            # Ya existe: devolver el resultado guardado en vez de repetir el efecto.
            status, result = conn.execute(
                "SELECT status, result FROM operations WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
            if status == "done":
                return {**json.loads(result), "already_processed": True}
            return {"status": "in_progress", "operation_id": operation_id}

    # 2. Ejecutar el efecto secundario, enviando la clave al sistema externo.
    result = payment_gateway.refund(
        order_id=order_id, amount=amount, idempotency_key=operation_id
    )

    # 3. Registrar el resultado.
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE operations SET status = 'done', result = ? WHERE operation_id = ?",
            (json.dumps(result), operation_id),
        )
    return result
```

* Devuelve el resultado guardado cuando la operación ya se ejecutó, para que el modelo responda de forma consistente en lugar de repetir la acción.
* Envía la clave al sistema externo cuando lo soporte.
* **Este ejemplo no recupera operaciones pendientes.** Una fila `pending` significa que la operación sigue en ejecución o que la ejecución se interrumpió antes de completarse, y el ejemplo no puede distinguir entre ambos casos. Llamar de nuevo a la tool no reintenta una operación pendiente; solo devuelve `in_progress`. Tu aplicación debe reconciliar o reintentar las operaciones pendientes de forma deliberada, usando la misma clave de idempotencia.

### Protección contra repeticiones (Replay)

Una tool puede llamarse otra vez porque un turno se reintenta después de un rollback, el usuario reenvía un mensaje o un canal entrega nuevamente un webhook. Las tools idempotentes hacen seguros todos estos casos: la segunda llamada encuentra la clave registrada y devuelve el resultado guardado.

### Seguimiento de transacciones externas

Registra lo que hizo cada tool fuera del historial de la conversación (la tabla `operations` de arriba es un ejemplo mínimo): la clave de idempotencia, el ID del sistema externo (ID de pago, de mensaje o del recurso remoto), el estado y el resultado devuelto al modelo. Un rollback del historial no afecta este registro.

### Patrones recomendados

| Tipo de tool | Enfoque recomendado |
| --- | --- |
| **Pagos** | Clave basada en `payment_id` u `order_id` más la operación; enviar la clave al proveedor de pagos. |
| **Registros en base de datos** | Restricciones `UNIQUE` o upserts (`INSERT ... ON CONFLICT`) sobre una clave de negocio. |
| **Emails / mensajes** | Reservar una entrega pendiente por `(destinatario, tipo_de_mensaje, id_de_negocio)`, enviarla y luego confirmar el resultado (ver la nota siguiente). |
| **Llamadas a APIs externas** | Enviar la clave de idempotencia del proveedor si existe; si no, consultar el estado previo primero. |
| **Recursos remotos** | Usar nombres o etiquetas deterministas derivados de un ID de negocio y buscarlos antes de crear. |
| **Operaciones de negocio persistentes** | Asignar un `operation_id` por acción de negocio y registrarlo antes de ejecutar. |

**Emails y mensajes.** Trata la entrega como tres pasos separados: reservar una entrega pendiente, enviar el mensaje y luego confirmar el resultado. Registrar una marca de "enviado" *antes* de enviar puede hacer que se pierda un mensaje si el proceso se detiene antes de la entrega. Si la entrega tiene éxito pero falla el registro del resultado, una marca local por sí sola no puede garantizar a la vez que no haya duplicados y que la entrega ocurra; eso requiere un proveedor externo que soporte idempotencia o reconciliación.

---

## Canales disponibles

### Canal de WhatsApp (Meta Cloud API)

Ejecuta un servidor de webhook compatible con la API oficial de WhatsApp Business en Meta Cloud (requiere `pip install "chatflow-agent[whatsapp]"`):

```python
from chatflow_agent import Agent, Runner, WhatsAppChannel

agente_ventas = Agent(name="ConciergeWhatsApp", instructions="Atiende consultas comerciales.")
runner = Runner(starting_agent=agente_ventas)

canal_whatsapp = WhatsAppChannel(
    verify_token="tu_token_verificacion_meta",  # Configurado en tu app de Meta Developers
    access_token="EAA...",                      # Token permanente de System User en Meta
    app_secret="a1b2c3d4...",                   # Meta App Secret (obligatorio con verify_signature=True)
    phone_number_id="109876543210987",          # WhatsApp Phone Number ID del panel de Meta
    fallback_message="Disculpa, estamos experimentando una demora temporal. Por favor intenta en unos momentos.",
    unsupported_media_message="Por el momento solo puedo procesar mensajes de texto.",
    llm_timeout_seconds=120.0,
    queue_timeout_seconds=120.0,
)

canal_whatsapp.attach(runner)

if __name__ == "__main__":
    # Expone GET /webhook (verificación), POST /webhook (mensajes) y GET /health
    canal_whatsapp.run(host="0.0.0.0", port=8000)
```

* **Verificación HMAC fail-closed (`verify_signature=True` por defecto):** Valida `X-Hub-Signature-256` usando `app_secret` en cada solicitud `POST /webhook` antes de procesar el JSON.
* **Protección de payloads:** Aplica `max_body_size` (1 MB por defecto, respondiendo HTTP 413 si se excede o HTTP 411 si falta `Content-Length`) y devuelve HTTP 400 ante JSON malformado o cuya raíz no sea un objeto.
* **Versión de la Graph API (`api_version="v26.0"` por defecto):** Las respuestas salientes se envían a `https://graph.facebook.com/{api_version}/{phone_number_id}/messages`. Meta retira cada versión de la Graph API según un calendario fijo, y las llamadas hechas con una versión vencida se atienden con la versión más antigua que siga disponible, lo que puede cambiar el comportamiento sin ningún error. Fija la versión que probaste, por ejemplo `WhatsAppChannel(..., api_version="v27.0")`, y revisa el [calendario de versiones de Meta](https://developers.facebook.com/docs/graph-api/changelog/versions) antes de que venza. El valor por defecto pasó de `v21.0` (vence el 21 de enero de 2027) a `v26.0` en 0.5.1 ([#297](https://github.com/GustavoBaranda/chatflow-agent/issues/297)).
* **Un número de empresa por canal:** Cuando `phone_number_id` está configurado y un cambio del webhook indica otro distinto en `metadata.phone_number_id`, sus mensajes se ignoran con una advertencia y no se registran como procesados ([#370](https://github.com/GustavoBaranda/chatflow-agent/issues/370)). Para atender varios números, usa un canal, un `Runner` y un almacén de sesión por número, y entrega los eventos de cada número a su propio canal, por ejemplo con una [URL de callback por número](https://developers.facebook.com/documentation/business-messaging/whatsapp/webhooks/override/).
* **Fragmentación automática y reintentos de salida:** Las respuestas que superan los 4.096 caracteres se dividen automáticamente mediante `split_message()`, y los errores transitorios de red o cuota al enviar mensajes se reintentan con backoff exponencial (`max_outbound_retries=3`).

> **¿Probando localmente?** Usa un túnel como [ngrok](https://ngrok.com) (`ngrok http 8000`) o Cloudflare Tunnels para brindarle a Meta una URL pública HTTPS (`https://tu-dominio.ngrok-free.app/webhook`).

> [!NOTE]
> **Documentación interactiva en desarrollo:** Por motivos de seguridad, la documentación interactiva de FastAPI (`/docs`, `/redoc` y `/openapi.json`) está deshabilitada por defecto en producción. Para habilitar Swagger UI y los esquemas OpenAPI durante el desarrollo local o debugging, pasa `enable_docs=True` al instanciar `WhatsAppChannel`:
> ```python
> canal_whatsapp = WhatsAppChannel(
>     ...,
>     enable_docs=True,  # Habilita /docs, /redoc y /openapi.json para desarrollo local
> )
> ```

> [!TIP]
> **Rate Limiting y Reverse Proxy en Producción:** Para proteger los endpoints `/webhook` y `/health` contra ataques de inundación, denegación de servicio (DoS) y agotamiento de CPU por peticiones no autenticadas sin riesgo de descartar ráfagas legítimas de webhooks de Meta a nivel aplicación, ubica siempre Uvicorn detrás de un reverse proxy en producción (como Nginx con `limit_req_zone` o Cloudflare Rate Limiting):
> ```nginx
> limit_req_zone $binary_remote_addr zone=whatsapp_limit:10m rate=10r/s;
> location /webhook {
>     limit_req zone=whatsapp_limit burst=20 nodelay;
>     proxy_pass http://127.0.0.1:8000;
>     proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
> }
> ```

### Canal de Telegram

Conecta tu enjambre de agentes a Telegram con polling asíncrono, indicadores de escritura, fragmentación automática de mensajes a 4.096 caracteres y soporte nativo de los comandos `/start` y `/reset` (requiere `pip install "chatflow-agent[telegram]"`):

```python
from chatflow_agent import Agent, Runner, TelegramChannel

agente_bot = Agent(name="TelegramBot", instructions="Asistes a los usuarios en Telegram.")
runner = Runner(starting_agent=agente_bot)

canal_telegram = TelegramChannel(
    token="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11",  # Token provisto por @BotFather
    fallback_message="Disculpa, ocurrió un inconveniente temporal. Por favor reintenta en breve.",
    start_message="Bienvenido al bot. ¿En qué podemos ayudarte hoy?",
    unsupported_media_message="Por favor, envía un mensaje de texto.",
    concurrent_updates=True,  # Opcional (False por defecto): procesa distintos chats en paralelo
    max_retry_after_seconds=60.0,  # Opcional (60.0 por defecto): aborta esperas RetryAfter que superen este límite
    turn_timeout=30.0,  # Opcional (None por defecto): acota cada turno; recomendado en producción
)

canal_telegram.attach(runner)

if __name__ == "__main__":
    # Ejecuta polling asíncrono; en chats grupales, /reset está restringido a administradores del grupo
    canal_telegram.run()
```

Cuando recibe notas de voz, fotos, stickers, documentos u otros adjuntos, el bot responde con `unsupported_media_message` sin iniciar un turno. El agente no recibe el texto que acompaña al adjunto. Usa este parámetro por palabra clave para personalizar la respuesta. Usa `unsupported_media_message=None` para omitir el manejador de adjuntos integrado y registrar el tuyo. `/start` y `/reset` mantienen su comportamiento habitual.

> [!NOTE]
> **Límite de espera `RetryAfter` en Telegram (`max_retry_after_seconds`):** `max_retry_after_seconds` es una opción solo por palabra clave (`60.0` segundos por defecto) que limita **cada evento `RetryAfter` individual** — no es un timeout global del turno ni del envío. Cada fragmento de respuesta admite hasta 3 reintentos, por lo que con el valor por defecto de `60.0` un mismo fragmento puede acumular hasta 180 segundos de `sleep` (sin incluir los tiempos de las solicitudes HTTP), y una respuesta con varios fragmentos puede acumular esperas adicionales entre fragmentos. Si Telegram solicita una espera superior a `max_retry_after_seconds`, el envío se aborta de inmediato sin dormir ni reintentar, sin duplicar fragmentos ya entregados y sin agregar `fallback_message` tras una entrega parcial. El valor `max_retry_after_seconds=0.0` permite retrasos de cero segundos pero rechaza cualquier espera positiva. Respecto a prereleases anteriores de `0.4.0`, las demoras superiores a 60 segundos ahora se abortan en lugar de esperar la duración completa, salvo que aumentes `max_retry_after_seconds`.

> **Errores al entregar la respuesta en Telegram:** cuando el turno terminó bien pero falla el envío de un fragmento de la respuesta, la clase del error decide qué pasa. `TimedOut` y cualquier otro `NetworkError` dejan la entrega en duda (el fragmento pudo haber llegado al chat), así que no se envía `fallback_message` y el fragmento no se reintenta. `BadRequest` es un rechazo claro: se envía `fallback_message` si todavía no se entregó ningún fragmento. `Forbidden` suele indicar que el usuario bloqueó al bot, así que solo se registra. `RetryAfter` sigue el límite anterior, y cualquier otro error envía `fallback_message` si todavía no se entregó ningún fragmento. Los logs nombran solo la clase del error. Un turno que falla o vence su tiempo sigue enviando `fallback_message`.
>
> **Logging HTTP con `TelegramChannel`:** la Bot API de Telegram incluye el token del bot en la ruta de cada URL, y `python-telegram-bot` utiliza `httpx` internamente. Si tu aplicación habilita logging en nivel `INFO` o `DEBUG` (por ejemplo `logging.basicConfig(level=logging.INFO)`), configura `logging.getLogger("httpx").setLevel(logging.WARNING)` y `logging.getLogger("httpcore").setLevel(logging.WARNING)` para evitar registrar URLs de solicitud y trazas HTTP de bajo nivel. Consulta [SECURITY.md](SECURITY.md#seguridad-operativa-registro-de-dependencias-http) y la [Guía de Solución de Problemas](docs/es/TROUBLESHOOTING.md#logs-de-dependencias-http-httpx-y-httpcore).

### Terminal interactiva (CLI)

Prueba y depura enjambres multi-agente directamente en tu terminal:

```python
from chatflow_agent import Agent, CLIChannel, Runner

agente_terminal = Agent(name="AsistenteCLI", instructions="Responde de manera concisa y técnica.")
runner = Runner(starting_agent=agente_terminal)

canal_cli = CLIChannel(session_id="prueba_desarrollo")
canal_cli.attach(runner)

if __name__ == "__main__":
    # Soporta /reset para limpiar la memoria de la sesión, y 'exit' / 'quit' / 'salir' o Ctrl+C para salir
    canal_cli.run()
```

---

## Probar tus agentes

[`chatflow_agent.testing.ScriptedEngine`](src/chatflow_agent/testing.py) reproduce un guion fijo de turnos del modelo ([#274](https://github.com/GustavoBaranda/chatflow-agent/issues/274)). Tus tests ejecutan el `Runner`, las tools, los handoffs y los almacenes de sesión reales sin llamar a un proveedor ni necesitar una API key. No necesita nada más que la instalación base y no importa ningún framework de tests.

```python
import pytest

from chatflow_agent import Agent, Runner
from chatflow_agent.testing import ScriptedEngine, call_tool, handoff_to, reply


@pytest.mark.asyncio
async def test_refund_goes_to_billing() -> None:
    billing = Agent(name="Billing", instructions="Gestiona reembolsos.")
    triage = Agent(name="Triage", instructions="Deriva usuarios.", handoffs=[billing])

    @billing.tool
    def issue_refund(order_id: str) -> str:
        return f"Reembolso emitido para {order_id}."

    engine = ScriptedEngine([
        handoff_to("Billing"),
        call_tool("issue_refund", order_id="A-17"),
        reply("Tu reembolso está en camino."),
    ]).attach(triage, billing)

    runner = Runner(starting_agent=triage)
    response = await runner.run_async("user-1", "Quiero un reembolso del pedido A-17.")

    assert response.active_agent_name == "Billing"
    assert response.tool_calls_executed == ["transfer_to_billing", "issue_refund"]
    assert response.content == "Tu reembolso está en camino."
    assert engine.remaining == 0
```

* **Pasos:** `reply(text)` responde; `call_tool(name, **args)` llama a una tool; `call_tools(call_tool(...), handoff_to(...))` pide varias llamadas en un mismo turno del modelo; `handoff_to(agent_name, reason=None)` llama a la tool de handoff del agente actual, cuyo nombre se resuelve cuando se ejecuta el paso; `fail(exc)` lanza `exc` desde el motor, por ejemplo `ProviderError`; un callable `(agent, history) -> EngineTurnResult` ejecuta tu propia lógica.
* **Asígnalo a los agentes.** `engine.attach(*agents)` asigna el motor a cada agente. Un motor asignado a un agente tiene prioridad sobre su `provider` y su `base_url`, y sobre `Runner(engine=...)`, así que ninguna solicitud llega a un proveedor. Pasar el motor solo a `Runner(engine=...)` no alcanza cuando un agente define `provider` o `base_url`.
* **Aserciones:** `engine.calls` registra el nombre del agente de cada llamada y una copia del historial que recibió. `engine.remaining` cuenta los pasos sin usar. Una llamada después del último paso lanza `ScriptExhaustedError`, que es un `AssertionError`, y el turno se revierte.
* **Tools reales.** Las llamadas del guion ejecutan tus tools, incluida la validación de argumentos. Sus efectos secundarios son reales, así que reemplaza los servicios externos dentro de la propia tool.
* **Orden.** Los pasos se consumen en orden de llamada entre todos los agentes y sesiones que comparten el motor. Para turnos concurrentes de sesiones distintas, usa un motor por sesión.

---

## Ejemplos de uso

En el directorio [`examples/`](examples/) encontrarás scripts de referencia listos para ejecutar:

* **[`examples/whatsapp_persistent_bot.py`](examples/whatsapp_persistent_bot.py):** Bot de WhatsApp Business (Meta Cloud API) con persistencia SQLite, candados de concurrencia por sesión y jerarquía de 3 agentes con handoffs.
* **[`examples/whatsapp_service.py`](examples/whatsapp_service.py):** Servicio base de webhook para WhatsApp Business Cloud API con herramientas personalizadas y handoffs a especialistas.
* **[`examples/telegram_persistent_bot.py`](examples/telegram_persistent_bot.py):** Bot de Telegram con persistencia de estado en SQLite entre reinicios de polling.
* **[`examples/telegram_triage.py`](examples/telegram_triage.py):** Bot multi-agente de clasificación (triage) para Telegram con herramientas de seguimiento de pedidos y soporte técnico.
* **[`examples/webhook_api_service.py`](examples/webhook_api_service.py):** Aplicación de ejemplo personalizada construida con Starlette que expone `/api/chat`, `/api/sessions/{session_id}` y `/health` con persistencia SQLite; no es un canal de webhook integrado (demo local, sin autenticación; no lista para producción).
* **[`examples/local_gemma_cli.py`](examples/local_gemma_cli.py):** Asistente de terminal 100% offline e impulsado por Google Gemma 2 vía Ollama con sesiones persistentes en SQLite.
* **[`examples/multi_provider_swarm.py`](examples/multi_provider_swarm.py):** Enjambre multi-proveedor que conecta Gemini, Gemma local, Grok y Claude en un grafo de handoffs y ejecuta una conversación demo corta con credenciales.
* **[`examples/cli_multiagent.py`](examples/cli_multiagent.py):** Enjambre interactivo en consola que demuestra handoffs autónomos entre recepción, soporte técnico y facturación.

---

## Documentación técnica

* **[Guía de Arquitectura](docs/es/ARCHITECTURE.md):** Explicación detallada del bucle de ejecución interno, esquemas de mensajes, adaptadores de motores y persistencia de sesiones. [Alcance y límites](docs/es/ARCHITECTURE.md#alcance-y-límites) enuncia las garantías actuales.
* **[Guía de Migración (0.4.x → 0.5.x)](docs/es/MIGRATION_0.5.md):** Cambios incompatibles de `0.5.0` y cómo actualizar tu código. Los cambios posteriores de `0.5.x` están en el registro de cambios.
* **[Guía de migración anterior (0.3.4 → 0.4.0)](docs/es/MIGRATION_0.4.md):** Solo si actualizas desde `0.3.x`.
* **[Solución de Problemas](docs/es/TROUBLESHOOTING.md):** Errores frecuentes y cómo resolverlos (API keys, actualizaciones desde versiones anteriores, extras opcionales, firmas de WhatsApp, timeouts, bloqueos de SQLite).
* **[Changelog](CHANGELOG.md):** Historial de versiones, nuevas funcionalidades, avisos de seguridad y cambios incompatibles (breaking changes).
* **[Política de Seguridad](SECURITY.md):** Versiones soportadas e instrucciones para reportar vulnerabilidades.
* **[Código de Conducta](CODE_OF_CONDUCT.md):** Estándares de convivencia de la comunidad.
* **[English Documentation](README.md):** Documentación completa en inglés (`README.md`).

---

<a id="contribuciones"></a>
## 🤝 Contribuciones

¡Las contribuciones son bienvenidas! Ya sea que quieras corregir un error, mejorar la documentación, agregar pruebas o proponer nuevos conectores de canales, tu ayuda es valorada.

Si quieres ayudar a mejorar `chatflow-agent`, puedes revisar los Issues abiertos:

* 🟢 **[Good First Issues](https://github.com/GustavoBaranda/chatflow-agent/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)** — Tareas bien delimitadas, ideales para realizar una primera contribución.
* 🟡 **[Help Wanted](https://github.com/GustavoBaranda/chatflow-agent/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)** — Tareas intermedias o avanzadas que buscan colaboradores.
* 📋 **[Todos los Issues abiertos](https://github.com/GustavoBaranda/chatflow-agent/issues)** — Consulta errores, mejoras y oportunidades de contribución disponibles.

¿Tienes una pregunta, una idea o un proyecto para mostrar? Usa [Q&A](https://github.com/GustavoBaranda/chatflow-agent/discussions/categories/q-a), [Ideas](https://github.com/GustavoBaranda/chatflow-agent/discussions/categories/ideas) o [Show and tell](https://github.com/GustavoBaranda/chatflow-agent/discussions/categories/show-and-tell) en GitHub Discussions.

Por favor, revisa nuestra **[Guía de contribución](CONTRIBUTING.md)** antes de enviar un Pull Request. Allí se encuentran las instrucciones de configuración del entorno, estilo de código (`ruff`, `mypy --strict`) y requisitos de pruebas (`pytest`).

---

<a id="apoyo-al-proyecto"></a>
## 💖 Apoyo al proyecto

Si encuentras útil `chatflow-agent` para tus proyectos u organización, considera apoyar su desarrollo continuo de código abierto a través de **[GitHub Sponsors](https://github.com/sponsors/GustavoBaranda)**.

El patrocinio ayuda al mantenimiento del proyecto, la mejora de la documentación, la ampliación de la cobertura de pruebas, el fortalecimiento de la confiabilidad en los canales de mensajería y la continuidad en el desarrollo de nuevas capacidades.

El patrocinio es completamente voluntario y no condiciona ni limita el acceso a ninguna funcionalidad, versión o documentación del proyecto de código abierto.

---

## Licencia

Distribuido bajo la **[Licencia MIT](LICENSE)**.

Creado y mantenido por **[Gustavo Baranda](https://github.com/GustavoBaranda)**, con contribuciones de la [comunidad](#nuestros-colaboradores).

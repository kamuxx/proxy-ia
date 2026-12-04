# Local AI Assistant Router

Proxy local compatible con OpenAI para usar **NVIDIA, DeepSeek y Google Gemini** desde el mismo endpoint. Permite elegir un proveedor manualmente o usar `auto`, que mantiene la afinidad con el último proveedor que funcionó para favorecer la reutilización de su caché.

El router **no guarda la conversación**. El cliente debe seguir enviando el historial en `messages`, como exige la API de chat de OpenAI.

## Requisitos

- Windows, Linux o macOS.
- Python 3.11 o posterior. El arranque también está verificado con Python 3.14 en Windows.
- Una o más claves de API de los proveedores que quieras utilizar.

## Instalación

Desde la carpeta del proyecto:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn httpx
Copy-Item .env.example .env
```

Abre `.env` y completa solamente las claves de los proveedores que vas a usar. No compartas ese archivo ni pegues las claves en pruebas, logs o documentación.

```dotenv
NVIDIA_API_KEY=tu_clave
DEEPSEEK_API_KEY=
GOOGLE_API_KEY=
```

Un proveedor sin clave queda desactivado. Los demás pueden seguir funcionando.

## Arranque y cierre

```powershell
.\.venv\Scripts\python.exe .\nvidia_proxy.py
```

Por defecto escucha en `http://127.0.0.1:4100`. La dirección se cambia con `PROXY_HOST` y `PROXY_PORT` en `.env`.

Para detenerlo, usa `CTRL+C` en la misma terminal y espera a que termine el cierre. Esto evita dejar procesos huérfanos ocupando el puerto.

Comprueba el estado sin consumir tokens:

```powershell
Invoke-RestMethod http://127.0.0.1:4100/health
Invoke-RestMethod http://127.0.0.1:4100/metrics
```

## Elegir el modelo

El valor de `model` decide la ruta:

| Valor de `model` | Comportamiento |
|---|---|
| `auto` | Usa la ruta recordada o el primer proveedor configurado en `ROUTER_PROVIDERS`. Puede hacer failover antes del primer byte. |
| `nvidia/moonshotai/kimi-k3.1-pro` | Fuerza NVIDIA con el modelo indicado después de `nvidia/`. |
| `deepseek/deepseek-flash` | Fuerza DeepSeek con su modelo upstream. |
| `google/gemini-3.8-flash` | Fuerza Google con Gemini 3.8 Flash. |
| `google/gemini-4-hydrogen` | Fuerza Google con Gemini 4 Hydrogen. |
| `moonshotai/kimi-k3.1-pro` | **Sin prefijo de proveedor se trata como `auto`**: se elige proveedor y modelo según `ROUTER_PROVIDERS` y el nombre pedido se sustituye. |
| `` (vacío u omitido) | Igual que `auto`. |

Un modelo con prefijo de proveedor (`nvidia/`, `deepseek/`, `google/`) es una **elección explícita** y **nunca cambia de proveedor**. Los IDs disponibles dependen de tu cuenta y deben comprobarse con el proveedor; el router no los sustituye silenciosamente.

> Si tu cliente no puede enviar prefijos —por ejemplo una entrada de `chatLanguageModels.json` en VS Code— usa `"id": "auto"` para que el router reparta, o registra una entrada por proveedor con el prefijo incluido en el `id`.

### `ROUTER_POLICY=balanced`

`auto-cache` reutiliza el proveedor que ya respondió a esa sesión. `balanced`
añade reparto por peso para **sesiones nuevas**, sin romper el KV cache:

- Cada sesión queda fijada a un proveedor desde su primer turno y **nunca migra**.
- La ruta se identifica con la cabecera `X-Session-ID`. Sin esa cabecera la
  petición se trata como una sesión nueva (por eso el reparto avanza).
- Los pesos salen de `ROUTER_WEIGHTS=nvidia=4,deepseek=4,google=2`; sin la
  variable el reparto es uniforme entre los proveedores configurados.
- Un proveedor sin API key no entra nunca en el ciclo.

### Petición de ejemplo

Este ejemplo no usa streaming y envía un identificador de sesión estable:

```powershell
$headers = @{ "X-Session-ID" = "mi-conversacion-001" }
$body = @{
    model = "auto"
    messages = @(
        @{ role = "system"; content = "Responde en español." },
        @{ role = "user"; content = "Explica qué es una API en una frase." }
    )
    stream = $false
} | ConvertTo-Json -Depth 10

Invoke-RestMethod `
    -Uri http://127.0.0.1:4100/v1/chat/completions `
    -Method Post `
    -Headers $headers `
    -ContentType "application/json" `
    -Body $body
```

Para continuar la conversación, el cliente debe incorporar la respuesta del asistente y el siguiente mensaje a `messages`, y volver a enviar el historial con el mismo `X-Session-ID`.

## Contexto, afinidad y caché

Son tres conceptos distintos:

1. **Historial (`messages`)**: es la fuente de verdad. Se reenvía al proveedor en cada intento.
2. **Afinidad del router**: memoria volátil LRU/TTL que recuerda qué proveedor y modelo funcionaron. No contiene la conversación.
3. **KV/prompt cache**: pertenece al proveedor y al modelo. No se puede transferir a otro proveedor.

La afinidad se identifica **solo** por la cabecera `X-Session-ID`. Sin esa cabecera no hay afinidad: cada request vuelve a empezar por el primer proveedor configurado en `ROUTER_PROVIDERS`. La huella SHA-256 del prefijo estable ya no se usa como clave, porque en el primer turno el prefijo está vacío y todas las conversaciones nuevas colisionaban entre sí, y en los turnos siguientes cambia en cada mensaje, así que nunca acertaba dos veces. El contenido del historial no se escribe en los logs.

Si la afinidad caduca, se reinicia el proceso o cambia el contexto estable, el router puede elegir otra ruta. **El historial no se pierde**, pero el nuevo proveedor empieza con caché en frío. Mantener el proveedor evita alternar ese costo en cada turno.

La afinidad se configura con:

```dotenv
ROUTER_AFFINITY_TTL_SECONDS=1800
ROUTER_AFFINITY_ENTRIES=1024
```

## Reintentos y failover

- `429`, `503` y, donde esté configurado, `529` se tratan como errores transitorios.
- Cada proveedor tiene reintentos acotados y espera con jitter.
- En `auto`, `ROUTER_MAX_TOTAL_ATTEMPTS` limita el presupuesto compartido entre reintentos y proveedores.
- El failover ocurre únicamente **antes** de entregar el primer byte al cliente.
- Si un stream ya empezó y se interrumpe, no se cambia de proveedor ni se concatenan respuestas.
- Los errores de configuración y los modelos no disponibles se reportan; no se ocultan cambiando el modelo.

## Logs

Los logs propios reutilizan el formato y los colores de Uvicorn: INFO en verde, WARNING en amarillo y ERROR en rojo. Los colores se activan en una terminal interactiva y se omiten al redirigir la salida a algo que no sea una terminal.

Antes de cada llamada upstream se registra el modelo real, el intento y si usa streaming:

```text
[NVIDIA] modelo=moonshotai/kimi-k3.1-pro intento=1/3 stream=False
[DEEPSEEK] modelo=deepseek-flash intento=2/3 stream=True
```

Los logs no incluyen claves ni cuerpos de peticiones.

## Métricas

`GET /metrics` devuelve contadores en memoria, agrupados por proveedor:

- `attempts`, `successes` y `failures`: llamadas y resultados.
- `streams` y `stream_errors`: streams entregados e interrumpidos.
- `failovers`: cambios de proveedor realizados por `auto` antes del primer byte.
- `tokens`: tokens de entrada, salida y caché informados por el proveedor.

Un valor `null` significa **“no informado”**; no equivale a cero. Las métricas se reinician al reiniciar el proceso y no contienen prompts, respuestas, claves ni cuerpos de error.

## Agregar un proveedor

El endpoint no debe acumular condicionales particulares de cada proveedor. La diferencia se encapsula en un adaptador (patrón Strategy).

1. **Escribe primero pruebas offline** en `test/test_phaseN_router.py`: selección, clave ausente, headers, copia del payload, errores transitorios, JSON y SSE. Usa `httpx.MockTransport`; no hagas llamadas reales.
2. **Crea el adaptador** en `ai_router/providers/<proveedor>.py`. Si la API es compatible con OpenAI, hereda de `OpenAICompatibleAdapter`; si no, implementa el contrato de `ProviderAdapter`.
3. **Sobrescribe solo las diferencias reales**: `prepare_payload`, `build_headers`, `create_stream_capture` o `extract_usage`.
4. **Añade su configuración tipada** en `ai_router/types.py` y carga sus variables en `ai_router/config.py`. Incluye el nombre permitido en la validación de `ROUTER_PROVIDERS`.
5. **Regístralo** en `ai_router/providers/registry.py`: importa el adaptador, agrega su factoría en `build_provider_registry`, su configuración y su prefijo en `DIRECT_PROVIDERS`.
6. **Actualiza `/health`** en `ai_router/app.py` para incluir el nuevo nombre en el estado de proveedores. La selección y el failover ya usan el registro; no agregues reglas del proveedor al endpoint de chat.
7. **Documenta las variables** en `.env.example` y añade ejemplos de modelo a esta guía.
8. **Ejecuta todas las pruebas** y solicita autorización antes de un smoke test real, porque puede generar costos.

No pongas la clave en el código. `ProviderConfig.api_key` ya se excluye de su representación para reducir exposiciones accidentales.

## Pruebas offline

Desde la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\test -p 'test_phase*_router.py' -v
.\.venv\Scripts\python.exe .\test\test_nvidia_proxy.py
.\.venv\Scripts\python.exe -m compileall -q .\ai_router .\nvidia_proxy.py
```

Las pruebas del router usan transporte simulado y no consumen APIs. Los smoke tests contra proveedores reales requieren autorización separada.

## Problemas frecuentes

### `WinError 10048`: el puerto ya está en uso

Primero identifica qué proceso escucha en el puerto:

```powershell
Get-NetTCPConnection -LocalPort 4100 -State Listen |
    Select-Object LocalAddress, LocalPort, OwningProcess
Get-Process -Id <PID>
```

Si el proceso es una instancia anterior de este router, detén ese PID concreto:

```powershell
Stop-Process -Id <PID>
```

También puedes cambiar `PROXY_PORT` en `.env`. No detengas un proceso que no hayas identificado.

### Un proveedor devuelve `configuration_error`

Revisa que su clave exista en `.env`, reinicia el router y comprueba `/health`. Una selección explícita de un proveedor sin clave no hace failover.

### Un modelo explícito devuelve “model not found”

Comprueba el ID exacto y su disponibilidad en tu cuenta. El texto después de `nvidia/`, `deepseek/` o `google/` se envía como ID upstream sin sustituciones.

## Arquitectura y límites

La fuente de verdad técnica y las decisiones aprobadas están en [docs/ROUTER_PLAN.md](docs/ROUTER_PLAN.md).

- `nvidia_proxy.py`: entrada compatible y lanzador.
- `ai_router/app.py`: endpoints, selección, afinidad, failover y composición.
- `ai_router/http.py`: transporte, reintentos y streaming.
- `ai_router/providers/`: adaptadores y registro.
- `ai_router/reasoning.py`: compatibilidad del caché de razonamiento NVIDIA.
- `ai_router/metrics.py`: contadores operativos en memoria.

Fuera de alcance actualmente: persistencia de conversaciones, compactación invisible del historial, round-robin por turno y routing por precios no verificados.

# Plan: handoff entre agentes, contexto persistente y memoria canónica

Tres mejoras del cliente, en este orden. Ninguna cambia la API con el servidor (Ollama u ov-serve):
todo es del lado del cliente.

**Estado:** las tres fases están implementadas.

| Fase | Versión | Commits |
|---|---|---|
| 1 · Handoff | 0.5.0–0.5.1 | `27d90ee`, `4c67ce7`, `4a446ee` |
| 2 · Contexto persistente | 0.6.0 | `c7d62f6`, `b30f2d3` |
| 3 · Memoria canónica | 0.7.0 | ver el historial de `src/memory.rs` |

Cambios respecto al diseño original, por lo que se vio en pruebas reales contra ov-serve:
- Fase 1: el formato de cierre no va en las reglas comunes (chocaba con el analista de datos y el
  agente de pruebas), solo en las tareas del orquestador y del corrector. Se añadió una salvaguarda:
  si un agente del equipo termina sin escribir ningún archivo, se le devuelve la respuesta, porque
  qwen2.5-coder:7b describía el trabajo sin hacerlo.
- Fase 3: no hay memoria por proyecto separada; las decisiones de cada proyecto ya viven en su
  estado (fase 2). Las frases que mezclan temas se separan en un dato por tema.

## Fase 1 · Handoff estructurado entre agentes

**Problema.** En `/project`, cada agente recibe el mensaje final de los anteriores como texto libre,
recortado a 800 caracteres. No sabe con certeza qué archivos tocaron, qué decidieron ni qué dejaron
pendiente. El agente de pruebas y el corrector no reciben nada del trabajo del equipo.

**Diseño.**

- Nuevo módulo `src/handoff.rs` con `Handoff { agente, tarea, completada, error, hecho, archivos,
  decisiones, pendiente }`.
- **Archivos: los registra el programa**, no el modelo. `Agent::run_tracked` anota cada `write_file`
  o `edit_file` que se completa. Es un dato objetivo, aunque el agente falle a mitad de su tarea.
- **Hecho, decisiones y pendiente: los declara el agente.** Las reglas comunes le piden terminar con
  las secciones `Hecho:`, `Decisiones:` y `Pendiente:`. Se interpretan con tolerancia (negritas, `#`,
  mayúsculas). Si el modelo no las escribe, todo el texto cuenta como "hecho".
- No se hace una llamada extra al modelo para resumir. En CPU, volver a leer el historial del agente
  costaría minutos.
- El orquestador pasa a cada agente los handoffs anteriores: todos los archivos y lo pendiente, y lo
  hecho y las decisiones recortados. El agente de pruebas y el corrector reciben el handoff del
  equipo, y el agente de pruebas recibe también el del último corrector (con sus archivos).
- El resultado de `/project` muestra los archivos de cada tarea y lo que quedó pendiente.

## Fase 2 · Contexto persistente por proyecto

**Problema.** Un segundo `/project carpeta: cambios` solo ve los archivos. No sabe qué se pidió, qué
se decidió ni si la última verificación falló. El resumen del chat (`/compact`) no se guarda con la
conversación.

**Diseño.**

- `<proyecto>/.ov-client/estado.json`, más un `estado.md` legible: peticiones anteriores con fecha,
  plan, handoffs de cada tarea, resultado de la verificación y último error.
- Se actualiza al terminar cada `/project`. Al continuar un proyecto se lee y se añade un "historial
  del proyecto" compacto al análisis, al plan y a las instrucciones de los agentes.
- `.ov-client/` queda fuera de `list_files`, de las comprobaciones y de la escritura de los agentes.
- `SavedConversation` guarda también `summary` y `summarized` (con `serde(default)` para leer las
  conversaciones antiguas), así `/load` recupera el resumen sin volver a calcularlo.

## Fase 3 · Memoria canónica

**Problema.** `memory.json` es una lista de frases. Un dato nuevo no sustituye al antiguo: si cambias
de empresa, el modelo ve las dos.

**Diseño.**

- `Fact` gana `tema` (nombre, trabajo, residencia, idioma…), `origen` (usuario, sugerido) y
  `actualizado`, con `serde(default)` para seguir leyendo el formato actual.
- El tema se deduce del disparador ("me llamo" → nombre, "trabajo en" o "mi empresa" → trabajo…).
  Un dato con un tema que ya existe **sustituye** al anterior, tras confirmarlo: se muestra antes y
  después.
- `/memory` agrupa por tema. Los datos sin tema siguen funcionando como ahora.
- Opcional: memoria del proyecto, con las decisiones de la fase 2, separada de la memoria personal.

## Verificación de cada fase

`cargo build` y `cargo test`, pruebas unitarias de lo nuevo (interpretar las secciones del handoff,
leer y escribir el estado, reemplazo por tema), y una ejecución real contra ov-serve con
`qwen2.5-coder:7b` y `batiai/gemma4-e4b:q4`. Un commit por fase, como mínimo.

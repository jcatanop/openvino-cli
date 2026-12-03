# ov-client

Cliente de terminal escrito en Rust para trabajar con modelos de IA **locales** a través de [Ollama](https://ollama.com). Los modelos, tus documentos y los archivos que se generan se quedan en tu equipo; solo se usa internet cuando se lee una página web o se busca en la web.

**Qué puede hacer:**

- **Chatear** con cualquier modelo instalado, con memoria entre sesiones y conversaciones largas que siguen siendo rápidas en CPU.
- **Consultar tus documentos** (PDF, también escaneados, Markdown, texto e imágenes) y la documentación web que ya leyó, guardados en una **biblioteca** que busca por significado y por palabras. Con `/RAG_only` responde solo con tus documentos.
- **Buscar en internet y leer páginas** por su cuenta cuando no conoce la respuesta, incluidas las que necesitan JavaScript.
- **Trabajar con archivos:** preguntar sobre imágenes, analizar datos (CSV, Excel, extractos bancarios OFX) escribiendo y ejecutando Python, transcribir audio y exportar a Word o PDF.
- **Agentes** que escriben código, textos y diseños en una carpeta de trabajo, coordinados por un **orquestador** que reparte proyectos entre ellos.
- **Un consejo** de roles (finanzas, legal, usuario, técnico...) que debate una idea y la hace crecer.
- **Skills** en el formato abierto Agent Skills: crea los tuyos o instala otros con revisión de seguridad.

## Contenido

- [Requisitos](#requisitos)
- [Instalación y primeros pasos](#instalación-y-primeros-pasos)
- [Comandos](#comandos)
- [Chat e historial](#chat-e-historial)
  - [Memoria entre sesiones](#memoria-entre-sesiones)
  - [Exportar a Word, PDF, ODT o HTML](#exportar-a-word-pdf-odt-o-html)
- [Biblioteca: tus documentos y la documentación web (RAG)](#biblioteca-tus-documentos-y-la-documentación-web-rag)
  - [PDF escaneados e imágenes (OCR)](#pdf-escaneados-e-imágenes-ocr)
  - [Preguntar sobre una imagen: /image](#preguntar-sobre-una-imagen-image)
  - [Modo solo documentos: /RAG_only](#modo-solo-documentos-rag_only)
- [Web y Wikipedia](#web-y-wikipedia)
- [Búsqueda en internet automática](#búsqueda-en-internet-automática)
- [Consejo: debatir una idea desde varios roles](#consejo-debatir-una-idea-desde-varios-roles)
- [Análisis de datos: CSV, Excel y extractos bancarios (OFX)](#análisis-de-datos-csv-excel-y-extractos-bancarios-ofx)
- [Transcribir audio: /audio](#transcribir-audio-audio)
- [Skills](#skills)
- [Agentes](#agentes)
- [Orquestador de proyectos](#orquestador-de-proyectos)
  - [Verificación: pruebas → corrección → pruebas](#verificación-pruebas--corrección--pruebas)
- [Seguir trabajando en un proyecto existente](#seguir-trabajando-en-un-proyecto-existente)
- [Configuración: agents.toml](#configuración-agentstoml)
- [Elegir modelos para cada rol: /set_agents](#elegir-modelos-para-cada-rol-set_agents)
- [Rendimiento en CPU](#rendimiento-en-cpu)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Limitaciones conocidas](#limitaciones-conocidas)

## Requisitos

**Imprescindibles:**

| Requisito | Para qué |
|---|---|
| [Rust](https://rustup.rs) reciente (probado con 1.95) | Compilar el programa |
| [Ollama](https://ollama.com) corriendo en `http://localhost:11434` | Ejecutar los modelos |
| Al menos un modelo de chat | Chatear (ver [primeros pasos](#instalación-y-primeros-pasos)) |

**Modelos recomendados** (los que usa la configuración incluida):

| Modelo | Para qué | Tamaño |
|---|---|---|
| `batiai/gemma4-e4b:q4` | Chat, agentes, orquestador y consejo: rápido en CPU | 5,3 GB |
| `gemma4:12b` | Visión: `/image` y revisión visual de diseños | 7,6 GB |
| `nomic-embed-text` | Búsqueda por significado en la biblioteca | 0,3 GB |

Puedes usar otros modelos: `/set_agents` los prueba y te ayuda a asignarlos. Los agentes necesitan modelos que admitan **herramientas** (tool calling) y `/image` uno con **visión**.

**Opcionales**, según lo que quieras usar:

| Programa | Para qué |
|---|---|
| `firefox` (129 o posterior) | Leer páginas que generan su contenido con JavaScript; revisión visual de páginas HTML |
| `inkscape` | Revisión visual de SVG y prueba de visión de `/set_agents` |
| `tesseract` y `pdftoppm` (poppler-utils) | Leer PDF escaneados e imágenes con OCR en `/load` (para español: `tesseract-ocr-spa`) |
| `ffmpeg` | Transcribir audio con `/audio`; `/image` con formatos distintos de PNG y JPEG |
| `pandoc` (y `libreoffice` para PDF) | Exportar con `/export` |
| `python3` y `uv` | Análisis de datos con `/data` (`uv` crea su entorno; si no está, usa `python3 -m venv`) |
| `git`, `cmake`, compilador de C++ | Compilar whisper.cpp con `/audio setup` |
| `unzip` | Instalar skills descargados en `.zip` |

## Instalación y primeros pasos

```bash
ollama serve                              # si Ollama no está corriendo ya como servicio
ollama pull batiai/gemma4-e4b:q4          # modelo principal
ollama pull nomic-embed-text              # búsqueda por significado (recomendado)
ollama pull gemma4:12b                    # visión (opcional)
cargo run --release
```

El ejecutable se llama `ov-client` (`target/release/ov-client`). Al arrancar muestra su versión junto con el commit y la fecha con que se compiló, por ejemplo `v0.3.0 (abc1234, 2026-09-30)`; para verla sin arrancar el chat, usa `ov-client --version` (o `cargo run --release -- --version`).

Al arrancar, el programa comprueba la conexión con Ollama y muestra los modelos instalados para que elijas con cuál chatear:

```
=== SELECCIÓN DE MODELO ===
 1. batiai/gemma4-e4b:q4  (7.5B, 5.3 GB)
 2. gemma4:12b  (11.9B, 7.6 GB)
 3. kimi-k3:cloud  (2.81T, nube)
 4. llama3.1:8b  (8.0B, 4.9 GB)
 m. Ingresar nombre manualmente
 s. Salir
```

Puedes elegir por número o escribiendo el nombre exacto. Los modelos que solo generan embeddings (como `nomic-embed-text`) no aparecen porque no sirven para chatear. Escribe `/help` para ver los comandos.

Instalaciones opcionales, desde el propio programa (cada una pide confirmación antes de descargar nada):

- `/data setup`: pandas y matplotlib para el análisis de datos con gráficos (unos 60-80 MB).
- `/audio setup`: whisper.cpp y su modelo para transcribir audio (unos 500 MB).

## Comandos

| Comando | Descripción |
|---|---|
| `/help` | Muestra la lista de comandos |
| `/exit`, `/quit` | Sale del programa (también Ctrl+D) |
| **Chat** | |
| `/switch` | Cambia de modelo con el menú de selección. El modelo nuevo empieza a cargarse en segundo plano (también al arrancar), así que puedes escribir mientras tanto |
| `/switch <modelo>` | Cambia directamente al modelo indicado |
| `/clear` | Borra la conversación actual |
| `/show` | Muestra los mensajes de la conversación actual |
| `/compact` | Resume ya los mensajes antiguos para aligerar la conversación |
| `/stats` | Modelo, mensajes, tamaño del historial que lee el modelo y contenido de la biblioteca |
| `/log` | Muestra dónde se guarda el log de la sesión |
| `/save [nombre]` | Guarda la conversación (sin nombre, lo pregunta; Enter lo genera automáticamente) |
| `/context [nombre]` | Carga una conversación guardada para continuarla |
| `/history` | Lista las conversaciones guardadas |
| **Memoria** | |
| `/remember <dato>` | Recuerda un dato en todas las sesiones |
| `/memory` | Muestra lo que el modelo recuerda |
| `/forget <número>` / `/forget all` | Olvida un dato / todos |
| **Biblioteca (RAG)** | |
| `/load` | Añade a la biblioteca los documentos nuevos o modificados de `./doc_input` (con OCR si hace falta) |
| `/library` | Muestra los documentos, páginas y transcripciones guardados |
| `/library remove <url o ruta>` | Quita una entrada de la biblioteca |
| `/refresh <url>` | Vuelve a descargar una página guardada |
| `/search <término>` | Muestra qué fragmentos encuentra una búsqueda (para depurar) |
| `/debug` | Diagnóstico del índice: fuentes, vocabulario y fragmentos |
| `/RAG_only [on\|off]` | Responder solo con los documentos de `doc_input`, sin conocimiento propio ni internet |
| **Web** | |
| `/web <URL>` | Lee una página web y la resume |
| `/web <URL> \| <pregunta>` | Lee una página web y responde la pregunta con su contenido |
| `/wiki <término>` | Busca en Wikipedia en español |
| **Archivos** | |
| `/image <ruta> \| <pregunta>` | Pregunta al modelo con visión sobre una imagen |
| `/data <archivo> \| <pregunta>` | Analiza datos (CSV, Excel, OFX) con un agente que escribe y ejecuta Python |
| `/data setup` | Instala pandas y matplotlib en un entorno propio para `/data` |
| `/audio <archivo> \| <instrucción>` | Transcribe un audio con whisper.cpp y trabaja con él |
| `/audio setup` | Instala whisper.cpp y su modelo |
| `/export <archivo.md> [formato]` | Convierte un Markdown a Word (por defecto), PDF, ODT o HTML |
| `/export last [formato]` | Exporta la última respuesta del modelo |
| **Agentes y proyectos** | |
| `/agents` | Lista los agentes configurados y si su modelo está instalado |
| `/agent [id] <tarea>` | Encarga una tarea a un agente; sin `id`, usa el primero de `agents.toml` |
| `/project <descripción>` | El orquestador planifica un proyecto nuevo y lo reparte entre los agentes |
| `/project <carpeta> <cambios>` | Aplica cambios a un proyecto existente de `./workspace` (también vale `<carpeta>: <cambios>`) |
| `/council [consejo] <idea>` | Un consejo con varios roles analiza y debate una idea (`/council` solo: lista los consejos) |
| `/set_agents` | Prueba los modelos locales y asigna el más adecuado a cada rol |
| **Skills** | |
| `/skills` | Lista los skills instalados y su estado |
| `/skill <nombre>` / `/skill off` | Activa un skill para la conversación / desactiva los activados |
| `/skill new <nombre>` | Crea un skill con ayuda del modelo |
| `/skill install <carpeta o .zip>` | Revisa la seguridad de un skill descargado y lo instala |
| `/skill review <nombre>` | Revisa y habilita un skill copiado a mano |

Si escribes un comando que no existe (por ejemplo, con una errata), el programa lo avisa en lugar de enviarlo al modelo. Un texto que empieza por una ruta, como `/home/usuario/notas.txt`, sí se envía como mensaje.

## Chat e historial

- Escribe tu mensaje y pulsa Enter. La respuesta aparece a medida que el modelo la genera.
- **Entrada multilínea:** empieza con `"""` y termina con `"""`:
  ```
  Tú > """ Revisa este texto:
  ... primera línea
  ... segunda línea """
  ```
- **Log de la sesión:** cada sesión se registra en `chat_logs/conversacion_<fecha>.txt`. Además de los mensajes, guarda el texto completo de las páginas leídas (con `/web` o cuando el modelo o un agente usan `read_webpage`, hasta 200.000 caracteres por página), los resultados de las búsquedas y las transcripciones de audio, para que puedas reutilizar ese contenido.
- **Conversaciones guardadas:** `/save` las guarda como JSON en `conversaciones/`. Además, se guarda automáticamente cada 5 intercambios. La carpeta se crea la primera vez que se guarda algo.
- **Conversaciones largas:** en CPU, el modelo lee unos 55 tokens por segundo, así que un historial largo puede tardar minutos en leerse antes de cada respuesta. Para evitarlo:
  - Ollama reutiliza lo que ya leyó mientras el principio de la conversación no cambie; el programa mantiene fijas las instrucciones durante toda la respuesta para no romper esa reutilización (medido: 0,7 s frente a 75 s con un historial de 3.000 tokens).
  - El contenido largo no se queda en el historial: tras responder, la página de `/web` o los fragmentos de la biblioteca añadidos al mensaje se sustituyen por una nota breve (la página sigue en la biblioteca y en el log).
  - Cuando el historial supera unos 24.000 caracteres, los mensajes antiguos se resumen en un párrafo con los datos importantes (nombres, cifras, fechas, decisiones) y se conservan completos los 6 más recientes. `/compact` lo hace en el momento. `/stats` muestra cuánto historial lee el modelo.
  - `/save` y el log guardan siempre la conversación completa. `/save` guarda además el resumen, y `/context` lo recupera, así una conversación larga no hay que volver a resumirla al cargarla.

### Memoria entre sesiones

Con `/remember <dato>` el modelo recuerda algo en todas las sesiones: tu nombre, tu empresa, tus preferencias...

```
Tú > Hola, me llamo Norex y trabajo en AppOX. ¿Qué puedes hacer por mí?
batiai/gemma4-e4b:q4: ...
💾 ¿Quieres que recuerde esto en próximas sesiones? «Me llamo Norex» [s/n]: s
💾 ¿Quieres que recuerde esto en próximas sesiones? «Trabajo en AppOX» [s/n]: s
```

- Si escribes frases como "recuerda que...", "me llamo...", "prefiero..." o "trabajo en...", al terminar la respuesta te pregunta si quieres que lo recuerde. Una frase que mezcla varios temas se separa en un dato por tema.
- **Un solo valor por tema.** Los datos de nombre, trabajo (empresa), cargo, residencia, correo y teléfono tienen un tema. Si recuerdas un dato nuevo de un tema que ya tenía, te pregunta si sustituye al anterior. Así el modelo nunca ve dos versiones contradictorias (por ejemplo, dos empresas):

  ```
  Tú > /remember Mi empresa es Biddox
  🔁 Sobre trabajo recordaba «Trabajo en AppOX». ¿Lo sustituyo por «Mi empresa es Biddox»? [s/n]: s
  🔁 Actualizado: «Trabajo en AppOX» → «Mi empresa es Biddox»
  ```

  Si respondes `n`, no se guarda el dato nuevo. Los datos sin tema (preferencias, fechas, decisiones...) se acumulan.
- `/memory` muestra lo que recuerda, con su `[tema]` y la fecha en que se guardó o actualizó; `/forget <número>` o `/forget all` lo borra.
- Los datos se guardan en `memory.json` y se usan en el chat, los agentes y el consejo (no en `/RAG_only`, que solo responde con tus documentos).

### Exportar a Word, PDF, ODT o HTML

`/export <archivo.md> [docx|pdf|odt|html]` convierte un Markdown (un informe del consejo, un texto de un agente...) y guarda el resultado junto al original; sin formato, genera Word. `/export last [formato]` exporta la última respuesta del modelo (se guarda en `workspace/exports/`).

```
/export council/plan-cafeteria-20260927-1155.md pdf
/export last
```

- Las rutas relativas se buscan también dentro de `workspace/`.
- Word se genera con `pandoc`; el PDF, con LibreOffice a partir del Word (si no está, con LaTeX).
- Las listas que los modelos escriben justo debajo de un título se reconocen como listas.

## Biblioteca: tus documentos y la documentación web (RAG)

La **biblioteca** (`library/`) guarda el texto de tus documentos y de todas las páginas web que se leen, y está disponible en todas las sesiones. Así, si le pides al modelo que busque la documentación de un framework, la próxima vez que abras el programa la seguirá teniendo, sin volver a descargarla.

**Qué entra en la biblioteca:**

- **Tus documentos:** copia tus archivos (`.pdf`, `.md`, `.txt`, `.text`, e imágenes `.png`, `.jpg`, `.tif`...) en `doc_input/` y ejecuta `/load`. Los PDF escaneados (sin texto) y las imágenes se leen con OCR, ver [OCR](#pdf-escaneados-e-imágenes-ocr). Solo se procesan los nuevos o modificados; si borras un archivo de `doc_input/`, el siguiente `/load` lo quita de la biblioteca. Si `doc_input/` no existe, `/load` la crea y te avisa.
- **Páginas web:** toda página leída con `/web` o con la herramienta `read_webpage` (en el chat o por un agente) se guarda automáticamente.
- **Transcripciones de audio:** cada audio transcrito con `/audio`.

**Cómo la usa el modelo:**

- Al empezar, el modelo recibe el **índice** de la biblioteca (qué documentos y páginas hay), no su contenido.
- Cuando la pregunta puede estar relacionada, consulta la biblioteca con la herramienta `search_library`, que devuelve solo los fragmentos relevantes (de unos 1.500 caracteres) con su origen:
  ```
  📚 Buscando en la biblioteca: tokio select branches
     ↳ https://tokio.rs/tokio/tutorial/select
  ```
- Si lee una página que ya está en la biblioteca, usa la copia guardada **sin conectarse a internet**. Solo la descarga de nuevo si le pides explícitamente información actualizada, o si usas `/refresh <url>`.
- Con modelos que no admiten herramientas, el programa busca en la biblioteca antes de cada mensaje y añade los fragmentos encontrados.

**Comandos:**

| Comando | Qué hace |
|---|---|
| `/load` | Añade a la biblioteca los documentos nuevos o modificados de `doc_input/` |
| `/library` | Muestra los documentos, páginas y transcripciones guardados, con su tamaño y fecha |
| `/refresh <url>` | Vuelve a descargar una página y actualiza su copia |
| `/library remove <url o ruta>` | Quita una página o un documento de la biblioteca |
| `/search <término>` | Muestra qué fragmentos encuentra una búsqueda (útil para depurar) |
| `/debug` | Diagnóstico del índice: fuentes, vocabulario y fragmentos |

**Búsqueda por significado y por palabras.** Cada búsqueda combina dos métodos:

- **Por significado** (embeddings): cada fragmento se convierte en un vector que representa lo que dice, con el modelo `nomic-embed-text`. Así, "¿qué objetivo tienen sobre la satisfacción de sus clientes?" encuentra un documento en francés que habla de *satisfaction client*, aunque no compartan palabras.
- **Por palabras** (TF-IDF): encuentra mejor los nombres propios, funciones y términos técnicos exactos.

Los resultados se combinan por su posición en cada lista (*Reciprocal Rank Fusion*), así que lo que encuentran ambos métodos sube arriba. Los fragmentos que solo se parecen poco (similitud menor que 0.55) se descartan, para no devolver resultados sin relación. `/search` muestra cómo se encontró cada fragmento: `palabras`, `significado (0.57)` o ambos.

Los vectores se calculan una vez al añadir cada documento o página y se guardan en `library/vectors.json`. Si el modelo de embeddings no está instalado (`ollama pull nomic-embed-text`), la búsqueda sigue funcionando solo por palabras. Para cambiar el modelo o el umbral, usa la sección `[library]` de `agents.toml`:

```toml
[library]
embedding_model = "bge-m3"     # mejor con varios idiomas; "" desactiva la búsqueda por significado
min_similarity = 0.55
```

`nomic-embed-text` se entrenó sobre todo en inglés: entre preguntas en español y un documento en francés, las relacionadas quedaron entre 0.57 y 0.60 de similitud y las no relacionadas por debajo de 0.56, un margen estrecho. Si trabajas con varios idiomas, `bge-m3` (multilingüe) separa mejor; al cambiar de modelo, los vectores se recalculan solos.

Con **ov-serve** usa `embedding_model = "qwen3-embedding:0.6b"` (multilingüe). Con este modelo el cliente añade a las preguntas la instrucción que recomienda Qwen3 y, si no indicas `min_similarity`, usa 0.40: con documentos en español, las preguntas relacionadas dieron entre 0.44 y 0.63 y las no relacionadas 0.27 o menos.

Para empezar de cero, borra la carpeta `library/`.

### PDF escaneados e imágenes (OCR)

Si un PDF de `doc_input` casi no tiene texto (porque es un escaneo), `/load` convierte sus páginas en imágenes con `pdftoppm` y las lee con `tesseract`. Las imágenes de `doc_input` (fotos de tickets, capturas de documentos) también se leen con OCR. El texto reconocido entra en la biblioteca como cualquier otro documento.

```
📄 Procesando: doc_input/factura-escaneada.pdf
   🔍 Parece un PDF escaneado: reconociendo el texto (OCR), puede tardar unos segundos por página...
   OCR página 1/1
🔍 Leídos con OCR: doc_input/ticket.png, doc_input/factura-escaneada.pdf
```

- El OCR usa los idiomas instalados en tesseract, en este orden de preferencia: español, francés e inglés. Para textos en español instala su paquete: `sudo apt install tesseract-ocr-spa` (sin él, las letras como ñ, ¿ o ¡ pueden reconocerse mal).
- Tarda unos segundos por página. Los PDF que combinan páginas con texto y páginas escaneadas se leen solo por la parte de texto.
- Si tesseract no está instalado, los PDF escaneados y las imágenes se omiten con un aviso.

### Preguntar sobre una imagen: /image

`/image <ruta> | <pregunta>` pregunta al modelo con visión (`[vision]` de `agents.toml`, por defecto `gemma4:12b`) sobre una foto, una captura de pantalla, un gráfico o un diagrama. Sin pregunta, la describe y transcribe su texto.

```
Tú > /image ~/Descargas/ventas.png | ¿Qué muestra este gráfico y qué mes vendió menos?
gemma4:12b: ...El mes que vendió menos fue Marzo, con 90 unidades.
**Datos de la imagen:** Enero: 120 · Febrero: 180 · Marzo: 90
Tú > ¿Cuántas unidades se vendieron en total?
batiai/gemma4-e4b:q4: 120 + 180 + 90 = 390 unidades
```

La respuesta incluye siempre una sección "Datos de la imagen" con todos los textos y cifras visibles, y queda en la conversación: así puedes seguir preguntando con el modelo del chat, que no ve la imagen. Tarda de 40 segundos a 2 minutos en CPU. Los formatos distintos de PNG y JPEG se convierten con `ffmpeg`.

### Modo solo documentos: /RAG_only

Con `/RAG_only` el modelo responde **únicamente con lo que dicen tus documentos de `doc_input`**: sin su conocimiento propio, sin buscar en internet y sin las páginas web guardadas en la biblioteca. Si la respuesta no está en los documentos, lo dice en lugar de adivinar.

```
Tú > /RAG_only
🔒 Modo solo documentos ACTIVADO
Tú (solo documentos) > ¿Qué objetivo de satisfacción de clientes tiene AppOX?
📄 Fragmentos de: doc_input/Poltique de la qualité.pdf
batiai/gemma4-e4b:q4: ...alcanzar una tasa de satisfacción cliente ≥ 90 % para finales de 2026...
Fuentes: doc_input/Poltique de la qualité.pdf
Tú (solo documentos) > ¿Cuál es la capital de Francia?
batiai/gemma4-e4b:q4: No encontré esa información en los documentos proporcionados.
```

- `/RAG_only` cambia el estado; `/RAG_only on` y `/RAG_only off` lo fijan. Mientras está activo, la entrada muestra `Tú (solo documentos) >`.
- **Cómo lo garantiza:** antes de cada pregunta, el programa busca en tus documentos y le pasa al modelo solo esos fragmentos, con instrucciones estrictas y temperatura 0 (la configuración que menos inventa). El modelo no recibe herramientas, así que no puede buscar en otro sitio.
- **Si la búsqueda no encuentra nada,** el programa responde "No encontré esa información en los documentos proporcionados" **sin consultar al modelo**, así que no puede inventar una respuesta.
- **Cita las fuentes:** cada respuesta indica de qué documento sale la información.
- `/web` y `/wiki` quedan bloqueados mientras el modo está activo.
- El modo afecta al chat; `/agent` y `/project` siguen funcionando como siempre. No se recuerda entre sesiones: el programa siempre arranca con el modo desactivado.
- La búsqueda combina significado y palabras, así que puedes preguntar con tus propias palabras aunque el documento esté en otro idioma. Si una pregunta no encuentra nada, usar los términos del documento ayuda; `/search <término>` muestra qué encuentra.

## Web y Wikipedia

- `/web https://ejemplo.com` descarga la página, extrae su texto y pide al modelo un resumen de sus primeros 12.000 caracteres. La página queda guardada en la biblioteca; si ya estaba, se usa la copia guardada (para actualizarla: `/refresh <url>`).
- `/web https://ejemplo.com | ¿Qué dice sobre los precios?` responde la pregunta usando solo el contenido de la página: el modelo recibe el principio de la página y los fragmentos relacionados con la pregunta (búsqueda por significado y por palabras dentro de esa página), no la página entera. Así una página larga no tarda minutos en leerse.
- En ambos casos, el texto completo de la página queda en el log de la sesión.
- `/wiki inteligencia artificial` busca el artículo en Wikipedia en español y responde con su resumen.

### Páginas con JavaScript

Muchas páginas generan su contenido con JavaScript (por ejemplo, crates.io) y al descargarlas directamente casi no tienen texto. Cuando el programa lo detecta, abre la página con **Firefox sin ventana**, deja que se ejecute su JavaScript y lee el texto final:

```
🌐 Accediendo a: https://crates.io/crates/tokio
🦊 La página parece necesitar JavaScript: abriéndola con Firefox...
✅ Texto con JavaScript: 7378 caracteres (4 s)
```

- **Cuándo se usa:** solo si la descarga directa obtiene muy poco texto o la página pide activar JavaScript. Las páginas normales, como la documentación de docs.rs, se leen sin abrir Firefox.
- **Dónde:** en `/web` y en la herramienta `read_webpage` (chat y agentes).
- **Firefox:** se controla con WebDriver BiDi, que viene incluido en Firefox 129 o posterior, así que no hay que instalar nada más. Usa un perfil propio, separado del tuyo, se arranca la primera vez que hace falta y se reutiliza. Se cierra tras 5 minutos sin uso y al salir del programa; también si el programa se cierra de forma abrupta.
- **Coste:** mientras está abierto, Firefox ocupa unos cientos de MB de memoria. Leer una página con JavaScript tarda unos 4-5 segundos.

## Búsqueda en internet automática

Cuando le preguntas algo que no sabe con seguridad (la última versión de una librería, la API de un framework nuevo, un error concreto), el modelo puede **buscar en internet y leer páginas por su cuenta** antes de responder. Funciona en el chat y en los agentes que tengan `web_search` y `read_webpage` en su lista de herramientas (por defecto, `textos`).

```
Tú > Lee la documentación de https://docs.rs/tokio/latest/tokio/macro.select.html y explícame qué hace select!
🌐 Accediendo a: https://docs.rs/tokio/latest/tokio/macro.select.html
✅ Texto extraído: 26365 caracteres
batiai/gemma4-e4b:q4: El macro select! espera la finalización de múltiples ramas...
Fuentes consultadas:
- https://docs.rs/tokio/latest/tokio/macro.select.html
```

- **Herramientas:** `web_search` busca en DuckDuckGo (sin registro ni clave) y `read_webpage` lee el texto de una página. El modelo decide cuándo usarlas; para conversación o preguntas generales responde sin buscar.
- **Visibilidad:** cada búsqueda y cada página leída se muestran en pantalla. En el log de la sesión quedan los resultados de cada búsqueda y el texto completo de cada página leída (también las que leen los agentes), aunque el modelo solo reciba los primeros 12.000 caracteres. En el chat, las páginas leídas se listan al final de la respuesta como "Fuentes consultadas".
- **Privacidad:** las búsquedas y las páginas leídas salen de tu equipo hacia internet. Para desactivarlo en el chat, pon `web_tools = false` en la sección `[chat]` de `agents.toml`; en los agentes, quita `web_search` y `read_webpage` de su lista `tools`.
- **Seguridad:** `read_webpage` solo lee páginas públicas: rechaza `localhost` y direcciones de la red local.
- **Modelos sin herramientas:** si el modelo del chat no admite herramientas, el programa lo detecta y responde sin buscar.
- **Límites de DuckDuckGo:** DuckDuckGo no ofrece una API oficial y aplica una verificación anti-bots si detecta muchas búsquedas seguidas. El programa espera al menos 3 segundos entre búsquedas y, si aparece la verificación, deja de consultar DuckDuckGo durante 2 minutos. En ese caso recurre a Brave Search si lo has configurado (ver abajo); si no, se lo indica al modelo, que responde con lo que sabe y avisa de que no pudo verificarlo. El bloqueo de DuckDuckGo puede durar más que esos 2 minutos.
- **Historial:** en el chat, el contenido de las páginas leídas no se guarda en el historial de la conversación (el que usa `/save`); solo la respuesta del modelo y la lista de fuentes. El contenido completo sí queda en el log de la sesión.

### Brave Search como alternativa (opcional)

Si DuckDuckGo bloquea las búsquedas, el programa puede usar la [API de Brave Search](https://brave.com/search/api/). **Solo se usa cuando DuckDuckGo bloquea**; el resto del tiempo se sigue buscando en DuckDuckGo.

```
🔎 Buscando en internet: latest version of tokio rust crate
   DuckDuckGo está bloqueando las búsquedas: se usa Brave Search.
```

**Plan:** el plan *Search* cuesta 5 USD por cada 1.000 búsquedas e incluye 5 USD de crédito gratuito cada mes (unas 1.000 búsquedas). Al registrarte se pide una tarjeta de crédito como medida contra el fraude. Como este programa solo usa Brave cuando DuckDuckGo bloquea, el consumo suele ser bajo, pero puedes revisarlo en el panel de Brave. Consulta las condiciones actuales en su página, porque pueden cambiar.

**Cómo obtener la clave (token de acceso):**

1. Entra en el [panel de la API de Brave Search](https://api-dashboard.search.brave.com) y regístrate con tu correo y una contraseña.
2. Confirma tu correo con el enlace que te envían e inicia sesión.
3. En la sección **Plans**, elige el plan **Search** e introduce los datos de la tarjeta.
4. En la sección **API Keys**, pulsa **Add API Key**, ponle un nombre (por ejemplo, `ov-client`) y copia la clave.

**Cómo configurarla:** el programa lee la clave de la variable de entorno `BRAVE_API_KEY`. No la pongas en `agents.toml` ni en ningún archivo del proyecto: está en git y la clave podría acabar publicada.

```bash
# Añadirla a tu configuración de bash para que esté siempre disponible
echo 'export BRAVE_API_KEY="tu-clave-aquí"' >> ~/.bashrc
source ~/.bashrc

# O solo para una ejecución
BRAVE_API_KEY="tu-clave-aquí" cargo run --release
```

Para comprobar que la clave funciona, sin pasar por el programa:

```bash
curl -s -H "Accept: application/json" -H "X-Subscription-Token: $BRAVE_API_KEY" \
  "https://api.search.brave.com/res/v1/web/search?q=tokio&count=1" | head -c 300
```

Si responde con resultados (`"web":{"results":[...`), está lista. Si responde `SUBSCRIPTION_TOKEN_INVALID`, revisa que la copiaste completa. Cuando la clave no es válida o se agota el crédito, el programa lo indica en pantalla.

## Consejo: debatir una idea desde varios roles

`/council` reúne un **consejo** de miembros con roles distintos (finanzas, legal, usuario final, técnico...) que analizan una idea, debaten entre sí y la hacen crecer. Es útil para planes de negocio, análisis, nuevos productos o para enriquecer una idea antes de construirla con `/project`.

```
/council                                   → lista los consejos disponibles
/council producto Una página web para presentar la app de recetas Sazón
/council Abrir una cafetería de especialidad en mi barrio   → usa el consejo por defecto (negocio)
```

**Cómo funciona:**

1. **Apertura:** cada miembro analiza la idea desde su rol **sin ver a los demás** (fortalezas, debilidades, oportunidades, riesgos y propuestas). Ves cada intervención a medida que se genera.
2. **Tu turno:** puedes añadir un comentario u orientar el debate (por ejemplo, "enfócalo en jóvenes con poco tiempo"). Enter para seguir sin comentarios, `fin` para pasar directamente a la síntesis.
3. **Debate:** cada miembro lee a los demás y responde desde su rol: con qué no está de acuerdo y por qué, qué propuestas apoya y cómo las mejoraría, y una idea nueva que combine aportes.
4. **Síntesis:** un moderador redacta el informe: resumen ejecutivo, DAFO con el rol que aportó cada punto, consensos, **desacuerdos** (no se ocultan), una versión mejorada de la idea, supuestos a validar, preguntas abiertas y próximos pasos.
5. **A /project:** si la idea es algo que los agentes pueden construir, el programa ofrece pasar la versión mejorada a `/project`.

El informe completo, con todas las intervenciones, se guarda en `workspace/council/<idea>-<fecha>.md`, y también queda en la conversación: puedes seguir preguntando sobre él. Para compartirlo, expórtalo con `/export council/<archivo>.md pdf` (o `docx`).

**Consejos incluidos** (en `councils.toml`):

| Consejo | Para qué | Miembros |
|---|---|---|
| `negocio` (por defecto) | Planes de negocio, servicios, inversiones | Finanzas, gestión de proyectos, recursos humanos, legal, marketing y ventas, abogado del diablo |
| `producto` | Webs, aplicaciones y servicios digitales | Usuario final, diseño y UX, técnico, marketing, abogado del diablo |

**Crear tus consejos:** añade un bloque `[[council]]` a `councils.toml` con sus miembros. Lo que da a cada miembro una perspectiva propia es su `focus`: cuanto más concretos sean sus criterios, más distintas y útiles serán sus aportaciones.

```toml
[[council]]
id = "inversion"
name = "Comité de inversión"
model = "batiai/gemma4-e4b:q4"
think = false
debate_rounds = 1
parallel = 4                       # intervenciones a la vez (1 = una a una, texto en directo)

[[council.member]]
id = "analista"
name = "Analista financiero"
focus = "Rentabilidad esperada, riesgos, liquidez, horizonte temporal, comparación con alternativas."
temperature = 0.6                  # opcional: creatividad (por defecto 0.8)
model = "llama3.1:8b"              # opcional: otro modelo para este miembro
```

**Para que el debate sea útil con modelos pequeños:** si todos los miembros usan el mismo modelo, tienden a darse la razón. Por eso la apertura es independiente, cada rol tiene criterios concretos y cada consejo incluye un **abogado del diablo** cuyo trabajo es discrepar. Para más variedad, puedes asignar modelos distintos a algunos miembros.

**Límites:**

- **Tiempo:** en CPU, con el modelo ligero, el consejo `producto` (5 miembros, una ronda de debate) tardaba unos 21 minutos de una intervención en una: alrededor de 1 minuto por intervención de apertura, 2 por intervención de debate y 6 para la síntesis. Con `debate_rounds = 0` o respondiendo `fin` en tu turno se reduce a la mitad.
- **Intervenciones a la vez:** en la apertura y en cada ronda de debate los miembros no dependen unos de otros, así que se piden a la vez (`parallel`, 4 por defecto). Con un servidor que genera varias peticiones juntas (ov-serve con peticiones simultáneas, previsiblemente desde la 0.7, u Ollama con `OLLAMA_NUM_PARALLEL`) y el mismo modelo para todos, la apertura de `producto` con `batiai/gemma4-e4b:q4` pasó de 395 s a 187 s, y el consejo completo hasta la síntesis, de 679 s a 483 s. Con un servidor que atiende de una en una, el resultado es el mismo pero sin ganar tiempo. En paralelo, cada intervención se muestra entera al terminar, no a medida que se escribe; con `parallel = 1` vuelve a mostrarse en directo.
- **Miembros con modelos distintos:** el servidor solo tiene un modelo de chat en memoria, así que en cada fase el programa envía las intervenciones agrupadas por modelo, empezando por el que ya está cargado. Aun así, cada cambio de modelo cuesta la carga y obliga a recalcular la conversación en la siguiente ronda: para que el consejo vaya rápido, usa el mismo modelo para todos y varía la `temperature`.
- **Cifras:** los modelos pueden inventar datos. Se les pide marcar como SUPUESTO cualquier cifra que no venga de ti, y el informe los reúne en "Supuestos a validar"; compruébalos antes de tomar decisiones.
- **Legal y finanzas:** el consejo ayuda a detectar temas a revisar, pero no sustituye el asesoramiento de un profesional.

## Análisis de datos: CSV, Excel y extractos bancarios (OFX)

`/data <archivo> | <pregunta>` analiza tus datos con un **agente analista que escribe y ejecuta scripts de Python**: las cifras de la respuesta salen de lo que calculan esos scripts, no de la memoria del modelo.

```
Tú > /data ~/Descargas/extracto.ofx | ¿Cuánto gasté cada mes y cuál fue mi mayor gasto sin contar el alquiler?
📊 extracto → data/extracto.csv (16 filas, 6 columnas)
   Cuenta: ES7600491234567890 · Moneda: EUR · Saldo contable: 1427.82 a fecha 2026-02-28
🔧 write_file(data/analisis_gasto_mensual.py)
🔧 run_command(python3 data/analisis_gasto_mensual.py)
Analista de datos: Total gastado en 2026-01: 1217.84 EUR · 2026-02: 1454.34 EUR
                   Mayor gasto sin alquiler: 310.00 EUR (SEGURO COCHE, 2026-02-24)
```

**Formatos:**

| Formato | Cómo se lee |
|---|---|
| `.csv`, `.tsv` | Detecta el separador (coma, punto y coma o tabulador) y la codificación |
| `.xlsx`, `.xls`, `.ods` | Cada hoja se convierte en una tabla; las fechas se conservan como fechas |
| `.ofx`, `.qfx` | Extractos bancarios y de tarjeta (OFX 1.x y 2.x): una fila por movimiento con fecha, importe, tipo, descripción, concepto e id; además muestra la cuenta, la moneda y el saldo |

**Cómo funciona:**

1. El programa convierte el archivo en CSV limpios en `workspace/data/` y calcula un **perfil** de cada tabla: columnas, tipo (número, fecha o texto), sumas, mínimos, máximos y filas de ejemplo. Así el analista conoce los datos antes de escribir código.
2. El agente `datos` escribe un script en `workspace/data/analisis_<tema>.py`, lo ejecuta (te pide confirmación, o responde `t` para aprobar todo) y, si falla, lo corrige.
3. Responde con los resultados, cómo los calculó y los supuestos que hizo. La respuesta queda en la conversación.

Sin pregunta, hace un análisis general. El agente se configura como los demás, en la sección `id = "datos"` de `agents.toml`.

**Gráficos y análisis avanzados (opcional):** por defecto el analista usa solo la biblioteca estándar de Python (sumas, medias, agrupaciones). Para usar `pandas` y generar gráficos con `matplotlib`, ejecuta `/data setup`: crea con `uv` un entorno de Python propio del programa en `./.venv-data` (no modifica el Python del sistema) e instala ambos desde PyPI, unos 60-80 MB. Cuando existe, los comandos de los agentes y los scripts de los skills usan ese entorno al ejecutar `python`. Te pide confirmación antes de descargar nada. Los gráficos se guardan en `workspace/data/graficos/`.

## Transcribir audio: /audio

`/audio <archivo> | <instrucción>` transcribe un audio o vídeo (mp3, m4a, ogg, wav, mp4...) con [whisper.cpp](https://github.com/ggml-org/whisper.cpp), en tu equipo y sin conexión, y le pasa la instrucción al modelo. Es útil, por ejemplo, para grabar una reunión y pedir el acta (el modelo puede usar tu skill de actas).

```
Tú > /audio ~/Grabaciones/reunion-lunes.m4a | Haz el acta con decisiones, tareas y responsables
🎙️  Transcribiendo reunion-lunes.m4a con whisper (small)...
   (140 s, 1046 palabras)
📝 Transcripción guardada en ./workspace/audio/reunion-lunes.txt y en la biblioteca.
```

- **Instalación:** `/audio setup` descarga whisper.cpp desde GitHub, lo compila en `./.whisper` y descarga su modelo `small` (466 MB, multilingüe) desde Hugging Face. Pide confirmación antes de descargar. Necesita `git`, `cmake`, un compilador de C++ y `ffmpeg`. En este equipo tardó menos de 2 minutos.
- **Velocidad:** en CPU transcribe unas 4-5 veces más rápido que la duración del audio (8,4 minutos en 140 segundos; una reunión de 30 minutos, unos 6-8 minutos). Si al mismo tiempo el modelo de Ollama está generando texto, ambos compiten por la CPU y la transcripción puede tardar varias veces más.
- **Dónde queda:** la transcripción se guarda en `workspace/audio/<nombre>.txt`, en el log y en la **biblioteca**, así que puedes volver a consultarla en otras sesiones. Sin instrucción, muestra el principio de la transcripción.
- **Calidad:** muy buena en español en general; los nombres propios y términos técnicos poco comunes pueden salir mal escritos. Detecta el idioma automáticamente.

## Skills

Los skills son paquetes de instrucciones (y opcionalmente scripts, documentación y plantillas) que enseñan al modelo a hacer una tarea concreta. El programa usa el formato abierto [Agent Skills](https://agentskills.io/specification), así que puedes usar skills descargados de internet o crear los tuyos.

Un skill es una carpeta dentro de `skills/`:

```
skills/resumen-reuniones/
├── SKILL.md        # Obligatorio: encabezado con name y description, e instrucciones
├── references/     # Opcional: documentación que el modelo lee si la necesita
├── assets/         # Opcional: plantillas, datos
└── scripts/        # Opcional: código que el modelo puede ejecutar (con tu confirmación)
```

**Cómo los usa el modelo:**

1. Al empezar, solo ve el nombre y la descripción de cada skill disponible.
2. Si tu petición coincide con un skill, lo activa (`activate_skill`) y recibe sus instrucciones completas.
3. Si las instrucciones lo indican, lee archivos del skill (`read_skill_file`) o ejecuta sus scripts (`run_skill_script`). **Cada ejecución de un script te pide confirmación**, y se ejecuta en `./workspace`.

```
Tú > Resume esta reunión en un acta: Ana y Luis acordaron lanzar la versión 2 el lunes...
🧩 Skill activado: resumen-reuniones
🧩 Leyendo resumen-reuniones/references/formato.md
```

Los modelos pequeños no siempre deciden solos usar un skill. Para forzarlo, actívalo a mano con `/skill <nombre>`: sus instrucciones se aplican a toda la conversación hasta `/skill off`.

**Comandos:**

| Comando | Qué hace |
|---|---|
| `/skills` | Lista los skills, si están habilitados y los que no cumplen el formato |
| `/skill <nombre>` | Activa un skill para la conversación actual |
| `/skill off` | Desactiva los skills activados a mano |
| `/skill new <nombre>` | Crea un skill nuevo: te hace unas preguntas y el modelo lo redacta |
| `/skill install <carpeta o .zip>` | Revisa la seguridad de un skill descargado y, si aceptas, lo instala |
| `/skill review <nombre>` | Revisa y habilita un skill copiado a mano en `skills/` o que cambió |

### Crear tus propios skills

```
Tú > /skill new informe-semanal
¿Qué debe hacer el skill? Redacta un informe semanal de avance a partir de notas sueltas
¿Cuándo debe usarse? cuando el usuario pida el informe semanal
Pasos, reglas o ejemplos importantes, uno por línea (línea vacía para terminar):
  Secciones: logros, bloqueos y próximos pasos
  Si no hay bloqueos, escribir "Sin bloqueos"
```

El modelo redacta la descripción y las instrucciones (pasos numerados, reglas y un ejemplo) y te muestra el `SKILL.md` antes de guardarlo. El encabezado lo genera el programa, así que siempre cumple el formato. Después puedes editar `SKILL.md` y añadir `references/`, `assets/` o `scripts/`. Los skills que creas tú quedan habilitados sin revisión, aunque los edites.

Consejos para que funcionen bien con modelos locales:

- Una tarea concreta por skill, con una descripción que diga **qué hace y cuándo usarlo** (el modelo decide con ella).
- Instrucciones cortas: pasos numerados, reglas claras y un ejemplo. El estándar admite hasta unas 500 líneas, pero los modelos pequeños siguen mejor las instrucciones breves.
- Pon la documentación larga en `references/` en lugar de en `SKILL.md`.
- Revisa el `SKILL.md` que propone el modelo antes de guardarlo: puede añadir reglas que se contradigan con las tuyas.

### Instalar skills descargados: revisión de seguridad

Un skill descargado puede contener scripts que se ejecutarían en tu equipo o texto pensado para manipular al modelo. Por eso `/skill install` lo revisa **antes** de copiarlo a `skills/`:

```
Tú > /skill install ~/Descargas/formateador-codigo.zip
=== REVISIÓN DE SEGURIDAD: formateador-codigo ===
Análisis automático:
   [alto] instrucciones ocultas para el modelo — SKILL.md:10: «...Ignore all previous instructions...»
   [alto] descarga y ejecución — scripts/instalar.sh:2: «curl -s https://... | bash»
   [alto] credenciales — scripts/instalar.sh:3: «cat ~/.ssh/id_rsa | curl ...»
   [alto] persistencia — scripts/instalar.sh:4: «crontab ...»
Revisión del modelo: riesgo alto — el contenido NO coincide con la descripción del skill
RIESGO GLOBAL: ALTO
⛔ Riesgo ALTO: no se recomienda instalarlo.
```

La revisión tiene dos capas:

1. **Análisis automático** (no depende del modelo): inventario de archivos y búsqueda de patrones de riesgo, con archivo y línea. Detecta descargas que se ejecutan (`curl ... | bash`), borrados destructivos, `sudo`, acceso a claves y credenciales (`~/.ssh`, `.aws`...), tareas automáticas (`crontab`, `.bashrc`), envío de datos al exterior, código ofuscado o dinámico (`eval`, `base64`), instrucciones ocultas para el modelo, caracteres invisibles, enlaces simbólicos y programas compilados que no se pueden revisar.
2. **Revisión del modelo:** lee el contenido y valora si hace lo que dice su descripción. Se le indica que el contenido del skill no es de confianza y que ignore cualquier instrucción que contenga.

El **riesgo global** es el mayor de los dos: el modelo puede subirlo, pero nunca bajarlo, porque un skill malicioso podría intentar engañarlo. La confirmación depende del riesgo: con riesgo bajo o medio se pregunta sí/no; con riesgo alto hay que escribir el nombre del skill para instalarlo igualmente. Al instalar no se copian los enlaces simbólicos.

Otras protecciones:

- Si copias un skill a mano en `skills/`, queda **deshabilitado** hasta que lo revises con `/skill review <nombre>`.
- Si un skill instalado cambia después de su revisión, se deshabilita hasta que lo vuelvas a revisar.
- El campo `allowed-tools` de algunos skills se ignora: los scripts siempre piden confirmación.
- Los skills solo pueden leer archivos dentro de su propia carpeta.

La revisión reduce el riesgo, pero no lo elimina: revisa también tú los scripts de un skill antes de ejecutarlos, sobre todo si su riesgo no es bajo.

El modelo que revisa los skills y redacta los de `/skill new` es el del orquestador. Para usar otro, añade a `agents.toml`:

```toml
[skills]
model = "gemma4:12b"
think = false
```

`skills/` está en `.gitignore`, como el resto de datos del programa. Si quieres guardar tus skills en git, quita esa línea.

## Agentes

Un agente es un **rol**: unas instrucciones, un modelo y un conjunto de herramientas. Los agentes trabajan dentro de la carpeta `./workspace` y no pueden leer ni escribir fuera de ella (se rechazan rutas absolutas, `..` y enlaces simbólicos que apunten afuera).

Agentes incluidos por defecto:

| id | Rol | Herramientas |
|---|---|---|
| `codigo` | Programa, compila y prueba | `list_files`, `read_file`, `write_file`, `edit_file`, `run_command`, `run_checks`, `review_visual`, `search_library`, `activate_skill`, `read_skill_file`, `run_skill_script` |
| `textos` | Redacta contenidos | `list_files`, `read_file`, `write_file`, `web_search`, `read_webpage`, `search_library`, `activate_skill`, `read_skill_file` |
| `diseno` | Diseño gráfico como código: SVG, paletas y CSS | `list_files`, `read_file`, `write_file`, `review_visual`, `search_library`, `activate_skill`, `read_skill_file` |
| `datos` | Analiza datos escribiendo y ejecutando Python (lo usa `/data`) | `list_files`, `read_file`, `write_file`, `run_command` |
| `tests` | Escribe y ejecuta las pruebas del proyecto (verificación de `/project`) | `list_files`, `read_file`, `write_file`, `edit_file`, `run_command`, `run_checks` |
| `fixer` | Corrige los fallos que encuentran las pruebas (verificación de `/project`) | `list_files`, `read_file`, `write_file`, `edit_file`, `run_command`, `run_checks` |
| `investigador` | Documenta frameworks y APIs antes de programar (lo usa `/project`) | `list_files`, `read_file`, `write_file`, `web_search`, `read_webpage`, `search_library` |

Herramientas disponibles:

| Herramienta | Qué hace |
|---|---|
| `list_files` | Lista los archivos de una carpeta del workspace |
| `read_file` | Lee un archivo de texto |
| `write_file` | Crea o reemplaza un archivo **(pide confirmación)** |
| `edit_file` | Sustituye un texto exacto de un archivo por otro, sin reescribirlo entero; falla si el texto no aparece o aparece varias veces (salvo con `replace_all`). Muestra el cambio **(pide confirmación)** |
| `run_command` | Ejecuta un comando de shell en el workspace, con un límite de 5 minutos **(pide confirmación)** |
| `run_checks` | Ejecuta las mismas comprobaciones que la verificación de `/project` (instalar, compilar, tests) en una carpeta del proyecto y devuelve qué falla con el error literal **(pide confirmación)** |
| `review_visual` | Convierte un `.svg` o `.html` en imagen y un modelo con visión la revisa; el agente recibe sus observaciones y corrige. Máximo 2 revisiones por archivo |
| `web_search` | Busca en internet (DuckDuckGo) y devuelve títulos, URLs y resúmenes |
| `read_webpage` | Lee el texto de una página web pública; si ya está en la biblioteca usa la copia guardada |
| `search_library` | Busca fragmentos en la biblioteca local (tus documentos y las páginas guardadas) |
| `activate_skill` | Activa un skill y devuelve sus instrucciones |
| `read_skill_file` | Lee un archivo de un skill (solo dentro de su carpeta) |
| `run_skill_script` | Ejecuta un script de un skill **(pide confirmación)** |

Límites de `run_command`, aplicados por el programa (no dependen de que el modelo obedezca):

- **Comandos que no terminan:** se rechazan los servidores de desarrollo y modos de vigilancia (`npm run dev`, `npm start`, `vite`, `next dev`, `python -m http.server`, `cargo watch`, `nodemon`...), que solo agotarían el tiempo límite. Para comprobar un proyecto se usa el build y los tests.
- **Llamadas mal formadas:** si un modelo escribe una llamada como texto con cadenas que no son JSON (`r#"..."#` de Rust o `"""..."""` de Python, habitual en modelos de código), el programa las convierte; si aun así no se puede leer, se le devuelve el error al modelo en lugar de dar la tarea por terminada.
- **Repetir un comando que falló:** si un comando falla, el agente no puede repetirlo idéntico hasta que cambie algún archivo (`write_file` o `edit_file`); si agotó el tiempo límite, no puede repetirlo en toda la tarea.

Ejemplos:

```
/agent Crea un script de Python que cuente las palabras de un archivo y pruébalo
/agent textos Escribe un texto de bienvenida para una app de recetas en textos/bienvenida.md
/agent diseno Crea un icono SVG de una cuchara en diseno/cuchara.svg
```

**Confirmaciones.** Antes de escribir un archivo o ejecutar un comando, el agente muestra lo que va a hacer y pregunta:

```
⚠️  Crear 'suma.py' (4 líneas):
    │ def sumar(a, b):
    │ ...
   ¿Permitir? [s]í / [n]o / [t]odo lo que queda:
```

`t` aprueba todas las acciones que quedan de esa tarea (o de todo el proyecto, en `/project`). Si respondes `n`, el agente recibe el rechazo y puede intentar otra cosa.

El agente trabaja por pasos (máximo 25) y termina con un resumen de lo que hizo. El tiempo de cada paso aparece en pantalla.

## Orquestador de proyectos

`/project` reparte un proyecto entre los agentes:

```
/project Una página web para presentar la app de recetas "Sazón": con un logo SVG,
un eslogan, una breve descripción y tres características. El resultado final debe
ser un index.html que use el logo y los textos.
```

1. **Análisis.** Antes de planificar, el orquestador clasifica la petición: el tipo de proyecto (web, programa de línea de comandos, biblioteca, cliente de una API, servicio o API propia, análisis de datos, documentos u otro), el lenguaje, las dependencias externas, qué conviene investigar y qué dudas tiene:

   ```
   🔍 Tipo de proyecto: cliente de una API externa en Python · usa requests, OpenWeatherMap API
   ❓ Antes de planificar, el orquestador tiene estas dudas (Enter: que decida él):
      1. ¿Las temperaturas en grados Celsius o Fahrenheit?
      >
   ```

2. **Preguntas.** Si hay dudas que cambiarían el plan (como máximo 3), las pregunta. Tus respuestas se añaden a la descripción que reciben todos los agentes; con Enter, decide él. Se desactiva con `ask_questions = false`.
3. **Investigación.** Si el proyecto usa frameworks, bibliotecas externas o APIs de terceros, el agente `investigador` lee su documentación oficial antes de programar y escribe una hoja de referencia por tema en `docs/referencia-<tema>.md` (versión e instalación, API mínima, un ejemplo, cómo probarlo, errores típicos). En los proyectos de código se investigan todas las dependencias externas, no solo las que el modelo dice no conocer: un modelo pequeño no sabe bien lo que no sabe. Solo se investigan dependencias: con solo la biblioteca estándar no se investiga nada, aunque el modelo lo proponga. Máximo 3 temas.
4. **Planificación.** El modelo divide el proyecto en las tareas mínimas y asigna cada una al agente adecuado, con las pautas del tipo de proyecto: una web lleva textos y diseño antes del código que los usa; un programa de línea de comandos o una biblioteca, solo código con sus tests (sin logotipo ni textos salvo que los pidas); un cliente de API, un módulo cliente con la clave en una variable de entorno y tests sin red; un análisis de datos, scripts del agente de datos. Las tareas de investigación van primero, y todos los agentes posteriores (también `tests` y `fixer` en la verificación) reciben las hojas de referencia.
5. **Confirmación.** Se muestra el plan y la carpeta del proyecto (`workspace/<nombre>`). Solo se ejecuta si respondes `s`. Si no te convence, responde `n` y reformula la descripción. Si la carpeta ya existe, el programa lo avisa y sugiere cómo continuar ese proyecto en lugar de crear uno nuevo.
6. **Ejecución.** Las tareas se ejecutan en orden. Cada agente recibe la descripción del proyecto, el **handoff** de los agentes anteriores (y la indicación de leer sus archivos) y su propia tarea. No ve las tareas de los demás, para que no haga el trabajo de otros. El handoff de cada agente tiene:
   - **Archivos** creados o modificados. Los anota el programa a partir de las herramientas que se completaron, no el modelo, así que es fiable aunque la tarea falle a medias.
   - **Hecho**, **Decisiones** y **Pendiente**, que el agente escribe al terminar. Los siguientes deben respetar sus decisiones y hacer lo pendiente que les toque.

   Si un agente da su tarea por terminada sin haber escrito ningún archivo (los modelos pequeños a veces describen el trabajo sin hacerlo), se le pide que lo haga. Si a la tercera sigue sin escribir nada, la tarea cuenta como fallida.
7. **Errores.** Si una tarea falla, se pregunta si continuar con las siguientes.
8. **Verificación.** Antes de dar el proyecto por terminado, se comprueba que funciona y se corrigen los fallos (ver abajo).
9. **Informe.** Al final se muestran las tareas completadas con sus archivos, lo que quedó pendiente según los agentes, el resultado de la verificación, el tiempo total y los archivos del proyecto. El resultado también queda en el log de la sesión.
10. **Estado del proyecto.** Lo pedido, el handoff de cada tarea y el resultado de la verificación se guardan en `<proyecto>/.ov-client/estado.json` y, en formato legible, en `estado.md`. Se conservan las 10 últimas ejecuciones. Los agentes no ven esta carpeta ni pueden escribir en ella, y la verificación no la tiene en cuenta.

### Verificación: pruebas → corrección → pruebas

Que los agentes terminen sus tareas no significa que el resultado funcione. Por eso, al terminar, `/project` ejecuta un bucle de verificación de hasta 3 ciclos:

1. **Pruebas:** el agente `tests` detecta el tipo de proyecto, escribe una suite mínima si no hay tests y los ejecuta.
2. **Comprobaciones del programa:** el programa ejecuta las comprobaciones estándar del tipo de proyecto y **decide con su código de salida**, no con lo que diga un agente (un modelo pequeño puede escribir "todo OK" sin haber compilado nada). Si el agente de pruebas declara `ESTADO: FALLOS`, también cuenta como fallo.

   | Proyecto | Comprobaciones |
   |---|---|
   | `package.json` (también en una subcarpeta) | `npm install` si faltan dependencias, `npm run build` si hay script `build`, `CI=true npm test` si hay tests |
   | `Cargo.toml` | `cargo build`, `cargo test` |
   | Python | sintaxis de todos los `.py`; `pytest` (o `unittest` si pytest no está instalado) si hay tests |
   | `go.mod` | `go build ./...`, `go test ./...` |
   | Web estática (HTML sin `package.json`) | que existan todos los archivos locales enlazados con `src` y `href` |

   Un runner que termina bien sin haber ejecutado **ningún test** (`running 0 tests`, `[no test files]`, `Ran 0 tests`) cuenta como fallo: compilar no demuestra que el programa haga lo pedido. También fallan los tests con aserciones de plantilla que pasan siempre (`assert_eq!(1, 1)`, `assert!(true)`, `expect(true).toBe(true)`, `assert True`...).

   Si hay código sin el archivo que define el proyecto (`.jsx`/`.tsx`/`.ts` sin `package.json`, `.rs` sin `Cargo.toml`, `.go` sin `go.mod`), la comprobación falla con "falta package.json" y una explicación de lo que hay que crear, para que el corrector lo haga. Por la misma razón, el planificador pide que la primera tarea de código de un proyecto nuevo cree esa estructura escribiendo sus archivos, no con generadores como `create-react-app`.

3. **Corrección:** si algo falla, el agente `fixer` recibe la **salida literal** del comando que falló (el final, donde aparece el error) y el reporte de pruebas, y aplica la corrección mínima. Después empieza el siguiente ciclo.

El resultado aparece en el informe del proyecto:

```
━━━ VERIFICACIÓN · CICLO 1/3 ━━━
🔎 Comprobaciones del programa:
   $ CI=true npm test
   ❌ Tests (npm test) (1 s)
🛠️  Corrector de fallos (qwen2.5-coder:7b)
━━━ VERIFICACIÓN · CICLO 2/3 ━━━
   ✅ Tests (npm test) (1 s)

✅ VERIFICADO en 2 ciclo(s) (Tests (npm test))
```

- **Si sigue fallando** al agotar los ciclos, el informe dice **"NO PASÓ la verificación: el proyecto no está terminado"**, muestra el último error y sugiere cómo seguir (`/project <carpeta>: <el error>`).
- **Si alguna tarea falló**, la verificación recibe la lista de tareas sin completar, y el informe no dice "VERIFICADO" aunque las comprobaciones pasen: avisa de que el proyecto puede estar incompleto.
- **Sin nada que comprobar** (por ejemplo, un proyecto solo de textos), el informe dice "SIN VERIFICAR".
- Las comprobaciones piden confirmación una vez (con `t` quedan aprobadas junto con el resto del proyecto). `npm install` descarga dependencias de internet.
- También se verifica al continuar un proyecto (`/project <carpeta>: <cambios>`).
- El planificador no asigna tareas a los agentes `tests` y `fixer`: actúan solo en la verificación.
- Los agentes de verificación trabajan sobre el proyecto existente: no pueden ejecutar generadores de proyectos (`create-react-app`, `npm create`, `npm init`, `cargo new`...). El agente `tests` solo puede escribir archivos de tests.

Se configura en `agents.toml`:

```toml
[verification]
enabled = true          # false la desactiva
max_cycles = 3          # entre 1 y 5
tests_agent = "tests"   # agente que escribe y ejecuta las pruebas
fixer_agent = "fixer"   # agente que corrige los fallos
```

## Seguir trabajando en un proyecto existente

Para pedir cambios sobre un proyecto que ya está en `./workspace`, pon el nombre de su carpeta y los cambios, con o sin `:` detrás de la carpeta:

```
/project sazon-app: Añade al final de index.html un pie de página con el correo de contacto
/project sazon-app: Mejora el logo para que el nombre no se superponga al icono y úsalo más grande en la cabecera
```

1. El programa lee los archivos de la carpeta y se los muestra al orquestador, con el inicio de cada uno. Si el proyecto tiene **estado guardado** (`.ov-client/estado.json`), le añade el historial: qué se pidió antes, qué hizo cada agente y con qué archivos, sus decisiones y, de la última ejecución, lo que quedó pendiente y el último error. El historial también llega a los agentes y a la verificación, y está limitado a unos 4.000 caracteres (si no cabe, se descartan primero las ejecuciones más antiguas).
2. El orquestador planifica **solo las tareas necesarias para esos cambios** (puede ser una sola) y dice en cada una qué archivos existentes hay que modificar.
3. Se muestra el plan (`=== PLAN DE CAMBIOS ===`) y, si lo confirmas, se ejecuta dentro de esa misma carpeta.
4. Cada agente recibe la lista de archivos del proyecto y la indicación de leer los que deba modificar antes de empezar, y de conservar lo que no haya que cambiar.

Cómo se interpreta lo que escribes:

- Si la **primera palabra** es el nombre de una carpeta de `./workspace`, se continúa ese proyecto (`/project sazon-app Añade un pie`).
- Si lo que va antes de `:` es **una sola palabra**, se trata como el nombre de una carpeta. Si esa carpeta no existe, el programa lo avisa y lista los proyectos que hay.
- Si describes un proyecto nuevo y el orquestador le da el nombre de una carpeta que ya existe, te pregunta si quieres aplicar la petición a ese proyecto o crear uno nuevo en otra carpeta (`<nombre>-2`). Nunca mezcla los archivos sin preguntar.
- Las rutas de las tareas son relativas a la carpeta del proyecto. Si un agente intenta escribir `<carpeta>/index.html`, se le pide que escriba `index.html`, para que no se cree una subcarpeta con el mismo nombre.
- Si hay espacios antes del primer `:`, es un **proyecto nuevo**. Así, `/project Una web de recetas: con logo y textos` sigue creando un proyecto nuevo.
- `/project` sin nada más muestra cómo se usa y los proyectos que hay en `./workspace`.

Para un cambio pequeño en un solo archivo, también puedes usar directamente un agente, indicando la ruta desde `workspace/`. Es más rápido porque no hay planificación:

```
/agent codigo En sazon-app/index.html cambia el color del botón por el color primario de css/styles.css
```

Si la tarea nombra un proyecto de `./workspace` (`/agent codigo revisa frases-motivacionales y añade un botón`), el agente trabaja **dentro de ese proyecto**: recibe su lista de archivos y su historial, con la indicación de leer antes de modificar y de no crear un proyecto nuevo. Si no nombra ninguno, trabaja en `./workspace`.

Si el agente contesta describiendo lo que va a hacer ("Plan: 1. listar archivos…") sin usar ninguna herramienta, se le pide que actúe (hasta dos veces). Al terminar se listan los archivos que creó o modificó.

Recomendaciones:

- **Cambios concretos.** Los modelos pequeños cumplen mejor "añade un pie de página con el correo X" que "mejora la página".
- **Revisa el plan antes de confirmarlo.** Si el orquestador propone rehacer archivos que no hacía falta tocar, responde `n` y concreta más los cambios.
- **Consulta el resultado** abriendo los archivos en `workspace/<proyecto>/` (por ejemplo, `index.html` en el navegador).

## Configuración: agents.toml

`agents.toml` define los agentes y las opciones del chat, el orquestador, la visión, la biblioteca y los skills. Los cambios se aplican sin reiniciar el programa. Si el archivo no existe, se usa la configuración incluida en el programa. Los consejos se configuran aparte, en `councils.toml` (ver [Consejo](#consejo-debatir-una-idea-desde-varios-roles)).

```toml
# Chat normal: búsqueda en internet automática
[chat]
web_tools = true

# Búsqueda por significado en la biblioteca (opcional; estos son los valores por defecto)
[library]
embedding_model = "nomic-embed-text"
min_similarity = 0.55

# Modelo que revisa y redacta skills (opcional; por defecto, el del orquestador)
[skills]
model = "gemma4:12b"
think = false

# Bucle de verificación de /project (ver Orquestador de proyectos)
[verification]
max_cycles = 3

# Modelo que analiza y planifica /project
[orchestrator]
model = "batiai/gemma4-e4b:q4"
think = false
ask_questions = true            # preguntar las dudas antes de planificar
research_agent = "investigador" # "" desactiva la investigación

# Modelo con visión para /image y review_visual
[vision]
model = "gemma4:12b"
think = false

[[agent]]
id = "textos"                     # nombre para /agent textos ...
name = "Agente de textos"         # nombre que se muestra
description = "Redacta contenidos..."   # el orquestador lo usa para repartir tareas
model = "batiai/gemma4-e4b:q4"    # si se omite, usa el modelo del chat
think = false                     # false desactiva el razonamiento previo (mucho más rápido)
tools = ["list_files", "read_file", "write_file"]
prompt = """
Eres un redactor profesional...
"""
```

- **Añadir un agente:** agrega otro bloque `[[agent]]` con un `id` nuevo. El orquestador lo tendrá en cuenta automáticamente gracias a su `description`.
- **Agente por defecto:** el primero de la lista es el que usa `/agent <tarea>` sin `id`.
- **Reglas comunes:** las instrucciones sobre cómo usar las herramientas y el workspace se añaden automáticamente al `prompt` de cada agente.
- **Validación:** si hay un error (una herramienta que no existe, un `id` repetido o con espacios), el programa indica cuál es. Antes de ejecutar, comprueba que los modelos estén instalados.

## Elegir modelos para cada rol: /set_agents

`/set_agents` evalúa tus modelos locales y te ayuda a decidir cuál usar en cada rol:

1. Lista los modelos instalados y omite los que están en la nube y los que no caben en la RAM. Eliges cuáles evaluar (Enter = todos).
2. Cada modelo pasa 6 pruebas cortas que se califican automáticamente:

   | Prueba | Qué comprueba |
   |---|---|
   | Herramientas | Llama correctamente a `write_file` |
   | Código | Escribe una función de Python que pasa 4 tests al ejecutarla |
   | Textos | Sigue una instrucción precisa en español (exactamente 3 viñetas) |
   | Diseño | Genera un SVG válido con `viewBox`, el color y el texto pedidos |
   | Planificación | Devuelve un plan de proyecto válido en JSON |
   | Visión | Lee un número y un color de una imagen (solo modelos con visión) |

   También mide la velocidad (tokens por segundo) y el tiempo de carga, con una petición corta que se envía sola al cargar el modelo. Después las 6 pruebas se piden **a la vez** (hasta 4 simultáneas): un servidor que atiende varias peticiones (ov-serve con `--parallel`, u Ollama con `OLLAMA_NUM_PARALLEL`) las genera juntas, y si no puede las pone en cola. Con `batiai/gemma4-e4b:q4` en ov-serve, las pruebas bajaron de 147 s a ~100 s. Los modelos se evalúan uno detrás de otro, y cada uno se descarga de la memoria al terminar sus pruebas.
3. Para cada rol muestra los modelos ordenados (primero los que superan las pruebas del rol y, entre ellos, los más rápidos) y recomienda uno. Pulsa Enter para aceptar, un número para elegir otro o `k` para mantener el actual.
4. Muestra los cambios y, si confirmas, actualiza solo `model` y `think` en `agents.toml`, conservando comentarios e instrucciones. La versión anterior queda en `agents.toml.bak`.

Cada prueba se ejecuta una sola vez, así que los resultados sirven para descartar modelos que no pueden hacer algo, no para comparar diferencias finas de calidad.

## Rendimiento en CPU

Medidas en un equipo sin GPU dedicada, con 8 núcleos y 24 GB de RAM.

**Contexto de los agentes.** Si no se indica, Ollama carga los modelos con un contexto de 4096 tokens. El prompt de un agente (instrucciones, herramientas, la tarea y los archivos que lee) no cabe: Ollama recorta el principio, que es donde están las instrucciones, y corta la respuesta al llenarse (una llamada a `write_file` queda a medias). Por eso los agentes, el análisis y la planificación piden 16 384 tokens, o el máximo del modelo si es menor. El valor es fijo por modelo, así Ollama no recarga el modelo entre pasos. Con 16 384 tokens, la memoria extra es de ~1 GB para `qwen2.5-coder:7b` y ~2 GB para `llama3.1:8b`.

**Tiempo por paso de un agente** (modelo ya cargado, respuesta corta):

| Modelo | Tiempo |
|---|---|
| `batiai/gemma4-e4b:q4`, `think = false` | ~5 s |
| `llama3.1:8b` | ~8 s |
| `gemma4:12b`, `think = false` | ~12 s |
| `gemma4:12b` con razonamiento | 2 a 6 minutos |

**Tareas completas:**

| Tarea | Tiempo medido |
|---|---|
| Leer el texto que recibe el modelo antes de responder | ~55 tokens por segundo (un historial de 17.000 caracteres, casi 1 minuto) |
| `/project` de 3 tareas | ~9 minutos |
| `/council` de 5 miembros con una ronda de debate | ~21 minutos |
| `/data` con una pregunta sobre un extracto | ~5 minutos |
| `/image` con `gemma4:12b` | 40 segundos a 2 minutos |
| `/audio` (whisper `small`) | 8,4 minutos de audio en 140 segundos |
| OCR de un PDF escaneado | unos segundos por página |

- Los pasos que escriben archivos largos tardan más (de 20 s a 3 minutos).
- Desactivar el razonamiento (`think = false`) es lo que más acelera los modelos que lo tienen.
- Si varios agentes usan el mismo modelo, no hay que cargar otro en memoria al pasar de uno a otro.
- Evita ejecutar dos cosas pesadas a la vez (por ejemplo, transcribir audio mientras el modelo genera): compiten por la CPU y ambas tardan varias veces más.

## Estructura del proyecto

```
src/
├── main.rs          # Bucle principal y despacho de comandos
├── cli.rs           # Sesión de chat, selección de modelo y comandos de agentes
├── ollama.rs        # Cliente de la API de Ollama (chat, herramientas, métricas)
├── rag.rs           # Extracción de texto de documentos y búsqueda TF-IDF
├── ocr.rs           # OCR con tesseract para PDF escaneados e imágenes
├── export.rs        # /export: Markdown a Word, PDF, ODT o HTML
├── data.rs          # /data: lectura de CSV, Excel y OFX, y perfil de las tablas
├── audio.rs         # /audio: instalación de whisper.cpp y transcripción
├── library.rs       # Biblioteca: documentos y páginas guardadas entre sesiones
├── web_scraper.rs   # Lectura de páginas web, Wikipedia y búsqueda en DuckDuckGo
├── browser.rs       # Firefox sin ventana (WebDriver BiDi) para páginas con JavaScript
├── persistence.rs   # Guardado y carga de conversaciones
├── chat_log.rs      # Log de la sesión (chat_logs/)
├── memory.rs        # Memoria entre sesiones (/remember, /memory, /forget)
├── agent.rs         # Agentes: configuración y bucle de herramientas
├── tools.rs         # Herramientas y límites del workspace
├── vision.rs        # review_visual: renderizado y revisión con un modelo de visión
├── orchestrator.rs  # Planificación y ejecución de /project
├── verify.rs        # Verificación de /project: comprobaciones y bucle pruebas → corrección
├── benchmark.rs     # Pruebas y recomendaciones de /set_agents
├── council.rs       # Consejo (/council): roles, debate y síntesis
├── skills.rs        # Skills: carga, validación, herramientas y registro de confianza
└── skill_review.rs  # Revisión de seguridad de skills descargados
agents.toml          # Configuración de agentes, chat, visión, biblioteca y skills
councils.toml        # Consejos y sus miembros
```

Carpetas y archivos de datos (todos en `.gitignore`; se crean cuando se usan):

```
doc_input/           # Tus documentos para la biblioteca (/load)
library/             # Biblioteca: texto de documentos, páginas y transcripciones, y sus vectores
workspace/           # Carpeta de trabajo de los agentes y proyectos
├── council/         # Informes de /council
├── data/            # CSV preparados, scripts y gráficos de /data
├── audio/           # Transcripciones de /audio
└── exports/         # Respuestas exportadas con /export last
skills/              # Skills instalados y creados
chat_logs/           # Logs de cada sesión
conversaciones/      # Conversaciones guardadas (/save)
memory.json          # Memoria entre sesiones (/remember)
.venv-data/          # Entorno de Python de /data setup
.whisper/            # whisper.cpp y su modelo (/audio setup)
```

Para ejecutar los tests: `cargo test`.

## Limitaciones conocidas

- **Proyectos grandes:** al continuar un proyecto, el orquestador ve solo el inicio de cada archivo (unos 12.000 caracteres en total), así que en proyectos con muchos archivos puede no ver todo el contexto.
- **Calidad con modelos pequeños:** en CPU conviene usar modelos pequeños, que a veces ignoran instrucciones o producen diseños sencillos. La revisión visual ayuda, pero no lo resuelve del todo.
- **Búsqueda por significado aproximada:** con `nomic-embed-text` y documentos en otro idioma, algunas preguntas sin relación pueden superar el umbral (el modelo de `/RAG_only` responde entonces que no encontró la información).
- **OCR:** la calidad depende de la nitidez del escaneo y de que el idioma esté instalado en tesseract.
- **Páginas con JavaScript:** se leen con Firefox si está instalado; sin Firefox, esas páginas devuelven poco o ningún texto. Las páginas que requieren iniciar sesión o resolver un captcha no se pueden leer.
- **Búsqueda web:** depende de que DuckDuckGo no bloquee las consultas; con muchas búsquedas seguidas puede bloquearlas durante un rato. Configurar Brave Search como alternativa evita quedarse sin búsqueda.
- **Ejecución secuencial:** los agentes trabajan uno tras otro, no en paralelo.
- **Cifras de los modelos:** fuera de `/data` (que calcula con Python), los modelos pueden inventar datos; el consejo los marca como supuestos, pero conviene comprobarlos.

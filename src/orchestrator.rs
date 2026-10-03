use anyhow::{bail, Context, Result};
use colored::*;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::agent::{Agent, AgentsConfig};
use crate::ollama::{AgentMessage, OllamaClient};
use crate::tools::{Approver, Workspace};

const MAX_TASKS: usize = 8;
/// Al continuar un proyecto, el planificador ve el inicio de cada archivo hasta este total
const MAX_PREVIEW_CHARS_PER_FILE: usize = 600;
const MAX_OVERVIEW_CHARS: usize = 12_000;

const PLANNER_PROMPT: &str = "Eres el director de un equipo de agentes de IA. Divides el proyecto del usuario en tareas \
concretas y asignas cada una al agente adecuado. Recibes un análisis previo con el tipo de proyecto y unas pautas para ese tipo: síguelas.

Reglas:
- Crea las tareas mínimas necesarias (normalmente entre 1 y 5). No añadas tareas ni archivos que el usuario no pidió \
ni que el tipo de proyecto no necesite.
- Asigna cada tarea a un único agente de la lista, según su especialidad. No hace falta usar a todos los agentes.
- Cada tarea debe entenderse por sí sola: indica qué hacer y qué archivos crear o modificar, con rutas relativas exactas \
(respetando mayúsculas: Cargo.toml, package.json).
- Ordena las tareas para que lo que otras necesitan se haga antes, y cuando una tarea dependa de otra, indica en qué \
archivos está ese trabajo previo y cómo usarlo.
- En un proyecto de código nuevo con archivo de proyecto (Cargo.toml, package.json, go.mod...), la primera tarea de código \
crea la estructura escribiendo sus archivos, nunca con generadores interactivos (create-react-app, npm create, cargo new).
- Si el usuario pide tests, van en la misma tarea que el código que prueban.
- 'carpeta' es un nombre corto para la carpeta del proyecto, en minúsculas y con guiones (p. ej. sincronizador-carpetas).
- Las rutas de las tareas son relativas a la carpeta del proyecto: no las empieces por el nombre de la carpeta \
(escribe 'index.html', no '<carpeta>/index.html').
- Escribe las tareas en español.";

const ANALYSIS_PROMPT: &str = "Analizas la petición de un proyecto de software antes de planificarlo. Responde en JSON:
- tipo: web (página o aplicación web), cli (programa de línea de comandos o script), biblioteca, cliente_api (programa que \
consume una API externa), servicio_api (servidor o API propia), datos (análisis de datos o informes con cifras), documentos \
(textos o contenidos sin código), otro.
- lenguaje: lenguaje principal; vacío si no hay código.
- dependencias: frameworks, bibliotecas externas y APIs de terceros que usará el proyecto. No incluyas el lenguaje ni su \
biblioteca estándar. Si el usuario pide no usar dependencias externas, lista vacía.
- investigar: de esas dependencias, las que conviene consultar en la documentación oficial antes de programar (versiones \
recientes, APIs de terceros, frameworks que cambian a menudo), cada una con el motivo.
- preguntas: como máximo 3 dudas cuya respuesta cambiaría el plan y que no se pueden decidir con un valor razonable por \
defecto. Nunca preguntes algo que la petición ya responde; antes de incluir una pregunta, comprueba que la respuesta no \
está en el texto. Si la petición es clara, lista vacía. No preguntes detalles que puedas decidir tú.";

/// Tipos de proyecto que distingue el análisis, con las pautas de planificación de cada uno.
const PROJECT_KINDS: [(&str, &str, &str); 8] = [
    ("web", "página o aplicación web",
     "Si la web necesita contenidos, logotipo o estilos, crea antes esas tareas (textos, diseño) y después el código que los \
      integra, indicando sus rutas (p. ej. 'muestra el logo con <img src=diseno/logo.svg>'). Una web estática: index.html, CSS y JS. \
      Con framework (React, Vue...): primero la estructura (package.json con scripts build y test, index.html, punto de entrada)."),
    ("cli", "programa de línea de comandos",
     "Solo agentes de código: sin logotipo, estilos ni textos de marketing salvo que el usuario los pida. La lógica va en un \
      módulo o biblioteca propia (en Rust, src/lib.rs, con Cargo.toml en la raíz de la carpeta) con sus tests, y el programa \
      principal solo lee los argumentos y la llama. \
      Suele bastar con 1 o 2 tareas: estructura + lógica con tests, y la interfaz de línea de comandos."),
    ("biblioteca", "biblioteca",
     "Solo agentes de código: la API pública con su documentación en el código y sus tests. Sin diseño ni textos salvo que se \
      pidan. Suele bastar con 1 o 2 tareas."),
    ("cliente_api", "cliente de una API externa",
     "Código: un módulo cliente que encapsula las llamadas (URL base, autenticación leída de una variable de entorno, nunca \
      claves en el código, manejo de errores HTTP), tests que no dependan de la red (respuestas simuladas o datos de ejemplo), \
      y la interfaz que lo usa. Las tareas de código deben seguir la documentación de referencia de la API."),
    ("servicio_api", "servicio o API propia",
     "Código: estructura, rutas o endpoints y su lógica, y tests que prueben los endpoints sin arrancar un servidor que se quede \
      escuchando. Documenta los endpoints en un README solo si se pide."),
    ("datos", "análisis de datos",
     "Asigna el trabajo al agente de datos: scripts de Python que lean los datos y calculen los resultados; cualquier informe usa \
      las cifras que imprimen esos scripts. Sin diseño ni textos de marketing. Suele bastar con 1 o 2 tareas."),
    ("documentos", "documentos o contenidos",
     "Asigna el trabajo al agente de textos (y al de diseño solo si se piden elementos gráficos). Sin tareas de código salvo que se pidan."),
    ("otro", "proyecto",
     "Elige los agentes según lo que pida el usuario, sin añadir tareas que no sean necesarias."),
];

/// Tipos de proyecto de código en los que las dependencias externas se investigan siempre.
const CODE_KINDS: [&str; 5] = ["web", "cli", "biblioteca", "cliente_api", "servicio_api"];
const MAX_QUESTIONS: usize = 3;
const MAX_RESEARCH_TOPICS: usize = 3;
/// Hojas de referencia que escribe el investigador (docs/referencia-<tema>.md)
const REFERENCE_DIR: &str = "docs";
const REFERENCE_PREFIX: &str = "referencia-";

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ResearchTopic {
    #[serde(rename = "tema")]
    pub topic: String,
    #[serde(rename = "motivo", default)]
    pub reason: String,
}

/// Resultado del análisis previo a la planificación.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Analysis {
    #[serde(rename = "tipo")]
    pub kind: String,
    #[serde(rename = "lenguaje", default)]
    pub language: String,
    #[serde(rename = "dependencias", default)]
    pub dependencies: Vec<String>,
    #[serde(rename = "investigar", default)]
    pub research: Vec<ResearchTopic>,
    #[serde(rename = "preguntas", default)]
    pub questions: Vec<String>,
}

impl Analysis {
    /// Análisis sin dependencias, investigación ni preguntas.
    pub fn of_kind(kind: &str, language: &str) -> Self {
        Self { kind: kind.into(), language: language.into(), dependencies: Vec::new(), research: Vec::new(), questions: Vec::new() }
    }

    fn kind_entry(&self) -> (&'static str, &'static str, &'static str) {
        PROJECT_KINDS.iter().copied().find(|(id, _, _)| *id == self.kind).unwrap_or(PROJECT_KINDS[PROJECT_KINDS.len() - 1])
    }

    pub fn kind_label(&self) -> &'static str {
        self.kind_entry().1
    }

    /// Dudas para el usuario, sin vacías y como máximo MAX_QUESTIONS.
    pub fn questions(&self) -> Vec<String> {
        self.questions.iter().map(|q| q.trim().to_string()).filter(|q| !q.is_empty()).take(MAX_QUESTIONS).collect()
    }

    /// Temas que se investigarán antes de programar. No depende solo del modelo (uno pequeño no sabe
    /// bien lo que no sabe): en proyectos de código se investigan también todas las dependencias externas.
    /// Y solo se investigan dependencias: un tema suelto ("bibliotecas de sincronización") en un proyecto
    /// sin dependencias externas no aporta nada.
    pub fn research_topics(&self) -> Vec<ResearchTopic> {
        let related = |a: &str, b: &str| { let (a, b) = (a.trim().to_lowercase(), b.trim().to_lowercase()); a.contains(&b) || b.contains(&a) };
        let mut topics: Vec<ResearchTopic> = Vec::new();
        let proposed = self.research.iter().filter(|t| self.dependencies.iter().any(|d| !d.trim().is_empty() && related(&t.topic, d))).cloned();
        let forced = CODE_KINDS.contains(&self.kind.as_str()).then_some(&self.dependencies).into_iter().flatten()
            .map(|d| ResearchTopic { topic: d.clone(), reason: "dependencia externa del proyecto".into() });
        for topic in proposed.chain(forced) {
            let name = topic.topic.trim().to_lowercase();
            let duplicate = topics.iter().any(|t| related(&t.topic, &name));
            if !name.is_empty() && !duplicate && !is_standard_library(&name, &self.language) {
                topics.push(ResearchTopic { topic: topic.topic.trim().to_string(), reason: topic.reason });
            }
        }
        topics.truncate(MAX_RESEARCH_TOPICS);
        topics
    }
}

/// El lenguaje o su biblioteca estándar no necesitan investigación.
fn is_standard_library(topic: &str, language: &str) -> bool {
    let pattern = regex::Regex::new(r"(?i)\bstd\b|stdlib|est[aá]ndar|standard").unwrap();
    pattern.is_match(topic) || (!language.trim().is_empty() && topic.eq_ignore_ascii_case(language.trim()))
}

fn analysis_schema() -> Value {
    let kinds: Vec<&str> = PROJECT_KINDS.iter().map(|(id, _, _)| *id).collect();
    json!({
        "type": "object",
        "properties": {
            "tipo": { "type": "string", "enum": kinds },
            "lenguaje": { "type": "string" },
            "dependencias": { "type": "array", "items": { "type": "string" } },
            "investigar": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": { "tema": { "type": "string" }, "motivo": { "type": "string" } },
                    "required": ["tema", "motivo"],
                },
            },
            "preguntas": { "type": "array", "items": { "type": "string" } },
        },
        "required": ["tipo", "lenguaje", "dependencias", "investigar", "preguntas"],
    })
}

/// Primer paso del orquestador: qué tipo de proyecto es, qué tecnologías usa, qué investigar y qué preguntar.
pub async fn analyze(client: &OllamaClient, model: &str, think: Option<bool>, description: &str, existing: Option<&ProjectSnapshot>) -> Result<Analysis> {
    let request = match existing {
        None => format!("Proyecto nuevo:\n{}", description),
        Some(project) => format!("Cambios en un proyecto existente (archivos: {}):\n{}{}", project.files.join(", "), description,
            history_section(project.history.as_deref())),
    };
    let messages = vec![AgentMessage::new("system", ANALYSIS_PROMPT), AgentMessage::new("user", request)];
    let reply = client.chat_once(model, &messages, &[], think, Some(&analysis_schema())).await?;
    serde_json::from_str(reply.content.trim())
        .with_context(|| format!("El análisis no es un JSON válido: {}", reply.content.chars().take(200).collect::<String>()))
}

/// Añade a la descripción las respuestas del usuario a las dudas del análisis.
pub fn with_clarifications(description: &str, answers: &[(String, String)]) -> String {
    if answers.is_empty() {
        return description.to_string();
    }
    let lines: Vec<String> = answers.iter()
        .map(|(q, a)| format!("- {} → {}", q, if a.trim().is_empty() { "(decide tú con un valor razonable)" } else { a.trim() }))
        .collect();
    format!("{}\n\nAclaraciones del usuario:\n{}", description, lines.join("\n"))
}

/// Ruta de la hoja de referencia de un tema.
fn reference_path(topic: &str) -> String {
    format!("{}/{}{}.md", REFERENCE_DIR, REFERENCE_PREFIX, slugify(topic))
}

fn research_task(topic: &ResearchTopic) -> String {
    format!(
        "Investiga {} ({}) y escribe la hoja de referencia {} para los agentes que programarán el proyecto. \
         Busca primero con search_library por si ya está guardada; si no, usa web_search y lee la documentación oficial con \
         read_webpage. La hoja debe contener: 1) versión actual y cómo se instala o declara la dependencia; 2) la API mínima \
         que necesita este proyecto, con los nombres y firmas exactos; 3) un ejemplo corto y completo; 4) cómo se prueba \
         (tests, respuestas simuladas sin red); 5) errores típicos. Copia firmas y ejemplos de la documentación, no los \
         inventes, e indica la URL de cada fuente.",
        topic.topic, topic.reason.trim(), reference_path(&topic.topic)
    )
}

fn is_reference_path(path: &str) -> bool {
    let path = path.trim().trim_start_matches("./");
    path.strip_prefix(REFERENCE_DIR).and_then(|p| p.strip_prefix('/'))
        .is_some_and(|name| name.starts_with(REFERENCE_PREFIX) && name.ends_with(".md") && !name.contains('/'))
}

const REFERENCE_ONLY_MESSAGE: &str = "El investigador solo puede escribir la hoja de referencia, en la ruta exacta que indica \
la tarea (docs/referencia-<tema>.md)";

/// Hojas de referencia que existen en el proyecto (rutas relativas).
pub fn reference_files(root: &std::path::Path) -> Vec<String> {
    let mut files: Vec<String> = std::fs::read_dir(root.join(REFERENCE_DIR)).into_iter().flatten().flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|name| name.starts_with(REFERENCE_PREFIX) && name.ends_with(".md"))
        .map(|name| format!("{}/{}", REFERENCE_DIR, name))
        .collect();
    files.sort();
    files
}

/// Contenido de las hojas de referencia, recortado, para el agente que corrige fallos.
pub fn reference_notes(root: &std::path::Path, max_chars: usize) -> Option<String> {
    let files = reference_files(root);
    let per_file = max_chars / files.len().max(1);
    let notes: Vec<String> = files.iter()
        .filter_map(|f| std::fs::read_to_string(root.join(f)).ok().map(|text| {
            let cut: String = text.chars().take(per_file).collect();
            format!("### {}\n{}{}", f, cut, if cut.len() < text.len() { "\n[...]" } else { "" })
        }))
        .collect();
    (!notes.is_empty()).then(|| notes.join("\n\n"))
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PlannedTask {
    #[serde(rename = "agente")]
    pub agent: String,
    #[serde(rename = "tarea")]
    pub task: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub folder: String,
    pub tasks: Vec<PlannedTask>,
    /// Archivos que ya había en la carpeta si se continúa un proyecto (vacío si es nuevo)
    pub existing_files: Vec<String>,
}

/// Estado de un proyecto existente: sus archivos y un extracto de cada uno para el planificador.
pub struct ProjectSnapshot {
    pub folder: String,
    pub files: Vec<String>,
    overview: String,
    /// Historial de los /project anteriores en la carpeta (project_state), si lo hay
    pub history: Option<String>,
}

/// Lee los archivos de la carpeta de un proyecto existente.
pub fn snapshot(folder: &str, workspace: &Workspace) -> Result<ProjectSnapshot> {
    let (files, _) = workspace.files(".")?;
    if files.is_empty() {
        bail!("La carpeta '{}' está vacía", folder);
    }
    let mut overview = String::new();
    for file in &files {
        if overview.chars().count() >= MAX_OVERVIEW_CHARS {
            overview.push_str(&format!("\n### {}\n(contenido omitido)\n", file));
            continue;
        }
        let preview = match std::fs::read_to_string(workspace.root().join(file)) {
            Ok(text) if text.chars().count() > MAX_PREVIEW_CHARS_PER_FILE => {
                format!("{}\n... [continúa]", text.chars().take(MAX_PREVIEW_CHARS_PER_FILE).collect::<String>())
            }
            Ok(text) => text,
            Err(_) => "(archivo binario)".to_string(),
        };
        overview.push_str(&format!("\n### {}\n{}\n", file, preview));
    }
    let history = crate::project_state::load(workspace.root()).history();
    Ok(ProjectSnapshot { folder: folder.to_string(), files, overview, history })
}

/// Historial del proyecto para los prompts, o nada si es la primera vez que se trabaja en él.
pub fn history_section(history: Option<&str>) -> String {
    match history {
        Some(history) => format!(
            "\n\nHISTORIAL DEL PROYECTO (lo que se pidió e hizo antes en esta carpeta; ✅ completada, ❌ no completada):\n{}",
            history),
        None => String::new(),
    }
}

/// Proyecto de `projects` que se menciona en el texto ("revisa frases-motivacionales y...",
/// "en sazon-app/index.html..."). Si se mencionan varios, el primero que aparece.
pub fn mentioned_project(text: &str, projects: &[String]) -> Option<String> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '_'))
        .find(|word| projects.iter().any(|p| p == word))
        .map(String::from)
}

/// Instrucciones para un agente que trabaja dentro de un proyecto existente (/agent).
pub fn existing_project_briefing(project: &ProjectSnapshot, task: &str) -> String {
    const MAX_FILES: usize = 80;
    let mut files: Vec<&str> = project.files.iter().take(MAX_FILES).map(String::as_str).collect();
    let more = project.files.len().saturating_sub(MAX_FILES);
    let extra = if more > 0 { format!("\n(y {} archivos más)", more) } else { String::new() };
    files.sort();
    format!(
        "Trabajas en el proyecto existente '{}'. Las rutas son relativas a su carpeta: escribe 'index.html', no '{}/index.html'.\n\n\
         Archivos actuales:\n{}{}{}\n\n\
         Antes de modificar un archivo, léelo con read_file y conserva lo que no haya que cambiar (para cambios pequeños usa \
         edit_file). No crees un proyecto nuevo ni cambies de tecnología.\n\nTAREA:\n{}",
        project.folder, project.folder, files.join("\n"), extra, history_section(project.history.as_deref()), task
    )
}

/// Proyecto existente al que se refiere la petición: "carpeta: cambios", o "carpeta cambios" si la
/// primera palabra es el nombre de una carpeta de `projects`.
pub fn split_project_reference<'a>(input: &'a str, projects: &[String]) -> Option<(&'a str, &'a str)> {
    if let Some(found) = split_folder_prefix(input) {
        return Some(found);
    }
    let input = input.trim();
    let (first, rest) = input.split_once(char::is_whitespace)?;
    let folder = first.trim_end_matches(['/', ',', '.']);
    let rest = rest.trim();
    (!rest.is_empty() && projects.iter().any(|p| p == folder)).then_some((folder, rest))
}

/// Regla de escritura de /project: las rutas son relativas a la carpeta del proyecto, así que
/// "<carpeta>/index.html" crearía una subcarpeta con el mismo nombre (salvo que ya exista).
pub fn without_folder_prefix(root: std::path::PathBuf, folder: String) -> impl Fn(&str) -> Option<String> + Send + Sync + 'static {
    move |path| {
        let path = path.trim().trim_start_matches("./");
        let rest = path.strip_prefix(&format!("{}/", folder))?;
        if root.join(&folder).is_dir() {
            return None;
        }
        Some(format!("Las rutas son relativas a la carpeta del proyecto '{}': escribe '{}' en lugar de '{}'", folder, rest, path))
    }
}

/// "carpeta: cambios" → Some((carpeta, cambios)) si lo anterior a ':' es una sola palabra.
/// Así una descripción de proyecto nuevo que contenga ':' no se confunde con una carpeta.
pub fn split_folder_prefix(input: &str) -> Option<(&str, &str)> {
    let (folder, changes) = input.split_once(':')?;
    let folder = folder.trim().trim_end_matches('/');
    let changes = changes.trim();
    if folder.is_empty() || folder.contains(char::is_whitespace) || changes.is_empty() {
        return None;
    }
    Some((folder, changes))
}

#[derive(Deserialize)]
struct RawPlan {
    #[serde(rename = "carpeta", default)]
    folder: String,
    #[serde(rename = "tareas")]
    tasks: Vec<PlannedTask>,
}

pub struct TaskOutcome {
    pub agent_name: String,
    pub task: String,
    pub result: Result<String>,
    /// Lo que el agente deja al resto del equipo: archivos, decisiones y pendientes
    pub handoff: crate::handoff::Handoff,
}

/// Esquema JSON que obliga al modelo a devolver un plan con agentes existentes.
fn plan_schema(agents: &[Agent]) -> Value {
    let ids: Vec<&str> = agents.iter().map(|a| a.id.as_str()).collect();
    json!({
        "type": "object",
        "properties": {
            "carpeta": { "type": "string" },
            "tareas": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "agente": { "type": "string", "enum": ids },
                        "tarea": { "type": "string" },
                    },
                    "required": ["agente", "tarea"],
                },
            },
        },
        "required": ["carpeta", "tareas"],
    })
}

fn parse_plan(text: &str, agents: &[Agent]) -> Result<Plan> {
    let raw: RawPlan = serde_json::from_str(text.trim())
        .with_context(|| format!("El plan no es un JSON válido: {}", text.chars().take(200).collect::<String>()))?;
    let tasks: Vec<PlannedTask> = raw.tasks.into_iter().filter(|t| !t.task.trim().is_empty()).collect();
    if tasks.is_empty() {
        bail!("El plan no contiene tareas");
    }
    if tasks.len() > MAX_TASKS {
        bail!("El plan tiene {} tareas; el máximo es {}. Describe un proyecto más acotado.", tasks.len(), MAX_TASKS);
    }
    if let Some(t) = tasks.iter().find(|t| !agents.iter().any(|a| a.id == t.agent)) {
        bail!("El plan asigna una tarea a un agente que no existe: '{}'", t.agent);
    }
    let folder = slugify(&raw.folder);
    Ok(Plan { folder: if folder.is_empty() { "proyecto".to_string() } else { folder }, tasks, existing_files: Vec::new() })
}

/// Convierte un texto en un nombre de carpeta seguro: minúsculas, sin acentos, con guiones.
pub(crate) fn slugify(text: &str) -> String {
    let mut slug = String::new();
    for c in text.to_lowercase().chars() {
        let c = match c {
            'á' | 'à' | 'â' | 'ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ñ' => 'n',
            'ç' => 'c',
            c => c,
        };
        if c.is_ascii_alphanumeric() {
            slug.push(c);
        } else if !slug.ends_with('-') && !slug.is_empty() {
            slug.push('-');
        }
    }
    slug.trim_end_matches('-').chars().take(50).collect::<String>().trim_end_matches('-').to_string()
}

/// Pide al modelo del orquestador que divida el proyecto en tareas para los agentes.
/// `existing`: si se continúa un proyecto, su estado actual; el plan usará su carpeta.
pub async fn plan(
    client: &OllamaClient,
    config: &AgentsConfig,
    model: &str,
    think: Option<bool>,
    description: &str,
    analysis: &Analysis,
    existing: Option<&ProjectSnapshot>,
) -> Result<Plan> {
    // Los agentes de verificación (pruebas y corrección) actúan al final y el investigador lo decide
    // el programa a partir del análisis: el planificador no les asigna tareas
    let research_agent = config.agents.iter().find(|a| a.id == config.orchestrator.research_agent);
    let agents: Vec<Agent> = config.agents.iter()
        .filter(|a| !config.verification.is_verification_agent(&a.id) && Some(a.id.as_str()) != research_agent.map(|r| r.id.as_str()))
        .cloned().collect();
    let research: Vec<ResearchTopic> = match research_agent {
        Some(_) => analysis.research_topics().into_iter()
            .filter(|t| !existing.is_some_and(|p| p.files.contains(&reference_path(&t.topic))))
            .collect(),
        None => Vec::new(),
    };
    let team: String = agents.iter()
        .map(|a| format!("- {}: {}. {}", a.id, a.name, a.description))
        .collect::<Vec<_>>()
        .join("\n");
    let team = if config.verification.enabled {
        format!("{}\n\nAl terminar, el sistema verificará automáticamente el proyecto (instalación, compilación y tests) \
                 y corregirá los fallos: no crees tareas solo para probar.", team)
    } else {
        team
    };
    let (_, kind_label, guidance) = analysis.kind_entry();
    let mut context = format!("Análisis previo: {}{}.", kind_label,
        if analysis.language.trim().is_empty() { String::new() } else { format!(" en {}", analysis.language.trim()) });
    if !analysis.dependencies.is_empty() {
        context.push_str(&format!(" Dependencias: {}.", analysis.dependencies.join(", ")));
    }
    context.push_str(&format!("\nPautas para este tipo de proyecto: {}", guidance));
    let references: Vec<String> = research.iter().map(|t| reference_path(&t.topic)).collect();
    if !references.is_empty() {
        context.push_str(&format!(
            "\nAntes de tus tareas, un investigador escribirá documentación de referencia en: {}. Indica en las tareas de código \
             que la lean y sigan (versiones, nombres de funciones, ejemplos). No crees tareas de investigación.", references.join(", ")));
    }
    let team = format!("{}\n\n{}", team, context);
    let messages = vec![
        AgentMessage::new("system", PLANNER_PROMPT),
        AgentMessage::new("user", match existing {
            None => format!("Agentes disponibles:\n{}\n\nProyecto:\n{}", team, description),
            Some(project) => format!(
                "Agentes disponibles:\n{}\n\nEl proyecto YA EXISTE en la carpeta '{}'. Archivos actuales (inicio de cada uno):\n{}{}\n\n\
                 Cambios que pide el usuario:\n{}\n\n\
                 Crea solo las tareas necesarias para estos cambios. Si un solo agente puede hacer todo el cambio, \
                 crea UNA única tarea. No crees archivos nuevos si basta con modificar los existentes. \
                 En cada tarea indica qué archivos existentes debe leer y modificar, con las rutas tal como aparecen arriba. \
                 Respeta las decisiones del historial salvo que el usuario pida cambiarlas.",
                team, project.folder, project.overview, history_section(project.history.as_deref()), description
            ),
        }),
    ];
    let schema = plan_schema(&agents);
    let reply = client.chat_once(model, &messages, &[], think, Some(&schema)).await?;
    let mut plan = parse_plan(&reply.content, &agents)?;
    if let Some(agent) = research_agent {
        let tasks = research.iter().map(|t| PlannedTask { agent: agent.id.clone(), task: research_task(t) });
        plan.tasks.splice(0..0, tasks);
    }
    if let Some(project) = existing {
        plan.folder = project.folder.clone();
        plan.existing_files = project.files.clone();
    }
    Ok(plan)
}

pub fn print_plan(plan: &Plan, agents: &[Agent]) {
    let title = if plan.existing_files.is_empty() { "PLAN DEL PROYECTO" } else { "PLAN DE CAMBIOS" };
    println!("\n{}", format!("=== {} (carpeta: workspace/{}) ===", title, plan.folder).bright_yellow());
    for (i, task) in plan.tasks.iter().enumerate() {
        let name = agents.iter().find(|a| a.id == task.agent).map_or(task.agent.as_str(), |a| a.name.as_str());
        println!("{} {}", format!("{}. [{}]", i + 1, name).bright_cyan(), task.task);
    }
    println!();
}

/// Mensaje para un agente: el proyecto completo, el plan, lo que ya hizo el equipo y su tarea.
fn task_briefing(description: &str, plan: &Plan, index: usize, done: &[TaskOutcome], agents: &[Agent], references: &[String]) -> String {
    // Solo se muestra la tarea propia: con el plan completo a la vista, los modelos pequeños
    // tienden a hacer también el trabajo de los demás agentes.
    let mut briefing = if plan.existing_files.is_empty() {
        format!(
            "Formas parte de un equipo que desarrolla este proyecto (esto es solo contexto, no tu tarea):\n{}\n\n",
            description
        )
    } else {
        format!(
            "Formas parte de un equipo que está modificando un proyecto existente. Cambios pedidos \
             (esto es solo contexto, no tu tarea):\n{}\n\nArchivos que ya tenía el proyecto:\n{}\n\n\
             Antes de empezar, lee con read_file los archivos que tu tarea deba modificar o usar, \
             y modifícalos conservando lo que no haya que cambiar, en lugar de recrearlos desde cero.\n\n",
            description,
            plan.existing_files.join("\n")
        )
    };
    if !done.is_empty() {
        let handoffs: Vec<crate::handoff::Handoff> = done.iter().map(|o| o.handoff.clone()).collect();
        briefing.push_str(&format!(
            "Trabajo ya realizado por el equipo (los archivos los registró el programa):\n{}\n\
             Antes de empezar, lee con read_file los archivos de ese trabajo que tu tarea deba usar \
             e intégralos tal como están, sin recrearlos. Respeta sus decisiones. Si algo pendiente \
             corresponde a tu tarea, hazlo.\n\n",
            crate::handoff::render_all(&handoffs)
        ));
    }
    if !references.is_empty() {
        briefing.push_str(&format!(
            "Documentación de referencia del proyecto: {}. Léela con read_file antes de escribir código que use esas \
             tecnologías y sigue sus versiones, nombres de funciones y ejemplos en lugar de escribirlos de memoria.\n\n",
            references.join(", ")
        ));
    }
    let later: Vec<&str> = plan.tasks[index + 1..].iter()
        .map(|t| agents.iter().find(|a| a.id == t.agent).map_or(t.agent.as_str(), |a| a.name.as_str()))
        .collect();
    if !later.is_empty() {
        briefing.push_str(&format!(
            "Después de ti trabajarán: {}. No hagas su parte.\n\n",
            later.join(", ")
        ));
    }
    // El informe para el equipo se pide al terminar (handoff::REPORT_REQUEST), no aquí
    briefing.push_str(&format!(
        "TU TAREA (haz solo esto y crea únicamente los archivos que pide):\n{}",
        plan.tasks[index].task
    ));
    briefing
}

/// Las tareas del plan deben escribir archivos y dejan un informe para el resto del equipo.
const TEAM_TASK: crate::agent::RunOptions = crate::agent::RunOptions { require_files: true, handoff_report: true, require_tool_use: false };

/// Ejecuta las tareas del plan en orden, cada una con su agente, dentro de la carpeta del proyecto.
pub async fn run_plan(
    client: &OllamaClient,
    config: &AgentsConfig,
    default_model: &str,
    workspace: &Workspace,
    description: &str,
    plan: &Plan,
    approver: &mut dyn Approver,
    log_file: Option<&std::path::Path>,
) -> Vec<TaskOutcome> {
    let mut outcomes: Vec<TaskOutcome> = Vec::new();
    for (i, task) in plan.tasks.iter().enumerate() {
        let agent = config.agents.iter().find(|a| a.id == task.agent).expect("plan validado");
        let model = agent.model.as_deref().unwrap_or(default_model);
        println!("\n{}", format!("▶ Tarea {}/{} — {} ({})", i + 1, plan.tasks.len(), agent.name, model).bright_green().bold());
        println!("{}", task.task.bright_white());

        // Las hojas de referencia que ya escribió el investigador se señalan al resto de agentes
        let references = if agent.id == config.orchestrator.research_agent { Vec::new() } else { reference_files(workspace.root()) };
        let briefing = task_briefing(description, plan, i, &outcomes, &config.agents, &references);
        // El investigador solo escribe hojas de referencia, con el nombre en el que las buscan los demás
        let mut files = Vec::new();
        let no_prefix = without_folder_prefix(workspace.root().to_path_buf(), plan.folder.clone());
        let result = match Workspace::new(workspace.root()) {
            Ok(guarded) => {
                let guarded = guarded.with_write_check(no_prefix);
                // El investigador solo escribe hojas de referencia, con el nombre en el que las buscan los demás
                let guarded = if agent.id == config.orchestrator.research_agent {
                    guarded.with_write_guard(is_reference_path, REFERENCE_ONLY_MESSAGE)
                } else {
                    guarded
                };
                agent.run_tracked(client, model, &guarded, &briefing, config.vision.as_ref(), approver, log_file, TEAM_TASK, &mut files).await
            }
            Err(e) => Err(e),
        };
        match &result {
            Ok(summary) => println!("{} {}", "✅".bright_green(), summary.trim()),
            Err(e) => println!("{} {:#}", "❌ La tarea falló:".bright_red(), e),
        }
        if !files.is_empty() {
            println!("{}", format!("   📄 Archivos: {}", files.join(", ")).bright_black());
        }
        let failed = result.is_err();
        let handoff = crate::handoff::Handoff::new(&agent.name, &task.task, &result, files);
        if let Some(path) = log_file {
            let _ = crate::chat_log::append(path, &format!("Handoff · {}", agent.name), &handoff.render());
        }
        outcomes.push(TaskOutcome { agent_name: agent.name.clone(), task: task.task.clone(), result, handoff });

        if failed && i + 1 < plan.tasks.len() && !approver.approve("La tarea anterior falló. ¿Continuar con las siguientes?") {
            break;
        }
    }
    outcomes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agents() -> Vec<Agent> {
        ["codigo", "textos"].iter().map(|id| Agent {
            id: id.to_string(),
            name: id.to_string(),
            description: String::new(),
            model: None,
            think: None,
            tools: vec![],
            prompt: "p".into(),
        }).collect()
    }

    fn analysis(kind: &str, language: &str, dependencies: &[&str], research: &[&str]) -> Analysis {
        Analysis {
            kind: kind.into(),
            language: language.into(),
            dependencies: dependencies.iter().map(|d| d.to_string()).collect(),
            research: research.iter().map(|t| ResearchTopic { topic: t.to_string(), reason: "r".into() }).collect(),
            questions: Vec::new(),
        }
    }

    #[test]
    fn research_covers_external_dependencies_of_code_projects() {
        let topics = |a: &Analysis| a.research_topics().into_iter().map(|t| t.topic).collect::<Vec<_>>();
        // Solo biblioteca estándar: nada que investigar, aunque el modelo lo proponga
        assert!(topics(&analysis("cli", "Rust", &["std::fs"], &["Rust", "biblioteca estándar de Rust"])).is_empty());
        // Las dependencias externas se investigan aunque el modelo crea conocerlas, sin duplicados
        assert_eq!(topics(&analysis("web", "JavaScript", &["React", "Chakra UI"], &["Chakra UI v3"])), vec!["Chakra UI v3", "React"]);
        // En un análisis de datos solo lo que el modelo pide investigar, y siempre que sea una dependencia
        assert!(topics(&analysis("datos", "Python", &["pandas"], &[])).is_empty());
        assert_eq!(topics(&analysis("datos", "Python", &["API del BCE"], &["API del BCE"])), vec!["API del BCE"]);
        assert!(topics(&analysis("cli", "Rust", &[], &["Bibliotecas de sincronización"])).is_empty());
        assert_eq!(topics(&analysis("cliente_api", "Python", &["a", "b", "c", "d"], &[])).len(), MAX_RESEARCH_TOPICS);
    }

    #[test]
    fn unknown_kinds_fall_back_to_generic_guidance() {
        assert_eq!(analysis("cli", "", &[], &[]).kind_label(), "programa de línea de comandos");
        assert_eq!(analysis("videojuego", "", &[], &[]).kind_label(), "proyecto");
        let raw = r#"{"tipo": "cli", "lenguaje": "Rust", "dependencias": [], "investigar": [], "preguntas": ["¿Borrar?", " ", "b", "c", "d"]}"#;
        let parsed: Analysis = serde_json::from_str(raw).unwrap();
        assert_eq!(parsed.questions(), vec!["¿Borrar?", "b", "c"]);
    }

    #[test]
    fn clarifications_are_appended_to_the_description() {
        assert_eq!(with_clarifications("Una CLI", &[]), "Una CLI");
        let text = with_clarifications("Una CLI", &[("¿Borrar archivos?".into(), "no".into()), ("¿Subcarpetas?".into(), "".into())]);
        assert!(text.contains("- ¿Borrar archivos? → no") && text.contains("decide tú"));
    }

    #[test]
    fn snapshot_includes_the_saved_project_history() {
        let dir = std::env::temp_dir().join(format!("orq_historial_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("index.html"), "<h1>Carta</h1>").unwrap();
        let workspace = Workspace::new(&dir).unwrap();
        assert!(snapshot("carta", &workspace).unwrap().history.is_none());
        assert_eq!(history_section(None), "");

        let result: Result<String> = Ok("Hecho: logo\nDecisiones:\n- naranja #E67E22".into());
        let handoff = crate::handoff::Handoff::new("Diseño", "Logo", &result, vec!["logo.svg".into()]);
        crate::project_state::append_run(&dir, crate::project_state::ProjectRun {
            date: "2026-10-01 18:00".into(), request: "Web de la carta".into(), tasks: vec![handoff],
            verification: "verificado en 1 ciclo(s)".into(), last_failure: None,
        }).unwrap();
        let project = snapshot("carta", &workspace).unwrap();
        assert_eq!(project.files, vec!["index.html"], "el estado no aparece como archivo del proyecto");
        let section = history_section(project.history.as_deref());
        assert!(section.contains("HISTORIAL DEL PROYECTO") && section.contains("Web de la carta"));
        assert!(section.contains("Diseño: Logo → logo.svg") && section.contains("naranja #E67E22"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recognizes_existing_projects_with_or_without_colon() {
        let projects = vec!["frases-motivacionales".to_string(), "sazon-app".to_string()];
        // Caso real: el usuario escribió la carpeta sin ':'
        assert_eq!(split_project_reference("frases-motivacionales Incluye un botón que cambie la frase", &projects),
            Some(("frases-motivacionales", "Incluye un botón que cambie la frase")));
        assert_eq!(split_project_reference("sazon-app: añade un pie", &projects), Some(("sazon-app", "añade un pie")));
        assert_eq!(split_project_reference("sazon-app/ añade un pie", &projects), Some(("sazon-app", "añade un pie")));
        // Un proyecto nuevo cuya primera palabra no es una carpeta sigue siendo nuevo
        assert_eq!(split_project_reference("Una web de frases motivacionales", &projects), None);
        assert_eq!(split_project_reference("frases-motivacionales", &projects), None, "sin cambios no hay nada que hacer");
    }

    #[test]
    fn finds_the_project_mentioned_in_an_agent_task() {
        let projects = vec!["frases-motivacionales".to_string(), "sazon-app".to_string()];
        // Caso real del usuario
        assert_eq!(mentioned_project("revisar el proyecto frases-motivacionales. Incluye un boton", &projects).as_deref(), Some("frases-motivacionales"));
        assert_eq!(mentioned_project("En sazon-app/index.html cambia el color", &projects).as_deref(), Some("sazon-app"));
        assert_eq!(mentioned_project("crea un script que sume dos números", &projects), None);
        assert_eq!(mentioned_project("frases motivacionales nuevas", &projects), None, "solo el nombre exacto de la carpeta");
    }

    #[test]
    fn rejects_paths_that_repeat_the_project_folder() {
        let dir = std::env::temp_dir().join(format!("orq_prefijo_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let check = without_folder_prefix(dir.clone(), "frases".into());
        // Caso real: los archivos acabaron en frases/frases/index.html
        assert!(check("frases/index.html").unwrap().contains("escribe 'index.html'"));
        assert!(check("./frases/js/app.js").is_some());
        assert!(check("index.html").is_none() && check("frases.json").is_none());
        // Si el proyecto ya tiene esa subcarpeta, se puede seguir usando
        std::fs::create_dir_all(dir.join("frases")).unwrap();
        assert!(check("frases/index.html").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_reference_notes() {
        let dir = std::env::temp_dir().join(format!("orq_refs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("docs")).unwrap();
        assert!(reference_notes(&dir, 100).is_none());
        std::fs::write(dir.join("docs").join("referencia-chakra-ui.md"), "x".repeat(300)).unwrap();
        std::fs::write(dir.join("docs").join("otra.md"), "no").unwrap();
        assert_eq!(reference_files(&dir), vec![reference_path("Chakra UI")]);
        let notes = reference_notes(&dir, 100).unwrap();
        assert!(notes.starts_with("### docs/referencia-chakra-ui.md") && notes.ends_with("[...]"));
        assert!(is_reference_path("docs/referencia-react.md") && is_reference_path("./docs/referencia-react.md"));
        assert!(!is_reference_path("docs/synchron_guide.md") && !is_reference_path("src/main.rs") && !is_reference_path("docs/referencia-a/b.md"));
        assert!(research_task(&ResearchTopic { topic: "Chakra UI".into(), reason: "v3".into() }).contains("docs/referencia-chakra-ui.md"));
    }

    #[test]
    fn parses_valid_plan() {
        let plan = parse_plan(r#"{"carpeta": "Landing Recetas!", "tareas": [
            {"agente": "textos", "tarea": "Escribe textos/inicio.md"},
            {"agente": "codigo", "tarea": "Crea index.html"}]}"#, &agents()).unwrap();
        assert_eq!(plan.folder, "landing-recetas");
        assert_eq!(plan.tasks.len(), 2);
        assert_eq!(plan.tasks[0].agent, "textos");
    }

    #[test]
    fn rejects_unknown_agents_and_empty_plans() {
        assert!(parse_plan(r#"{"carpeta": "x", "tareas": [{"agente": "musica", "tarea": "t"}]}"#, &agents()).is_err());
        assert!(parse_plan(r#"{"carpeta": "x", "tareas": []}"#, &agents()).is_err());
        assert!(parse_plan("no es json", &agents()).is_err());
    }

    #[test]
    fn splits_folder_prefix_only_for_single_words() {
        assert_eq!(split_folder_prefix("sazon-app: cambia el eslogan"), Some(("sazon-app", "cambia el eslogan")));
        assert_eq!(split_folder_prefix(" sazon-app/ :  añade un pie "), Some(("sazon-app", "añade un pie")));
        assert_eq!(split_folder_prefix("Una web de recetas: con logo y textos"), None);
        assert_eq!(split_folder_prefix("Una web de recetas con logo"), None);
        assert_eq!(split_folder_prefix("sazon-app:"), None);
    }

    #[test]
    fn snapshot_lists_files_with_previews() {
        let dir = std::env::temp_dir().join(format!("orch_snapshot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ws = Workspace::new(&dir).unwrap();
        std::fs::create_dir_all(ws.root().join("textos")).unwrap();
        std::fs::write(ws.root().join("index.html"), "<h1>Hola</h1>").unwrap();
        std::fs::write(ws.root().join("textos/largo.md"), "x".repeat(2000)).unwrap();
        let project = snapshot("demo", &ws).unwrap();
        assert_eq!(project.files, vec!["index.html", "textos/largo.md"]);
        assert!(project.overview.contains("### index.html\n<h1>Hola</h1>"));
        assert!(project.overview.contains("[continúa]"));
        assert!(project.overview.chars().count() < 1000);

        let empty = Workspace::new(dir.join("vacio")).unwrap();
        assert!(snapshot("vacio", &empty).is_err());
    }

    #[test]
    fn briefing_for_existing_project_asks_to_modify_files() {
        let mut plan = parse_plan(r#"{"carpeta": "x", "tareas": [{"agente": "codigo", "tarea": "Añade un pie a index.html"}]}"#, &agents()).unwrap();
        plan.existing_files = vec!["index.html".into(), "css/styles.css".into()];
        let briefing = task_briefing("Añadir un pie de página", &plan, 0, &[], &agents(), &[]);
        assert!(briefing.contains("proyecto existente"));
        assert!(briefing.contains("index.html\ncss/styles.css"));
        assert!(briefing.contains("read_file"));
        assert!(briefing.ends_with("Añade un pie a index.html"));
    }

    #[test]
    fn slugify_makes_safe_folder_names() {
        assert_eq!(slugify("App de Recetas: Sazón"), "app-de-recetas-sazon");
        assert_eq!(slugify("../../etc"), "etc");
        assert_eq!(slugify("¡¡!!"), "");
    }

    #[test]
    fn briefing_includes_previous_work_only_after_first_task() {
        let plan = parse_plan(r#"{"carpeta": "x", "tareas": [
            {"agente": "textos", "tarea": "Escribe textos/inicio.md"},
            {"agente": "codigo", "tarea": "Crea index.html usando textos/inicio.md"}]}"#, &agents()).unwrap();

        let first = task_briefing("Una landing", &plan, 0, &[], &agents(), &[]);
        assert!(!first.contains("read_file"));
        assert!(!first.contains("index.html"), "no debe mostrar las tareas de otros agentes");
        assert!(first.contains("Después de ti trabajarán: codigo"));

        let result: Result<String> = Ok("Hecho: Creé textos/inicio.md\nDecisiones:\n- Tono cercano, de tú\nPendiente:\n- Falta el texto del pie".into());
        let handoff = crate::handoff::Handoff::new("textos", &plan.tasks[0].task, &result, vec!["textos/inicio.md".into()]);
        let done = vec![TaskOutcome { agent_name: "textos".into(), task: plan.tasks[0].task.clone(), result, handoff }];
        let second = task_briefing("Una landing", &plan, 1, &done, &agents(), &[]);
        assert!(second.contains("Hecho: Creé textos/inicio.md"));
        assert!(second.contains("Archivos creados o modificados: textos/inicio.md"));
        assert!(second.contains("- Tono cercano, de tú") && second.contains("- Falta el texto del pie"));
        assert!(second.contains("read_file"));
        assert!(!second.contains("Después de ti"));
        assert!(second.ends_with("TU TAREA (haz solo esto y crea únicamente los archivos que pide):\nCrea index.html usando textos/inicio.md"));
    }
}

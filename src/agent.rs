use anyhow::{bail, Context, Result};
use colored::*;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use crate::ollama::{AgentMessage, FunctionCall, OllamaClient, ToolCall};
use crate::tools::{self, Approver, Workspace, ACTIVATE_SKILL_TOOL, REVIEW_TOOL, SEARCH_LIBRARY_TOOL, WEB_SEARCH_TOOL};
use crate::skills;
use crate::library;
use crate::web_scraper::{execute_web_tool, is_web_tool, WebScraper};
use crate::vision::{self, VisionConfig};
use crate::chat_log;

const MAX_STEPS: usize = 25;
/// Cada revisión visual tarda 1-2 minutos en CPU y los modelos pequeños tienden a revisar sin fin
const MAX_REVIEWS_PER_FILE: usize = 2;
/// Veces seguidas que se le pide al modelo que repita una llamada mal formada
const MAX_MALFORMED_REPLIES: usize = 2;
/// Veces que se le pide a un agente del equipo que escriba los archivos antes de dar la tarea por fallida
const MAX_NO_FILE_REPLIES: usize = 2;
/// Veces que se le pide a un agente que use las herramientas antes de aceptar su respuesta tal cual
const MAX_NO_TOOL_REPLIES: usize = 2;
pub const AGENTS_FILE: &str = "./agents.toml";
/// Configuración por defecto, usada si no existe agents.toml
pub(crate) const DEFAULT_AGENTS: &str = include_str!("../agents.toml");

/// Reglas comunes a todos los agentes: cómo trabajar con las herramientas y el workspace.
const COMMON_RULES: &str = "Trabajas dentro de un workspace local mediante herramientas.

Reglas:
- Usa SIEMPRE las herramientas para actuar: crea o modifica archivos con write_file en lugar de mostrar su contenido en tu respuesta.
- Antes de modificar un archivo existente, léelo con read_file. write_file reemplaza el archivo completo.
- Todas las rutas son relativas a la raíz del workspace.
- Si una herramienta devuelve un error, corrige el problema y vuelve a intentarlo.
- Cuando termines, responde sin llamar herramientas con un resumen breve de lo que hiciste, en español \
(con el formato que pida la tarea, si pide uno).";

/// Se añade a las reglas de los agentes que pueden editar archivos por partes.
const EDIT_RULES: &str = "- Para cambiar parte de un archivo existente usa edit_file, que sustituye un texto exacto por otro; \
usa write_file solo para archivos nuevos o para reescribir uno entero. old_string debe copiarse literalmente del archivo \
(léelo antes con read_file) e incluir las líneas justas para que sea único. Ejemplo:
  {\"name\": \"edit_file\", \"arguments\": {\"path\": \"src/lib.rs\", \"old_string\": \"a - b\", \"new_string\": \"a + b\"}}";

/// Se añade a las reglas de los agentes que pueden ejecutar las comprobaciones del proyecto.
const CHECK_RULES: &str = "- Para comprobar tu trabajo usa run_checks: instala, compila y ejecuta los tests según el tipo de proyecto \
y te dice qué falla, con el error literal. Ejemplo: {\"name\": \"run_checks\", \"arguments\": {\"path\": \".\"}}";

/// Se añade a las reglas de los agentes que pueden ejecutar comandos.
const COMMAND_RULES: &str = "- Los comandos tienen un tiempo límite y no son interactivos: no arranques servidores (npm run dev, npm start...) \
ni generadores de proyectos (create-react-app, npm create, cargo new...). Crea la estructura del proyecto escribiendo \
sus archivos (package.json, Cargo.toml...) con write_file. Si un comando falla, no lo repitas igual: corrige la causa primero.";

/// Se añade a las reglas de los agentes que pueden buscar en internet.
pub const WEB_RULES: &str = "- Si necesitas información que no conoces con seguridad (por ejemplo, la API de una librería o framework reciente, \
o un error concreto), búscala con web_search y lee la documentación oficial con read_webpage antes de escribir código. \
No inventes funciones ni parámetros.";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentsConfig {
    #[serde(default)]
    pub orchestrator: OrchestratorConfig,
    /// Modelo con visión para la herramienta review_visual
    pub vision: Option<VisionConfig>,
    #[serde(default)]
    pub chat: ChatConfig,
    #[serde(default)]
    pub skills: SkillsConfig,
    #[serde(default)]
    pub library: LibraryConfig,
    #[serde(default)]
    pub verification: VerificationConfig,
    #[serde(rename = "agent", default)]
    pub agents: Vec<Agent>,
}

/// Verificación de /project: bucle pruebas → corrección → pruebas antes de dar el proyecto por terminado.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct VerificationConfig {
    pub enabled: bool,
    /// Ciclos como máximo (pruebas y, si fallan, corrección); entre 1 y 5
    pub max_cycles: usize,
    /// Agente que ejecuta o escribe las pruebas
    pub tests_agent: String,
    /// Agente que corrige los fallos
    pub fixer_agent: String,
}

impl Default for VerificationConfig {
    fn default() -> Self {
        Self { enabled: true, max_cycles: 3, tests_agent: "tests".into(), fixer_agent: "fixer".into() }
    }
}

impl VerificationConfig {
    /// Los agentes de verificación no reciben tareas del planificador: actúan al final.
    pub fn is_verification_agent(&self, id: &str) -> bool {
        self.enabled && (id == self.tests_agent || id == self.fixer_agent)
    }
}

/// Opciones de la biblioteca: búsqueda por significado (embeddings).
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LibraryConfig {
    /// Modelo de embeddings de Ollama (por defecto nomic-embed-text; "" desactiva la búsqueda por significado)
    pub embedding_model: Option<String>,
    /// Similitud mínima (0-1) para que un fragmento cuente como resultado por significado
    pub min_similarity: Option<f32>,
}

/// Opciones de los skills.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillsConfig {
    /// Modelo que revisa la seguridad de los skills descargados y redacta los de /skill new.
    /// Si se omite, se usa el del orquestador (o el del chat).
    pub model: Option<String>,
    pub think: Option<bool>,
}

/// Opciones del chat normal.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatConfig {
    /// El modelo del chat puede buscar en internet (web_search y read_webpage)
    #[serde(default = "default_true")]
    pub web_tools: bool,
}

impl Default for ChatConfig {
    fn default() -> Self {
        Self { web_tools: true }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrchestratorConfig {
    /// Si es None, se usa el modelo seleccionado en el chat
    pub model: Option<String>,
    pub think: Option<bool>,
    /// Antes de planificar, preguntar al usuario las dudas que cambiarían el plan
    #[serde(default = "default_true")]
    pub ask_questions: bool,
    /// Agente que documenta frameworks y APIs antes de programar; "" desactiva la investigación
    #[serde(default = "default_research_agent")]
    pub research_agent: String,
}

fn default_research_agent() -> String {
    "investigador".into()
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        Self { model: None, think: None, ask_questions: true, research_agent: default_research_agent() }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Agent {
    pub id: String,
    pub name: String,
    /// Si es None, se usa el modelo seleccionado en el chat
    pub model: Option<String>,
    /// Descripción breve del rol, que el orquestador usa para repartir las tareas
    #[serde(default)]
    pub description: String,
    /// false desactiva el razonamiento previo de los modelos que lo tienen (mucho más rápido)
    pub think: Option<bool>,
    pub tools: Vec<String>,
    pub prompt: String,
}

/// Lee agents.toml (o la configuración por defecto si no existe) y valida los agentes.
pub fn load_config(path: &Path) -> Result<AgentsConfig> {
    let content = if path.exists() {
        std::fs::read_to_string(path).with_context(|| format!("No se pudo leer {}", path.display()))?
    } else {
        DEFAULT_AGENTS.to_string()
    };
    parse_config(&content).with_context(|| format!("Error en {}", path.display()))
}

pub(crate) fn parse_config(content: &str) -> Result<AgentsConfig> {
    let config = toml::from_str::<AgentsConfig>(content)?;
    let agents = &config.agents;
    if agents.is_empty() {
        bail!("no hay ningún [[agent]] definido");
    }
    if !(1..=5).contains(&config.verification.max_cycles) {
        bail!("[verification] max_cycles debe estar entre 1 y 5 (es {})", config.verification.max_cycles);
    }
    let mut ids = HashSet::new();
    for agent in agents {
        if agent.id.trim().is_empty() || agent.id.contains(char::is_whitespace) {
            bail!("el id '{}' no es válido: no puede estar vacío ni tener espacios", agent.id);
        }
        if !ids.insert(agent.id.as_str()) {
            bail!("el id '{}' está repetido", agent.id);
        }
        if let Some(tool) = agent.tools.iter().find(|t| !tools::is_known_tool(t)) {
            bail!("el agente '{}' usa una herramienta desconocida: '{}' (disponibles: {})",
                agent.id, tool, tools::TOOL_NAMES.join(", "));
        }
        if agent.prompt.trim().is_empty() {
            bail!("el agente '{}' no tiene prompt", agent.id);
        }
    }
    Ok(config)
}

/// Separa "/agent <id> <tarea>" en el agente y la tarea. Si la primera palabra no es un id,
/// se usa el primer agente de la lista con el texto completo como tarea.
pub fn split_agent_task<'a>(agents: &'a [Agent], input: &'a str) -> (&'a Agent, &'a str) {
    let input = input.trim();
    let (first, rest) = input.split_once(char::is_whitespace).unwrap_or((input, ""));
    match agents.iter().find(|a| a.id == first) {
        Some(agent) => (agent, rest.trim()),
        None => (&agents[0], input),
    }
}

impl Agent {
    fn system_prompt(&self) -> String {
        let mut prompt = format!("{}\n\n{}", self.prompt.trim(), COMMON_RULES);
        if let Some(memory) = crate::memory::prompt_section(Path::new(crate::memory::MEMORY_FILE)) {
            prompt.push_str("\n\n");
            prompt.push_str(&memory);
        }
        for (tool, rules) in [("edit_file", EDIT_RULES), ("run_checks", CHECK_RULES), ("run_command", COMMAND_RULES), (WEB_SEARCH_TOOL, WEB_RULES)] {
            if self.tools.iter().any(|t| t == tool) {
                prompt.push('\n');
                prompt.push_str(rules);
            }
        }
        if self.tools.iter().any(|t| t == SEARCH_LIBRARY_TOOL) {
            if let Some(section) = library::global().prompt_section() {
                prompt.push_str("\n\n");
                prompt.push_str(&section);
            }
        }
        if self.tools.iter().any(|t| t == ACTIVATE_SKILL_TOOL) {
            if let Some(section) = skills::prompt_section(&skills::catalog()) {
                prompt.push_str("\n\n");
                prompt.push_str(&section);
            }
        }
        prompt
    }

    /// Ejecuta una tarea: el modelo pide herramientas, se ejecutan y se le devuelven los
    /// resultados, hasta que responda sin pedir herramientas. Devuelve su respuesta final.
    pub async fn run(
        &self,
        client: &OllamaClient,
        model: &str,
        workspace: &Workspace,
        task: &str,
        vision_config: Option<&VisionConfig>,
        approver: &mut dyn Approver,
        log_file: Option<&Path>,
    ) -> Result<String> {
        let mut files = Vec::new();
        self.run_tracked(client, model, workspace, task, vision_config, approver, log_file, RunOptions::default(), &mut files).await
    }

    /// Como `run`, y anota en `files` los archivos que el agente creó o modificó (aunque luego falle),
    /// para el handoff al siguiente agente. Ver `RunOptions` para el resto.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_tracked(
        &self,
        client: &OllamaClient,
        model: &str,
        workspace: &Workspace,
        task: &str,
        vision_config: Option<&VisionConfig>,
        approver: &mut dyn Approver,
        log_file: Option<&Path>,
        options: RunOptions,
        files: &mut Vec<String>,
    ) -> Result<String> {
        let require_files = options.require_files;
        let mut tools_used = 0;
        let mut no_tool_replies = 0;
        let can_write = self.tools.iter().any(|t| t == "write_file" || t == "edit_file");
        let can_use_tools = !self.tools.is_empty();
        let mut no_file_replies = 0;
        let tool_definitions = tools::definitions_for(&self.tools);
        let mut messages = vec![
            AgentMessage::new("system", self.system_prompt()),
            AgentMessage::new("user", task),
        ];
        let mut reviews: HashMap<String, usize> = HashMap::new();
        // Comandos que ya fallaron: repetirlos igual solo gasta tiempo. Tras cambiar un archivo se pueden
        // repetir (el fallo puede estar corregido), salvo los que agotaron el tiempo límite.
        let mut failed_commands: HashSet<String> = HashSet::new();
        // Respuestas seguidas con una llamada mal formada: si el modelo no consigue corregirla, se abandona
        let mut malformed_replies = 0;
        let mut timed_out_commands: HashSet<String> = HashSet::new();
        let scraper = WebScraper::new();

        for step in 1..=MAX_STEPS {
            println!("{}", format!("⏳ [{}] paso {}: {} está pensando...", self.name, step, model).bright_black());
            let started = Instant::now();
            let mut reply = client.chat_once(model, &messages, &tool_definitions, self.think, None).await?;
            println!("{}", format!("   ({} s)", started.elapsed().as_secs()).bright_black());

            if reply.tool_calls.is_empty() {
                reply.tool_calls = parse_text_tool_calls(&reply.content);
            } else {
                // Con llamadas nativas, el texto que las acompaña no se muestra ni se guarda: Mistral 7B
                // escribe tras sus llamadas un resultado inventado ("Madrid está a 25 °C") que, en el
                // historial, el modelo tomaría por cierto. Lo que hace el agente ya lo dicen las llamadas.
                reply.content.clear();
            }
            if reply.tool_calls.is_empty() {
                // Una llamada escrita como texto pero mal formada no es la respuesta final: se le
                // devuelve el error al modelo para que la repita bien, en lugar de dar la tarea por hecha
                if let Some(tool) = attempted_tool_call(&reply.content) {
                    malformed_replies += 1;
                    if malformed_replies > MAX_MALFORMED_REPLIES {
                        bail!("El modelo no consigue escribir una llamada válida a '{}' (lo intentó {} veces). Puede que la \
                               respuesta sea demasiado larga: prueba a dividir la tarea en partes más pequeñas.", tool, malformed_replies);
                    }
                    println!("{}", format!("   ↳ Llamada a '{}' con JSON no válido; se pide al modelo que la repita: {}", tool,
                        reply.content.trim().chars().take(160).collect::<String>().replace('\n', " ")).bright_black());
                    // Respuesta completa en el log de la sesión, para poder ver qué escribió el modelo
                    if let Some(path) = log_file {
                        let _ = chat_log::append(path, &format!("{} · llamada no válida a {}", self.name, tool), &reply.content);
                    }
                    messages.push(reply);
                    messages.push(AgentMessage::new("user", &format!(
                        "Error: tu llamada a '{}' no es JSON válido y no se ejecutó. Repítela como JSON válido: los textos van entre \
                         comillas dobles, con los saltos de línea escritos como \\n y las comillas como \\\". No uses r#\"...\"#, \
                         comillas triples ni comillas invertidas.", tool)));
                    continue;
                }
                if require_files && can_write && files.is_empty() {
                    no_file_replies += 1;
                    if no_file_replies > MAX_NO_FILE_REPLIES {
                        bail!("El agente terminó sin crear ni modificar ningún archivo (se le pidió {} veces que usara write_file)", MAX_NO_FILE_REPLIES);
                    }
                    println!("{}", "   ↳ Respondió sin haber escrito ningún archivo; se le pide que use write_file".bright_black());
                    messages.push(reply);
                    messages.push(AgentMessage::new("user",
                        "Todavía no has creado ni modificado ningún archivo, así que tu tarea no está hecha: describirla no la aplica. \
                         Llama ahora a write_file (o edit_file) para crear los archivos que pide tu tarea. Cuando estén escritos, \
                         responde con el resumen final."));
                    continue;
                }
                // /agent: "Plan: 1. listar archivos... Voy a empezar" sin llamar a nada no es una respuesta
                if options.require_tool_use && can_use_tools && tools_used == 0 && no_tool_replies < MAX_NO_TOOL_REPLIES {
                    no_tool_replies += 1;
                    println!("{}", "   ↳ Respondió sin usar ninguna herramienta; se le pide que actúe".bright_black());
                    messages.push(reply);
                    messages.push(AgentMessage::new("user",
                        "Todavía no has usado ninguna herramienta: describir lo que vas a hacer no lo hace. Empieza ahora \
                         llamando a la primera herramienta que necesites (por ejemplo list_files o read_file) y sigue hasta \
                         terminar la tarea. Si la tarea no necesita herramientas, repite tu respuesta final."));
                    continue;
                }
                if options.handoff_report && !crate::handoff::has_sections(&reply.content) {
                    let content = reply.content.clone();
                    messages.push(reply);
                    return Ok(self.handoff_report(client, model, messages, content).await);
                }
                return Ok(reply.content);
            }
            if !reply.content.trim().is_empty() && !looks_like_json(&reply.content) {
                println!("{}", reply.content.trim().bright_blue());
            }

            malformed_replies = 0;
            tools_used += reply.tool_calls.len();
            let calls = reply.tool_calls.clone();
            messages.push(reply);
            for call in calls {
                let FunctionCall { name, arguments } = call.function;
                println!("{}", format!("🔧 {}({})", name, summarize_args(&arguments)).bright_cyan());
                // El modelo puede intentar usar herramientas que no se le ofrecieron
                let output = if !self.tools.contains(&name) {
                    format!("Error: no tienes permiso para usar '{}'. Herramientas disponibles: {}", name, self.tools.join(", "))
                } else if let Some(refusal) = review_limit_reached(&mut reviews, &name, &arguments) {
                    refusal
                } else if let Some(refusal) = repeated_failed_command(&failed_commands, &timed_out_commands, &name, &arguments) {
                    refusal
                } else if is_web_tool(&name) {
                    let out = execute_web_tool(&scraper, &name, &arguments).await;
                    // Guardar en el log de la sesión la página o los resultados completos
                    if let Some(path) = log_file {
                        let _ = chat_log::append(path, &format!("{} · {}", self.name, out.log_title), &out.log_content);
                    }
                    out.for_model
                } else if name == SEARCH_LIBRARY_TOOL {
                    library::execute_search_tool(client, &arguments).await.0
                } else if skills::is_skill_tool(&name) {
                    // Los scripts de skills se ejecutan en la carpeta de trabajo del agente
                    skills::execute(&name, &arguments, workspace.root(), approver).await
                } else if name == REVIEW_TOOL {
                    let started = Instant::now();
                    let feedback = vision::review(client, vision_config, workspace, &arguments).await;
                    println!("{}", format!("   ({} s) {}", started.elapsed().as_secs(), feedback.trim()).bright_magenta());
                    feedback
                } else {
                    let out = workspace.execute(&name, &arguments, approver).await;
                    if name == "run_command" && command_failed(&out) {
                        if let Some(command) = arguments.get("command").and_then(|v| v.as_str()) {
                            let set = if out.contains("superó el límite") { &mut timed_out_commands } else { &mut failed_commands };
                            set.insert(normalize_command(command));
                        }
                    } else if matches!(name.as_str(), "write_file" | "edit_file") && !out.starts_with("Error:") {
                        failed_commands.clear();
                        if let Some(path) = arguments.get("path").and_then(|v| v.as_str()) {
                            let path = crate::handoff::normalize_path(path);
                            if !files.contains(&path) {
                                files.push(path);
                            }
                        }
                    }
                    out
                };
                let first_line = output.lines().next().unwrap_or("");
                println!("{}", format!("   ↳ {}", first_line.chars().take(120).collect::<String>()).bright_black());
                messages.push(AgentMessage::tool_result(&name, output));
            }
        }

        bail!("El agente no terminó tras {} pasos. Prueba a dividir la tarea en partes más pequeñas.", MAX_STEPS)
    }

    /// Pide al agente el informe para el equipo (hecho, decisiones, pendiente) con un esquema JSON
    /// y sin herramientas. Si falla, se queda con su respuesta final tal cual.
    async fn handoff_report(&self, client: &OllamaClient, model: &str, mut messages: Vec<AgentMessage>, final_reply: String) -> String {
        println!("{}", format!("📝 [{}] resumiendo su trabajo para el equipo...", self.name).bright_black());
        messages.push(AgentMessage::new("user", crate::handoff::REPORT_REQUEST));
        let started = Instant::now();
        let schema = crate::handoff::report_schema();
        match client.chat_once(model, &messages, &[], self.think, Some(&schema)).await {
            Ok(reply) => match crate::handoff::report_from_json(&reply.content) {
                Some(report) => {
                    println!("{}", format!("   ({} s)", started.elapsed().as_secs()).bright_black());
                    report
                }
                None => final_reply,
            },
            Err(e) => {
                println!("{}", format!("   ↳ No se pudo obtener el resumen: {:#}", e).bright_black());
                final_reply
            }
        }
    }
}

/// Opciones de `Agent::run_tracked` para las tareas de un equipo (/project y verificación).
#[derive(Debug, Default, Clone, Copy)]
pub struct RunOptions {
    /// Una respuesta final sin haber escrito ningún archivo no se acepta: los modelos pequeños a
    /// veces describen el trabajo sin hacerlo
    pub require_files: bool,
    /// Al terminar, pedir el informe para el siguiente agente (ver `handoff::REPORT_REQUEST`)
    pub handoff_report: bool,
    /// Una respuesta final sin haber usado ninguna herramienta se devuelve al modelo (como mucho
    /// `MAX_NO_TOOL_REPLIES` veces): con /agent, los modelos a veces describen su plan y se paran
    pub require_tool_use: bool,
}

fn normalize_command(command: &str) -> String {
    command.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Un comando falló si no se pudo ejecutar (error, timeout, rechazo) o terminó con código distinto de 0.
fn command_failed(output: &str) -> bool {
    output.starts_with("Error:") || (output.starts_with("Código de salida: ") && !output.starts_with("Código de salida: 0\n"))
}

/// Rechaza repetir exactamente un comando que ya falló sin que haya cambiado nada desde entonces,
/// o que agotó el tiempo límite.
fn repeated_failed_command(failed: &HashSet<String>, timed_out: &HashSet<String>, tool: &str, args: &Value) -> Option<String> {
    let command = normalize_command(args.get("command").and_then(|v| v.as_str()).filter(|_| tool == "run_command")?);
    if timed_out.contains(&command) {
        return Some(format!("Error: el comando '{}' ya agotó el tiempo límite y volvería a hacerlo. No lo repitas: \
                             usa otra estrategia (p. ej. escribe los archivos tú mismo en lugar de usar un generador).", command));
    }
    failed.contains(&command).then(|| format!(
        "Error: el comando '{}' ya falló y no has cambiado ningún archivo desde entonces, así que fallaría igual. \
         Lee el error y corrige la causa (edit_file o write_file) o usa otro comando.", command))
}

/// Cuenta las revisiones visuales por archivo; devuelve un mensaje de rechazo al superar el límite.
fn review_limit_reached(reviews: &mut HashMap<String, usize>, tool: &str, args: &Value) -> Option<String> {
    if tool != REVIEW_TOOL {
        return None;
    }
    let path = args.get("path").and_then(|p| p.as_str()).unwrap_or("").trim().trim_start_matches("./").to_string();
    let count = reviews.entry(path.clone()).or_insert(0);
    if *count >= MAX_REVIEWS_PER_FILE {
        return Some(format!(
            "Error: ya revisaste '{}' {} veces, que es el máximo. No hay más revisiones: termina la tarea con tu mejor versión.",
            path, MAX_REVIEWS_PER_FILE
        ));
    }
    *count += 1;
    None
}

/// Algunos modelos (p. ej. qwen2.5-coder) escriben la llamada a la herramienta como JSON
/// en el texto en lugar de usar `tool_calls`. Reconoce ese formato, con o sin ```json o <tool_call>.
pub(crate) fn parse_text_tool_calls(content: &str) -> Vec<ToolCall> {
    // 1. Toda la respuesta es JSON (con o sin ```json o <tool_call>)
    let mut text = content.trim();
    for (start, end) in [("```json", "```"), ("```", "```"), ("<tool_call>", "</tool_call>")] {
        if let Some(inner) = text.strip_prefix(start).and_then(|t| t.strip_suffix(end)) {
            text = inner.trim();
        }
    }
    let calls = tool_calls_from_json(text);
    if !calls.is_empty() {
        return calls;
    }
    // 2. Texto con bloques de código o <tool_call> intercalados (qwen2.5-coder lo hace a menudo)
    let blocks = regex::Regex::new(r"(?s)```(?:json)?\s*(.*?)```|<tool_call>(.*?)</tool_call>").unwrap();
    let calls: Vec<ToolCall> = blocks.captures_iter(content)
        .filter_map(|c| c.get(1).or_else(|| c.get(2)))
        .flat_map(|m| tool_calls_from_json(m.as_str().trim()))
        .collect();
    if !calls.is_empty() {
        return calls;
    }
    // 3. Formato XML de Qwen3-Coder: <function=nombre><parameter=clave>valor</parameter></function>
    let calls = xml_tool_calls(content);
    if !calls.is_empty() {
        return calls;
    }
    // 4. Un objeto JSON suelto después de un párrafo, sin bloque de código (gemma4 lo hace):
    //    "Revisaré el archivo.\n\n{\"tool_call\": {\"name\": \"read_file\", ...}}"
    embedded_json_calls(content)
}

/// Llamadas en el formato XML de Qwen3-Coder (normalmente dentro de <tool_call>…</tool_call>).
/// Los valores van en texto plano, con varias líneas si hace falta. Solo se convierten a JSON los
/// argumentos que el esquema de la herramienta no declara como texto.
fn xml_tool_calls(content: &str) -> Vec<ToolCall> {
    let function = regex::Regex::new(r"(?s)<function=([A-Za-z0-9_.-]+)>(.*?)</function>").unwrap();
    let parameter = regex::Regex::new(r"(?s)<parameter=([A-Za-z0-9_.-]+)>(.*?)</parameter>").unwrap();
    function.captures_iter(content)
        .filter(|c| tools::is_known_tool(&c[1]))
        .map(|c| {
            let name = c[1].to_string();
            let schema = tools::definitions_for(std::slice::from_ref(&name));
            let mut arguments = serde_json::Map::new();
            for p in parameter.captures_iter(&c[2]) {
                let raw = p[2].strip_prefix('\n').unwrap_or(&p[2]);
                let raw = raw.strip_suffix('\n').unwrap_or(raw);
                let kind = schema.first()
                    .and_then(|d| d.pointer(&format!("/function/parameters/properties/{}/type", &p[1])))
                    .and_then(Value::as_str);
                let value = match kind {
                    Some("string") | None => Value::String(raw.to_string()),
                    Some(_) => serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string())),
                };
                arguments.insert(p[1].to_string(), value);
            }
            ToolCall { function: FunctionCall { name, arguments: Value::Object(arguments) } }
        })
        .collect()
}

/// Llamadas en objetos JSON dentro de un texto: en una línea propia, pegados al final de una frase
/// ("…leyendo script.js.{\"tool_calls\": …}") o tras un marcador del modelo ("<channel|>{…").
/// Solo se miran los objetos que empiezan por una clave de llamada, y solo cuentan los que nombran
/// una herramienta conocida (lo valida `tool_calls_from_json`).
fn embedded_json_calls(content: &str) -> Vec<ToolCall> {
    let start_of_call = regex::Regex::new(r#"\{\s*"(?:tool_calls|tool_call|name|function)"\s*:"#).unwrap();
    let mut calls = Vec::new();
    let mut offset = 0;
    while let Some(found) = start_of_call.find(&content[offset..]) {
        let start = offset + found.start();
        let mut values = serde_json::Deserializer::from_str(&content[start..]).into_iter::<Value>();
        match values.next() {
            Some(Ok(value)) => {
                let end = start + values.byte_offset();
                calls.extend(tool_calls_from_json(&value.to_string()));
                offset = end;
            }
            _ => {
                // Puede tener saltos de línea literales dentro de las cadenas: se repara hasta el final
                let repaired = tool_calls_from_json(content[start..].trim_end().trim_end_matches("<turn|>"));
                calls.extend(repaired);
                break;
            }
        }
    }
    calls
}

/// Nombre de la herramienta si el texto parece una llamada (`"name": "write_file"`) que no se pudo leer.
fn attempted_tool_call(content: &str) -> Option<String> {
    let pattern = regex::Regex::new(r#""name"\s*:\s*"([a-z_]+)""#).unwrap();
    let name = pattern.captures_iter(content).map(|c| c[1].to_string()).find(|name| tools::is_known_tool(name));
    name
}

/// Escapa los saltos de línea y tabuladores escritos tal cual dentro de las cadenas: JSON no los
/// admite, pero los modelos los escriben a menudo al poner código en "content".
fn escape_control_characters(text: &str) -> String {
    let (mut out, mut in_string, mut escaped) = (String::with_capacity(text.len()), false, false);
    for c in text.chars() {
        match c {
            _ if escaped => { escaped = false; out.push(c); }
            '\\' if in_string => { escaped = true; out.push(c); }
            '"' => { in_string = !in_string; out.push(c); }
            '\n' if in_string => out.push_str("\\n"),
            '\r' if in_string => out.push_str("\\r"),
            '\t' if in_string => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

/// Convierte en cadenas JSON las que los modelos de código escriben a su manera: r#"..."# (Rust) y
/// """...""" (Python). En JSON válido no pueden aparecer, porque dentro de una cadena las comillas van escapadas.
/// También escapa los saltos de línea literales dentro de las cadenas.
fn repair_json_strings(text: &str) -> String {
    let mut repaired = text.to_string();
    for pattern in [r###"(?s)r##"(.*?)"##"###, r###"(?s)r#"(.*?)"#"###, r###"(?s)"""(.*?)""""###] {
        let regex = regex::Regex::new(pattern).unwrap();
        repaired = regex.replace_all(&repaired, |c: &regex::Captures| {
            serde_json::to_string(&c[1]).unwrap_or_default()
        }).into_owned();
    }
    escape_control_characters(&repaired)
}

/// Llamadas a herramientas en un texto que es uno o varios objetos JSON (o un arreglo de ellos).
fn tool_calls_from_json(text: &str) -> Vec<ToolCall> {
    // Puede haber varios objetos JSON seguidos (uno por línea) o un arreglo de llamadas
    let parse = |t: &str| serde_json::Deserializer::from_str(t).into_iter::<Value>().collect::<Result<Vec<_>, _>>();
    let Ok(values) = parse(text).or_else(|_| parse(&repair_json_strings(text))) else {
        return Vec::new();
    };
    values.into_iter()
        .flat_map(|v| match v {
            Value::Array(items) => items,
            // {"tool_calls": [...]} y {"tool_call": {...}}: gemma4 a veces escribe así sus llamadas como texto
            Value::Object(ref map) if map.get("tool_calls").is_some_and(Value::is_array) =>
                map["tool_calls"].as_array().cloned().unwrap_or_default(),
            Value::Object(ref map) if map.get("tool_call").is_some_and(Value::is_object) => vec![map["tool_call"].clone()],
            other => vec![other],
        })
        // {"function": {"name", "arguments"}}: forma de la API de Ollama y de OpenAI
        .map(|v| match v.get("function") {
            Some(function) if function.get("name").is_some() => function.clone(),
            _ => v,
        })
        .filter_map(|v| {
            let name = v.get("name")?.as_str()?.to_string();
            if !tools::is_known_tool(&name) {
                return None;
            }
            // Algunos modelos (llama3.1) escriben "parameters" en lugar de "arguments"
            let raw = v.get("arguments").or_else(|| v.get("parameters")).cloned().unwrap_or(Value::Null);
            let arguments = match raw {
                Value::String(s) => serde_json::from_str(&s).ok()?,
                other => other,
            };
            Some(ToolCall { function: FunctionCall { name, arguments } })
        })
        .collect()
}

fn looks_like_json(text: &str) -> bool {
    let t = text.trim();
    t.starts_with('{') || t.starts_with('[') || t.starts_with("```")
}

/// Muestra los argumentos de forma compacta: el contenido de archivos se resume en líneas.
fn summarize_args(args: &Value) -> String {
    let Some(obj) = args.as_object() else { return String::new() };
    obj.iter()
        .map(|(key, value)| match (key.as_str(), value.as_str()) {
            ("content", Some(s)) => format!("content: <{} líneas>", s.lines().count()),
            (_, Some(s)) => format!("{}: {}", key, s.chars().take(80).collect::<String>()),
            _ => format!("{}: {}", key, value),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Pide confirmación en la terminal. Con "t" se aprueban todas las acciones restantes de la tarea.
pub struct ConsoleApprover {
    approve_all: bool,
}

impl ConsoleApprover {
    pub fn new() -> Self {
        Self { approve_all: false }
    }
}

impl Approver for ConsoleApprover {
    fn approve(&mut self, description: &str) -> bool {
        println!("{}", format!("⚠️  {}", description).bright_yellow());
        if self.approve_all {
            println!("{}", "   ✓ aprobado automáticamente".bright_black());
            return true;
        }
        loop {
            print!("{}", "   ¿Permitir? [s]í / [n]o / [t]odo lo que queda: ".bright_green());
            let _ = io::stdout().flush();
            let mut answer = String::new();
            // Error o fin de la entrada (Ctrl+D): no se permite la acción
            if io::stdin().read_line(&mut answer).unwrap_or(0) == 0 {
                println!();
                return false;
            }
            match answer.trim().to_lowercase().as_str() {
                "s" | "si" | "sí" | "y" => return true,
                "n" | "no" => return false,
                "t" | "todo" => {
                    self.approve_all = true;
                    return true;
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn default_agents_file_is_valid() {
        let config = parse_config(DEFAULT_AGENTS).unwrap();
        let ids: Vec<_> = config.agents.iter().map(|a| a.id.as_str()).collect();
        assert_eq!(ids, vec!["codigo", "textos", "diseno", "datos", "investigador", "tests", "fixer"]);
        assert!(config.orchestrator.model.is_some());
        assert!(config.agents.iter().all(|a| !a.description.is_empty()));
        assert!(config.chat.web_tools);
    }

    #[test]
    fn rejects_invalid_agent_config() {
        let agent = |id: &str, tools: &str| format!("[[agent]]\nid = \"{}\"\nname = \"X\"\ntools = [{}]\nprompt = \"p\"\n", id, tools);
        assert!(parse_config("").is_err());
        assert!(parse_config(&agent("a", "\"borrar_todo\"")).is_err());
        assert!(parse_config(&agent("con espacio", "")).is_err());
        assert!(parse_config(&format!("{}{}", agent("a", ""), agent("a", ""))).is_err());
        let ok = parse_config(&agent("a", "\"read_file\"")).unwrap();
        assert_eq!(ok.agents[0].model, None);
        assert_eq!(ok.orchestrator.model, None);
        assert!(ok.chat.web_tools, "la búsqueda web está activada si no se configura");
        let off = parse_config(&format!("[chat]\nweb_tools = false\n{}", agent("a", ""))).unwrap();
        assert!(!off.chat.web_tools);
    }

    #[test]
    fn verification_config_defaults_and_limits() {
        let base = "[[agent]]\nid = \"a\"\nname = \"A\"\ntools = []\nprompt = \"p\"\n";
        let config = parse_config(base).unwrap();
        assert!(config.verification.enabled);
        assert_eq!(config.verification.max_cycles, 3);
        assert!(config.verification.is_verification_agent("tests") && config.verification.is_verification_agent("fixer"));
        assert!(!config.verification.is_verification_agent("a"));
        let custom = parse_config(&format!("[verification]\nmax_cycles = 2\ntests_agent = \"qa\"\n{}", base)).unwrap();
        assert_eq!((custom.verification.max_cycles, custom.verification.tests_agent.as_str()), (2, "qa"));
        assert!(parse_config(&format!("[verification]\nmax_cycles = 9\n{}", base)).is_err());
        let off = parse_config(&format!("[verification]\nenabled = false\n{}", base)).unwrap();
        assert!(!off.verification.is_verification_agent("tests"), "desactivada, tests puede recibir tareas");
    }

    #[test]
    fn parses_qwen3_coder_xml_tool_calls() {
        // Salida real de Qwen3-Coder-30B-A3B: los valores van sin comillas y pueden tener varias líneas
        let reply = "Voy a guardarlo.\n<tool_call>\n<function=write_file>\n<parameter=content>\nhola mundo\n{\"a\": 1}\n</parameter>\n\
            <parameter=path>\nprueba/saludo.txt\n</parameter>\n</function>\n</tool_call>\n\
            <tool_call>\n<function=edit_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=old_string>\n1\n</parameter>\n\
            <parameter=new_string>\n2\n</parameter>\n<parameter=replace_all>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let calls = parse_text_tool_calls(reply);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "write_file");
        assert_eq!(calls[0].function.arguments, json!({ "path": "prueba/saludo.txt", "content": "hola mundo\n{\"a\": 1}" }));
        // Los textos que parecen números siguen siendo texto; los booleanos del esquema se convierten
        assert_eq!(calls[1].function.arguments, json!({ "path": "a.txt", "old_string": "1", "new_string": "2", "replace_all": true }));
        assert!(parse_text_tool_calls("<function=borrar_todo>\n<parameter=x>\n1\n</parameter>\n</function>").is_empty());
    }

    #[test]
    fn splits_agent_id_from_task() {
        let agents = parse_config(DEFAULT_AGENTS).unwrap().agents;
        let (agent, task) = split_agent_task(&agents, "textos Escribe un eslogan");
        assert_eq!((agent.id.as_str(), task), ("textos", "Escribe un eslogan"));
        let (agent, task) = split_agent_task(&agents, "Crea main.py");
        assert_eq!((agent.id.as_str(), task), ("codigo", "Crea main.py"));
    }

    #[test]
    fn limits_visual_reviews_per_file() {
        let mut reviews = HashMap::new();
        let logo = json!({ "path": "diseno/logo.svg" });
        assert!(review_limit_reached(&mut reviews, REVIEW_TOOL, &logo).is_none());
        assert!(review_limit_reached(&mut reviews, REVIEW_TOOL, &json!({ "path": "./diseno/logo.svg" })).is_none());
        assert!(review_limit_reached(&mut reviews, REVIEW_TOOL, &logo).is_some());
        assert!(review_limit_reached(&mut reviews, REVIEW_TOOL, &json!({ "path": "index.html" })).is_none());
        assert!(review_limit_reached(&mut reviews, "read_file", &logo).is_none());
    }

    #[test]
    fn repeated_failed_commands_are_refused() {
        assert!(command_failed("Código de salida: 1\n--- stdout ---"));
        assert!(command_failed("Error: El comando superó el límite de 300 s"));
        assert!(!command_failed("Código de salida: 0\n--- stdout ---"));
        let (mut failed, mut timed_out) = (HashSet::new(), HashSet::new());
        let test = json!({ "command": "cargo  test" });
        assert!(repeated_failed_command(&failed, &timed_out, "run_command", &test).is_none());
        failed.insert(normalize_command("cargo test"));
        assert!(repeated_failed_command(&failed, &timed_out, "run_command", &test).is_some());
        assert!(repeated_failed_command(&failed, &timed_out, "run_command", &json!({ "command": "cargo build" })).is_none());
        assert!(repeated_failed_command(&failed, &timed_out, "read_file", &test).is_none());
        failed.clear();
        timed_out.insert(normalize_command("npx create-react-app ."));
        assert!(repeated_failed_command(&failed, &timed_out, "run_command", &json!({ "command": "npx create-react-app ." })).unwrap().contains("tiempo"));
    }

    #[test]
    fn parses_tool_call_written_as_text() {
        let calls = parse_text_tool_calls("{\n  \"name\": \"list_files\",\n  \"arguments\": {\n    \"path\": \"src\"\n  }\n}");
        assert_eq!(calls, vec![ToolCall { function: FunctionCall { name: "list_files".into(), arguments: json!({ "path": "src" }) } }]);
    }

    #[test]
    fn parses_a_bare_json_call_after_a_paragraph() {
        // Respuesta real de gemma4 contra ov-serve, con el envoltorio "tool_call" en singular
        let text = "Revisaré la lectura de `frases-motivacionales/script.js` usando un formato JSON válido.\n\n{\n  \"tool_call\": {\n    \"name\": \"read_file\",\n    \"arguments\": {\n      \"path\": \"frases-motivacionales/script.js\"\n    }\n  }\n}<turn|>";
        let calls = parse_text_tool_calls(text);
        assert_eq!(calls.len(), 1, "{:?}", calls);
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments["path"], "frases-motivacionales/script.js");
        // Con saltos de línea literales dentro del contenido
        let text = "Escribo el archivo:\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.txt\", \"content\": \"línea 1\nlínea 2\"}}";
        let calls = parse_text_tool_calls(text);
        assert_eq!(calls.len(), 1, "{:?}", calls);
        assert_eq!(calls[0].function.arguments["content"], "línea 1\nlínea 2");
        // Pegado al final de la frase o tras un marcador del modelo (respuestas reales de gemma4)
        for text in [
            "Empezaré leyendo `frases-motivacionales/style.css`.{\n  \"tool_calls\": [\n    {\n      \"name\": \"read_file\",\n      \"arguments\": {\n        \"path\": \"style.css\"\n      }\n    }\n  ]\n}<turn|>",
            "Primero, leyendo `script.js`.<channel|>{\n  \"tool_calls\": [{\"name\": \"read_file\", \"arguments\": {\"path\": \"style.css\"}}]\n}<turn|>",
        ] {
            let calls = parse_text_tool_calls(text);
            assert_eq!(calls.len(), 1, "{}", text);
            assert_eq!(calls[0].function.arguments["path"], "style.css");
        }
        // Un JSON que no nombra una herramienta no es una llamada
        assert!(parse_text_tool_calls("La configuración queda así:\n{\"name\": \"Ana\", \"edad\": 3}").is_empty());
        assert!(parse_text_tool_calls("El objeto {\"color\": \"rojo\"} no es una llamada").is_empty());
        assert!(parse_text_tool_calls("Texto normal sin llaves").is_empty());
    }

    #[test]
    fn parses_tool_calls_wrapped_in_a_tool_calls_object() {
        // Forma real de gemma4 contra ov-serve, y la de la API de Ollama/OpenAI con "function"
        let gemma = "{\n  \"tool_calls\": [\n    {\"name\": \"write_file\", \"arguments\": {\"path\": \"carta.txt\", \"content\": \"Antipasti\\nBruschetta\"}}\n  ]\n}";
        let calls = parse_text_tool_calls(gemma);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "write_file");
        assert_eq!(calls[0].function.arguments["path"], "carta.txt");
        let openai = r#"{"tool_calls": [{"function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}]}"#;
        let calls = parse_text_tool_calls(openai);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.arguments["path"], "a.txt");
    }

    #[test]
    fn parses_fenced_and_string_arguments() {
        let calls = parse_text_tool_calls("```json\n{\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"a.rs\\\"}\"}\n```");
        assert_eq!(calls[0].function.arguments, json!({ "path": "a.rs" }));
    }

    #[test]
    fn parses_several_calls_one_per_line() {
        let text = "{\"name\": \"write_file\", \"arguments\": {\"path\": \"suma.py\", \"content\": \"print(5)\"}}  \n{\"name\": \"run_command\", \"arguments\": {\"command\": \"python3 suma.py\"}}";
        let names: Vec<_> = parse_text_tool_calls(text).into_iter().map(|c| c.function.name).collect();
        assert_eq!(names, vec!["write_file", "run_command"]);
    }

    #[test]
    fn parses_fenced_calls_mixed_with_prose() {
        let text = "Primero leo el archivo:\n\n```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/total.js\"}}\n```\n\n\
                    Luego ejecuto los tests:\n\n```json\n{\n  \"name\": \"run_command\",\n  \"arguments\": {\"command\": \"npm test\"}\n}\n```\nCausa raíz: ...";
        let names: Vec<_> = parse_text_tool_calls(text).into_iter().map(|c| c.function.name).collect();
        assert_eq!(names, vec!["read_file", "run_command"]);
        assert!(parse_text_tool_calls("Un ejemplo:\n```js\nconst x = 1;\n```").is_empty(), "el código que no es una llamada se ignora");
    }

    #[test]
    fn accepts_parameters_as_arguments() {
        let calls = parse_text_tool_calls(r##"{"name": "write_file", "parameters": {"path": "README.md", "content": "# Hola"}}"##);
        assert_eq!(calls[0].function.arguments["path"], "README.md");
    }
    #[test]
    fn repairs_raw_and_triple_quoted_strings() {
        let text = "{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main.rs\"}}\n\
                    {\"name\": \"edit_file\", \"arguments\": {\"path\": \"src/main.rs\", \"old_string\": r#\"fn main() {\n}\"#, \
                    \"new_string\": r#\"fn main() {\n    println!(\"$1 {}\", 2);\n}\"#}}";
        let calls = parse_text_tool_calls(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].function.arguments["new_string"], "fn main() {\n    println!(\"$1 {}\", 2);\n}");
        let python = "{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.py\", \"content\": \"\"\"print(\"hola\")\n\"\"\"}}";
        assert_eq!(parse_text_tool_calls(python)[0].function.arguments["content"], "print(\"hola\")\n");
        // Un JSON válido que contiene r#"..."# escapado no se altera
        let valid = r###"{"name": "write_file", "arguments": {"path": "a.rs", "content": "let s = r#\"x\"#;"}}"###;
        assert_eq!(parse_text_tool_calls(valid)[0].function.arguments["content"], "let s = r#\"x\"#;");
    }

    #[test]
    fn escapes_literal_newlines_inside_strings() {
        let text = "{\"name\": \"write_file\", \"arguments\": {\"path\": \"src/main.rs\",\n \"content\": \"fn main() {\n\tprintln!(\\\"hola\\\");\n}\"}}";
        let calls = parse_text_tool_calls(text);
        assert_eq!(calls.len(), 1, "{}", text);
        assert_eq!(calls[0].function.arguments["content"], "fn main() {\n\tprintln!(\"hola\");\n}");
    }

    #[test]
    fn detects_malformed_tool_calls() {
        assert_eq!(attempted_tool_call("{\"name\": \"edit_file\", \"arguments\": {`roto`}}").as_deref(), Some("edit_file"));
        assert_eq!(attempted_tool_call("He terminado: el archivo tiene \"name\": \"Ana\"."), None);
        assert_eq!(attempted_tool_call("He creado src/main.rs."), None);
    }


    #[test]
    fn ignores_plain_text_and_unknown_tools() {
        assert!(parse_text_tool_calls("He terminado: creé main.rs").is_empty());
        assert!(parse_text_tool_calls("{\"name\": \"borrar_todo\", \"arguments\": {}}").is_empty());
    }
}

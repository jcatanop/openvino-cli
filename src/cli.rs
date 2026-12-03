use anyhow::{Context, Result};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use colored::*;
use std::collections::HashSet;
use chrono::Local;

use crate::ollama::{AgentMessage, OllamaClient, Message, ModelInfo};
use crate::library;
use crate::web_scraper::WebScraper;
use crate::persistence::ConversationManager;
use crate::agent::{parse_text_tool_calls, Agent, AgentsConfig, load_config, parse_config, DEFAULT_AGENTS, split_agent_task, ConsoleApprover, AGENTS_FILE};
use crate::tools::{self, Workspace, ACTIVATE_SKILL_TOOL, READ_SKILL_FILE_TOOL, READ_WEBPAGE_TOOL, REVIEW_TOOL, RUN_SKILL_SCRIPT_TOOL, SEARCH_LIBRARY_TOOL, WEB_SEARCH_TOOL};
use crate::skills;
use crate::skill_review;
use crate::council;
use crate::export;
use crate::memory;
use crate::data;
use crate::audio;
use crate::web_scraper::{execute_web_tool, is_web_tool, normalize_url, read_page, MAX_LOGGED_PAGE_CHARS};
use crate::orchestrator;
use crate::verify;
use crate::chat_log;
use crate::benchmark;

pub const WORKSPACE_DIR: &str = "./workspace";
/// La respuesta queda en la conversación y el modelo del chat (que no ve la imagen) la usa para
/// las preguntas siguientes: por eso se piden todos los datos visibles, no solo los de la pregunta.
const IMAGE_SYSTEM_PROMPT: &str = "Analizas imágenes para el usuario. Responde a su pregunta y, al final, añade una sección \
'Datos de la imagen' con TODOS los textos, cifras y etiquetas visibles (por ejemplo, el valor de cada barra de un gráfico \
o cada fila de una tabla), para que se pueda seguir trabajando con ellos sin ver la imagen. No inventes datos que no se vean. \
Responde en español.";
const DATA_AGENT: &str = "datos";
const DATA_DEFAULT_QUESTION: &str = "Haz un análisis general: resume los datos, calcula los totales y las cifras clave, \
identifica tendencias o patrones y destaca lo más relevante.";

const IMAGE_DEFAULT_QUESTION: &str = "Describe esta imagen con detalle. Si contiene texto, transcríbelo. \
Si es un gráfico o una tabla, explica qué datos muestra. Responde en español.";

/// Historial a partir del cual se resumen los mensajes antiguos. En CPU el modelo lee unos 55
/// tokens/s: 24.000 caracteres (~5.000 tokens) son ~1,5 min si Ollama no puede reutilizar su caché.
const COMPACT_THRESHOLD_CHARS: usize = 24_000;
/// Mensajes recientes que nunca se resumen
const KEEP_RECENT_MESSAGES: usize = 6;
const SUMMARY_PROMPT: &str = "Resume la conversación para que el asistente pueda continuarla sin los mensajes originales. \
Conserva los datos concretos: nombres, cifras, fechas, decisiones, preferencias del usuario, archivos o URLs mencionados \
y tareas pendientes. Si hay un resumen anterior, intégralo. Escribe en español, en viñetas, máximo 300 palabras.";
/// /web: caracteres de la página para un resumen, o si la página es corta
const WEB_SUMMARY_CHARS: usize = 12_000;
/// /web con pregunta: inicio de la página y fragmentos relevantes que se envían
const WEB_PAGE_START_CHARS: usize = 2_500;
const WEB_QUESTION_FRAGMENTS: usize = 5;

/// Fragmentos de documentos que recibe el modelo en modo /RAG_only
const RAG_ONLY_FRAGMENTS: usize = 5;
const RAG_ONLY_NOT_FOUND: &str = "No encontré esa información en los documentos proporcionados.";
const RAG_ONLY_NO_WEB: &str = "🔒 El modo solo documentos (/RAG_only) está activado: no se consulta internet. Desactívalo con /RAG_only off.";
const RAG_ONLY_PROMPT: &str = "Respondes preguntas usando EXCLUSIVAMENTE los fragmentos de documentos que acompañan a cada pregunta.
Reglas estrictas:
- Usa solo la información que aparece en los fragmentos. No uses tu conocimiento propio ni información externa.
- No supongas, no deduzcas más allá de lo escrito y no completes datos que no estén en los fragmentos.
- Si los fragmentos no contienen la respuesta, o solo la contienen en parte, dilo claramente: \
responde 'No encontré esa información en los documentos proporcionados.' o indica qué parte no aparece.
- Indica de qué documento sale cada dato.
- Responde en el idioma de la pregunta, aunque los documentos estén en otro idioma.";

/// Rondas de herramientas (biblioteca y web) como máximo antes de pedir al modelo que responda
const MAX_CHAT_TOOL_ROUNDS: usize = 4;

const CHAT_WEB_PROMPT: &str = "Tienes herramientas para buscar en internet (web_search) y leer páginas web (read_webpage).
Úsalas solo cuando la pregunta necesite información que no conoces con seguridad o que puede haber cambiado: \
versiones recientes, documentación de librerías o frameworks, errores concretos, noticias o datos actuales. \
Para conversación o preguntas generales que ya sabes responder, responde directamente sin buscar.
Después de buscar, lee con read_webpage la página más relevante (preferiblemente la documentación oficial) antes de responder. \
No inventes datos: si no encuentras la información, dilo. Responde en el idioma del usuario.";

pub struct ModelCLI {
    pub client: OllamaClient,
    pub model: String,
    pub messages: Vec<Message>,
    pub log_file: PathBuf,
    pub web_scraper: WebScraper,
    conversation_manager: ConversationManager,
    /// Modelos que rechazaron las herramientas en esta sesión (no se les vuelven a ofrecer)
    models_without_tools: HashSet<String>,
    /// Modo /RAG_only: responder solo con los documentos de doc_input
    rag_only: bool,
    /// Skills activados a mano con /skill <nombre> para esta conversación
    active_skills: Vec<String>,
    /// Resumen de los mensajes antiguos (conversaciones largas) y cuántos mensajes cubre
    summary: Option<String>,
    summarized: usize,
}

impl ModelCLI {
    pub fn new(model: String) -> Self {
        let log_dir = PathBuf::from("chat_logs");
        if !log_dir.exists() {
            std::fs::create_dir_all(&log_dir).expect("No se pudo crear el directorio de logs");
        }

        let timestamp = Local::now().format("%Y%m%d_%H%M%S");
        let log_file = log_dir.join(format!("conversacion_{}.txt", timestamp));

        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_file)
            .expect("No se pudo crear el archivo de log");

        writeln!(file, "=== Conversación ===").expect("Error escribiendo encabezado");
        writeln!(file, "Modelo: {}", model).expect("Error escribiendo modelo");
        writeln!(file, "Fecha: {}", Local::now().format("%Y-%m-%d %H:%M:%S")).expect("Error escribiendo fecha");
        writeln!(file, "================================\n").expect("Error escribiendo separador");

        println!("{} {}", "📝 Historial guardado en:".bright_yellow(), log_file.display().to_string().bright_cyan());

        {
            let library = library::global();
            if !library.is_empty() {
                let documents = library.entries().iter().filter(|e| e.kind == library::EntryKind::Document).count();
                println!("{} {} documentos y {} páginas web guardadas",
                    "📚 Biblioteca:".bright_yellow(), documents, library.entries().len() - documents);
            }
        }

        Self {
            client: OllamaClient::new(),
            model,
            messages: Vec::new(),
            log_file,
            web_scraper: WebScraper::new(),
            conversation_manager: ConversationManager::new(),
            models_without_tools: HashSet::new(),
            rag_only: false,
            active_skills: Vec::new(),
            summary: None,
            summarized: 0,
        }
    }

    fn append_to_log(&self, role: &str, content: &str) -> Result<()> {
        chat_log::append(&self.log_file, role, content)
    }

    pub async fn send_message(&mut self, user_input: String) -> Result<()> {
        self.send_message_with_history(user_input, None).await
    }

    /// Envía un mensaje. `history_text`: versión breve que se guarda en el historial en lugar
    /// del mensaje completo (p. ej. /web envía la página, pero en el historial queda una nota),
    /// para que los mensajes siguientes no tengan que volver a leer ese contenido.
    async fn send_message_with_history(&mut self, user_input: String, history_text: Option<String>) -> Result<()> {
        self.append_to_log("Usuario", &user_input)?;
        if self.rag_only {
            return self.answer_from_documents_only(user_input).await;
        }

        // Con modelos que admiten herramientas, el modelo consulta la biblioteca con search_library
        // cuando lo necesita. Con los que no, se busca antes de cada mensaje, como antes.
        let inject_library = !library::global().is_empty() && self.models_without_tools.contains(&self.model);
        let final_message = if !inject_library {
            user_input.clone()
        } else {
            println!("{}", "🔍 Buscando en tu biblioteca...".bright_yellow());
            
            let context = library::context_for(&self.client, &user_input, 5).await;
            
            if context.is_empty() {
                println!("{}", "⚠️ No encontré información relevante en tus documentos".bright_yellow());
                println!("{}", "💡 Sugerencia: Intenta con /search para ver qué términos funcionan".bright_cyan());
                user_input.clone()
            } else {
                println!("{}", "✅ Contexto encontrado! Procesando respuesta...".bright_green());
                
                format!(
                    "{}\n\n{}",
                    context, user_input
                )
            }
        };
        
        if final_message.len() > 500 {
            println!("{}", format!("📤 Prompt (primeros 500 chars):\n{}",
                final_message.chars().take(500).collect::<String>()).bright_black());
        }

        // Lo que quedará en el historial: sin el contexto de la biblioteca ni el contenido largo
        let stored_message = history_text.unwrap_or_else(|| user_input.clone());
        self.messages.push(Message {
            role: "user".to_string(),
            content: final_message,
        });
        self.maybe_compact(false).await;

        println!("{}", format!("\n🤖 {} está pensando...", self.model).bright_green());
        let assistant_response = self.answer_with_tools().await;
        if let Some(last) = self.messages.iter_mut().rev().find(|m| m.role == "user") {
            last.content = stored_message;
        }
        let assistant_response = assistant_response?;
        self.append_to_log(&self.model, &assistant_response)?;
        self.offer_to_remember(&user_input);

        self.messages.push(Message {
            role: "assistant".to_string(),
            content: assistant_response,
        });

        if self.messages.len() % 5 == 0 && self.messages.len() > 0 {
            let _ = self.save_conversation(None);
            println!("\n{}", "💾 Auto-guardado realizado.".bright_black());
        }

        Ok(())
    }

    /// Para /web con pregunta: el inicio de la página y los fragmentos relevantes para la pregunta
    /// (búsqueda híbrida solo en esa página). Si la página es corta, se envía entera.
    async fn page_content_for_question(&self, url: &str, text: &str, question: &str) -> String {
        if text.chars().count() <= WEB_SUMMARY_CHARS {
            return text.to_string();
        }
        let hits = library::hybrid_search(&self.client, question, WEB_QUESTION_FRAGMENTS, library::SearchFilter::Source(url.to_string())).await;
        if hits.is_empty() {
            return format!("{}\n\n[La página continúa; no se encontraron fragmentos relacionados con la pregunta.]",
                text.chars().take(WEB_SUMMARY_CHARS).collect::<String>());
        }
        let mut content = format!("INICIO DE LA PÁGINA:\n{}\n\nFRAGMENTOS RELACIONADOS CON LA PREGUNTA:\n",
            text.chars().take(WEB_PAGE_START_CHARS).collect::<String>());
        for hit in &hits {
            content.push_str(&format!("\n---\n{}\n", hit.chunk.text.trim()));
        }
        content
    }

    /// Mensajes que se envían al modelo: el resumen de lo antiguo (si lo hay) y los mensajes recientes.
    fn history_for_model(&self) -> Vec<AgentMessage> {
        let mut history = Vec::new();
        if let Some(summary) = &self.summary {
            history.push(AgentMessage::new("system", format!(
                "RESUMEN DE LA CONVERSACIÓN ANTERIOR (los mensajes originales ya no se muestran):\n{}", summary)));
        }
        history.extend(self.messages[self.summarized.min(self.messages.len())..].iter().map(|m| AgentMessage::new(&m.role, &m.content)));
        history
    }

    fn history_chars(&self) -> usize {
        self.summary.as_ref().map_or(0, |s| s.chars().count())
            + self.messages[self.summarized.min(self.messages.len())..].iter().map(|m| m.content.chars().count()).sum::<usize>()
    }

    /// Si el historial es largo, resume los mensajes antiguos en un párrafo y conserva los
    /// recientes. `force`: resumir aunque no se haya superado el umbral (/compact).
    pub async fn maybe_compact(&mut self, force: bool) {
        if !force && self.history_chars() < COMPACT_THRESHOLD_CHARS {
            return;
        }
        let Some(keep_from) = messages_to_summarize(self.messages.len(), self.summarized, KEEP_RECENT_MESSAGES) else {
            if force {
                println!("{}", "No hay mensajes antiguos que resumir.".bright_black());
            }
            return;
        };
        let old = &self.messages[self.summarized..keep_from];
        println!("{}", format!("🗜️  Resumiendo {} mensajes antiguos para que las respuestas sigan siendo rápidas...", old.len()).bright_black());
        let mut text = String::new();
        if let Some(previous) = &self.summary {
            text.push_str(&format!("RESUMEN ANTERIOR:\n{}\n\n", previous));
        }
        text.push_str("MENSAJES A RESUMIR:\n");
        for m in old {
            let who = if m.role == "user" { "Usuario" } else { "Asistente" };
            text.push_str(&format!("\n{}: {}\n", who, m.content.chars().take(4_000).collect::<String>()));
        }
        let messages = [AgentMessage::new("system", SUMMARY_PROMPT), AgentMessage::new("user", text)];
        let started = std::time::Instant::now();
        match self.client.chat_once(&self.model, &messages, &[], None, None).await {
            Ok(reply) if !reply.content.trim().is_empty() => {
                self.summary = Some(reply.content.trim().to_string());
                self.summarized = keep_from;
                println!("{}", format!("   ({} s) Historial resumido: {} caracteres.", started.elapsed().as_secs(), self.history_chars()).bright_black());
                let _ = self.append_to_log("Resumen de la conversación (para el modelo)", reply.content.trim());
            }
            Ok(_) => println!("{}", "⚠️  El resumen salió vacío; se mantiene el historial completo.".bright_yellow()),
            Err(e) => println!("{}", format!("⚠️  No se pudo resumir el historial ({:#}); se mantiene completo.", e).bright_yellow()),
        }
    }

    /// Borra la conversación actual (y su resumen).
    pub fn clear_history(&mut self) {
        self.messages.clear();
        self.summary = None;
        self.summarized = 0;
    }

    pub fn rag_only(&self) -> bool {
        self.rag_only
    }

    /// "/RAG_only [on|off]": activa o desactiva el modo de respuesta solo con los documentos.
    pub fn set_rag_only(&mut self, argument: &str) {
        let Some(enabled) = parse_toggle(argument, self.rag_only) else {
            println!("{}", "Uso: /RAG_only [on|off]  (sin argumento, cambia el estado actual)".bright_yellow());
            return;
        };
        self.rag_only = enabled;
        if !enabled {
            println!("{}", "🔓 Modo solo documentos DESACTIVADO: el modelo vuelve a usar su conocimiento, la biblioteca y la web.".bright_green());
            let _ = self.append_to_log("Sistema", "Modo /RAG_only desactivado");
            return;
        }
        println!("{}", "🔒 Modo solo documentos ACTIVADO".bright_green());
        println!("{}", "   Las respuestas se basan solo en tus documentos de doc_input: sin conocimiento propio del modelo,".bright_black());
        println!("{}", "   sin internet y sin las páginas web guardadas. Si no está en los documentos, lo dirá.".bright_black());
        let documents = library::global().document_count();
        if documents == 0 {
            println!("{}", "⚠️  No hay documentos en la biblioteca. Copia tus archivos en doc_input y ejecuta /load.".bright_yellow());
        } else {
            println!("{}", format!("   Documentos disponibles: {}", documents).bright_black());
        }
        let _ = self.append_to_log("Sistema", "Modo /RAG_only activado");
    }

    /// Respuesta en modo /RAG_only: se buscan fragmentos solo en los documentos de doc_input y el
    /// modelo responde únicamente con ellos. Si no se encuentra nada, no se consulta al modelo.
    async fn answer_from_documents_only(&mut self, question: String) -> Result<()> {
        let fragments = library::hybrid_search(&self.client, &question, RAG_ONLY_FRAGMENTS, library::SearchFilter::Documents).await;
        let answer = if fragments.is_empty() {
            // Sin fragmentos no hay nada en qué basarse: responder sin el modelo evita que adivine
            println!("{} {}", format!("{}:", self.model).bright_blue(), RAG_ONLY_NOT_FOUND);
            println!("{}", "   (No se encontraron fragmentos relacionados. Prueba con los términos que usa el documento; /search <término> ayuda a encontrarlos.)".bright_black());
            RAG_ONLY_NOT_FOUND.to_string()
        } else {
            let mut sources: Vec<String> = Vec::new();
            let mut context = String::new();
            for (i, hit) in fragments.iter().enumerate() {
                context.push_str(&format!("[Fragmento {} · {}]\n{}\n\n", i + 1, hit.chunk.source, hit.chunk.text.trim()));
                if !sources.contains(&hit.chunk.source) {
                    sources.push(hit.chunk.source.clone());
                }
            }
            println!("{}", format!("📄 Fragmentos de: {}", sources.join(", ")).bright_black());
            println!("{}", format!("\n🤖 {} está pensando...", self.model).bright_green());

            // Historial previo (preguntas y respuestas), y la pregunta actual con sus fragmentos
            let mut messages = vec![AgentMessage::new("system", RAG_ONLY_PROMPT)];
            messages.extend(self.history_for_model());
            messages.push(AgentMessage::new("user", format!(
                "FRAGMENTOS DE LOS DOCUMENTOS:\n\n{}PREGUNTA: {}", context, question
            )));

            let label = format!("{}:", self.model).bright_blue().to_string();
            let mut header_shown = false;
            let options = serde_json::json!({ "temperature": 0 });
            let reply = self.client.chat_stream(&self.model, &messages, &[], None, Some(&options), |text| {
                if !header_shown {
                    print!("{} ", label);
                    header_shown = true;
                }
                print!("{}", text);
                let _ = io::stdout().flush();
            }).await?;
            println!();
            // Si el modelo no encontró la respuesta en los fragmentos, no hay fuentes que citar
            if reply.content.trim_start().to_lowercase().starts_with("no encontré") {
                reply.content.trim_end().to_string()
            } else {
                let sources_text = format!("Fuentes: {}", sources.join(", "));
                println!("{}", sources_text.bright_black());
                format!("{}\n\n{}", reply.content.trim_end(), sources_text)
            }
        };

        self.messages.push(Message { role: "user".to_string(), content: question });
        self.append_to_log(&format!("{} (solo documentos)", self.model), &answer)?;
        self.messages.push(Message { role: "assistant".to_string(), content: answer });
        Ok(())
    }

    /// Obtiene la respuesta del modelo al historial actual, mostrándola a medida que llega.
    /// Si el modelo admite herramientas, puede consultar la biblioteca y (si está activado)
    /// buscar en internet y leer páginas antes de responder; las fuentes se añaden al final.
    async fn answer_with_tools(&mut self) -> Result<String> {
        let mut tools = self.chat_tools();
        let mut request = self.history_for_model();
        let mut sources: Vec<String> = Vec::new();
        let mut rounds = 0;
        // Las mismas instrucciones en todas las rondas: si cambia el principio del texto, Ollama
        // no puede reutilizar lo que ya leyó y vuelve a procesar todo el historial (medido: 0,7 s
        // frente a 75 s con 3.000 tokens de historial)
        let mut system_prompt = chat_system_prompt(&tools, &self.active_skills);

        let answer = loop {
            // En la última ronda no se ofrecen herramientas, para que el modelo responda
            let offered = if rounds < MAX_CHAT_TOOL_ROUNDS { tools.clone() } else { Vec::new() };
            let mut messages = Vec::new();
            if let Some(prompt) = &system_prompt {
                messages.push(AgentMessage::new("system", prompt.clone()));
            }
            messages.extend(request.iter().cloned());

            let label = format!("{}:", self.model).bright_blue().to_string();
            let mut header_shown = false;
            let result = self.client.chat_stream(&self.model, &messages, &offered, None, None, |text| {
                if !header_shown {
                    print!("{} ", label);
                    header_shown = true;
                }
                print!("{}", text);
                let _ = io::stdout().flush();
            }).await;
            if header_shown {
                println!();
            }
            let reply = match result {
                Err(e) if !offered.is_empty() && OllamaClient::is_tools_unsupported(&e) => {
                    println!("{}", format!("ℹ️  {} no admite herramientas: responde sin buscar en internet ni en la biblioteca por su cuenta.", self.model).bright_black());
                    self.models_without_tools.insert(self.model.clone());
                    tools.clear();
                    system_prompt = chat_system_prompt(&tools, &self.active_skills);
                    // Sin herramientas, añadir el contexto de la biblioteca al mensaje, como hace /load
                    let question = request.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone());
                    if let Some(question) = question {
                        let context = library::context_for(&self.client, &question, 5).await;
                        if let (false, Some(last)) = (context.is_empty(), request.iter_mut().rev().find(|m| m.role == "user")) {
                            last.content = format!("{}\n\n{}", context, last.content);
                        }
                    }
                    continue;
                }
                other => other?,
            };

            let mut calls = reply.tool_calls.clone();
            if calls.is_empty() && !offered.is_empty() {
                calls = parse_text_tool_calls(&reply.content).into_iter()
                    .filter(|c| is_web_tool(&c.function.name) || c.function.name == SEARCH_LIBRARY_TOOL || skills::is_skill_tool(&c.function.name))
                    .collect();
            }
            if calls.is_empty() {
                break reply.content;
            }

            rounds += 1;
            // Con llamadas nativas no se guarda el texto que las acompaña: puede ser un resultado
            // inventado antes de usar la herramienta (Mistral 7B lo hace)
            let content = if reply.tool_calls.is_empty() { reply.content.clone() } else { String::new() };
            request.push(AgentMessage { tool_calls: calls.clone(), content, ..reply });
            for call in calls {
                let name = call.function.name;
                let args = call.function.arguments;
                let (output, log_entry) = if is_web_tool(&name) {
                    let out = execute_web_tool(&self.web_scraper, &name, &args).await;
                    (out.for_model, Some((out.log_title, out.log_content)))
                } else if skills::is_skill_tool(&name) {
                    // En el chat, los scripts de skills se ejecutan en ./workspace
                    let text = skills::execute(&name, &args, Path::new(WORKSPACE_DIR), &mut ConsoleApprover::new()).await;
                    if name != ACTIVATE_SKILL_TOOL {
                        let detail = args.get("script").or_else(|| args.get("path")).and_then(|v| v.as_str()).unwrap_or("");
                        self.append_to_log(&format!("Skill · {}", name), &format!("{}\n{}", detail, text))?;
                    }
                    (text, None)
                } else if name == SEARCH_LIBRARY_TOOL {
                    let (text, found) = library::execute_search_tool(&self.client, &args).await;
                    for source in found {
                        if !sources.contains(&source) {
                            sources.push(source);
                        }
                    }
                    (text, None)
                } else {
                    (format!("Error: la herramienta '{}' no está disponible en el chat", name), None)
                };
                let detail = args.get("query").or_else(|| args.get("url")).and_then(|v| v.as_str()).unwrap_or("").to_string();
                if name == READ_WEBPAGE_TOOL && !output.starts_with("Error") && !sources.contains(&detail) {
                    sources.push(detail.clone());
                }
                if output.starts_with("Error") {
                    println!("{}", format!("   ↳ {}", output.lines().next().unwrap_or("")).bright_red());
                }
                // Guardar en el log la página o los resultados completos, para poder reutilizarlos
                if let Some((title, content)) = log_entry {
                    self.append_to_log(&title, &content)?;
                }
                request.push(AgentMessage::tool_result(&name, output));
            }
        };

        if sources.is_empty() {
            return Ok(answer);
        }
        let sources_text = format!("Fuentes consultadas:\n{}", sources.iter().map(|s| format!("- {}", s)).collect::<Vec<_>>().join("\n"));
        println!("{}", sources_text.bright_black());
        Ok(format!("{}\n\n{}", answer.trim_end(), sources_text))
    }

    /// "/image <ruta> | <pregunta>": pregunta al modelo con visión sobre una imagen. Sin pregunta,
    /// la describe y transcribe su texto. La respuesta queda en la conversación.
    pub async fn ask_about_image(&mut self, argument: &str) -> Result<()> {
        if self.rag_only {
            println!("{}", "🔒 El modo solo documentos (/RAG_only) está activado. Desactívalo con /RAG_only off.".bright_yellow());
            return Ok(());
        }
        let (path_text, question) = match argument.split_once('|') {
            Some((path, question)) => (path.trim(), question.trim()),
            None => (argument.trim(), ""),
        };
        if path_text.is_empty() {
            anyhow::bail!("Uso: /image <ruta de la imagen> | <pregunta>");
        }
        let path = expand_home(path_text);
        if !path.is_file() {
            anyhow::bail!("No existe la imagen '{}'", path.display());
        }
        let question = if question.is_empty() { IMAGE_DEFAULT_QUESTION } else { question };

        let config = load_config(Path::new(AGENTS_FILE))?;
        let vision = config.vision.as_ref().and_then(|v| v.model.clone())
            .context("No hay un modelo con visión configurado en la sección [vision] de agents.toml")?;
        self.ensure_model_installed(&vision, "visión").await?;
        let image = image_as_base64(&path).await?;

        self.append_to_log("Usuario (/image)", &format!("{}\n{}", path.display(), question))?;
        println!("{}", format!("\n🖼️  {} está mirando la imagen (1-2 minutos en CPU)...", vision).bright_green());
        let messages = [
            AgentMessage::new("system", IMAGE_SYSTEM_PROMPT),
            AgentMessage { images: vec![image], ..AgentMessage::new("user", question) },
        ];
        let label = format!("{}:", vision).bright_blue().to_string();
        let mut header_shown = false;
        let started = std::time::Instant::now();
        let think = config.vision.as_ref().and_then(|v| v.think);
        let reply = self.client.chat_stream(&vision, &messages, &[], think, None, |text| {
            if !header_shown {
                print!("{} ", label);
                header_shown = true;
            }
            print!("{}", text);
            let _ = io::stdout().flush();
        }).await?;
        println!("\n{}", format!("({} s)", started.elapsed().as_secs()).bright_black());
        self.append_to_log(&format!("{} (imagen)", vision), &reply.content)?;
        // En la conversación queda la pregunta y la respuesta, para poder seguir preguntando
        self.messages.push(Message { role: "user".into(), content: format!("[Imagen: {}] {}", path.display(), question) });
        self.messages.push(Message { role: "assistant".into(), content: reply.content.trim().to_string() });
        Ok(())
    }

    /// Si el mensaje incluye algo como "recuerda que..." o "me llamo...", propone guardarlo en la memoria.
    fn offer_to_remember(&self, user_input: &str) {
        let path = Path::new(memory::MEMORY_FILE);
        for fact in memory::suggest_all(user_input) {
            if memory::load(path).iter().any(|f| f.text.to_lowercase() == fact.to_lowercase()) {
                continue;
            }
            // Si cambia un dato que ya recordaba (otro nombre, otra empresa), la pregunta es si sustituirlo
            if !memory::same_topic(path, &fact).is_empty()
                || ask_yes_no(&format!("💾 ¿Quieres que recuerde esto en próximas sesiones? «{}»", fact)) {
                self.remember(&fact);
            }
        }
    }

    /// "/remember <dato>". Si ya había un dato del mismo tema, pregunta antes de sustituirlo.
    pub fn remember(&self, text: &str) {
        let path = Path::new(memory::MEMORY_FILE);
        let text = text.trim();
        let old = memory::same_topic(path, text);
        if !old.is_empty() {
            let list: Vec<String> = old.iter().map(|f| format!("«{}»", f.text)).collect();
            let topic = memory::topic_of(text).unwrap_or("este tema");
            if !ask_yes_no(&format!("🔁 Sobre {} recordaba {}. ¿Lo sustituyo por «{}»?", topic, list.join(" y "), text)) {
                println!("{}", "No guardé el dato nuevo: sigo recordando lo anterior.".bright_black());
                return;
            }
        }
        match memory::add(path, text) {
            Ok(memory::Added::New) => {
                println!("{}", format!("🧠 Lo recordaré: {}", text).bright_green());
                let _ = self.append_to_log("Memoria · nuevo dato", text);
            }
            Ok(memory::Added::Replaced(old)) => {
                let before: Vec<&str> = old.iter().map(|f| f.text.as_str()).collect();
                println!("{}", format!("🔁 Actualizado: «{}» → «{}»", before.join("», «"), text).bright_green());
                let _ = self.append_to_log("Memoria · dato actualizado", &format!("{} → {}", before.join(" | "), text));
            }
            Ok(memory::Added::Duplicate) => println!("{}", "Ya lo recordaba.".bright_black()),
            Err(e) => println!("{}: {:#}", "Error".bright_red(), e),
        }
    }

    /// "/memory": lista lo que el modelo recuerda.
    pub fn show_memory(&self) {
        let facts = memory::load(Path::new(memory::MEMORY_FILE));
        println!("\n{}", format!("=== MEMORIA ({}) ===", memory::MEMORY_FILE).bright_yellow());
        if facts.is_empty() {
            println!("{}", "No recuerdo nada todavía. Usa /remember <dato>, o dime \"recuerda que...\".".bright_black());
            return;
        }
        for (i, fact) in facts.iter().enumerate() {
            let topic = fact.topic.as_deref().map_or(String::new(), |t| format!("[{}] ", t));
            let date = match &fact.updated {
                Some(updated) => format!("({}, actualizado {})", fact.added, updated),
                None => format!("({})", fact.added),
            };
            println!("{}. {}{}  {}", i + 1, topic.bright_cyan(), fact.text, date.bright_black());
        }
        println!("{}", "Los datos con [tema] tienen un solo valor: uno nuevo del mismo tema sustituye al anterior.".bright_black());
        println!("{}", "Borrar un dato: /forget <número> · borrar todo: /forget all".bright_black());
    }

    /// "/forget <número>" o "/forget all"
    pub fn forget(&self, argument: &str) {
        let path = Path::new(memory::MEMORY_FILE);
        let argument = argument.trim();
        if argument == "all" {
            if ask_yes_no("¿Borrar todo lo que recuerdo?") {
                match memory::clear(path) {
                    Ok(n) => println!("{}", format!("🧹 Olvidé {} datos.", n).bright_green()),
                    Err(e) => println!("{}: {:#}", "Error".bright_red(), e),
                }
            }
            return;
        }
        match argument.parse::<usize>() {
            Ok(number) => match memory::remove(path, number) {
                Ok(fact) => println!("{}", format!("🧹 Olvidado: {}", fact.text).bright_green()),
                Err(e) => println!("{}: {:#}", "Error".bright_red(), e),
            },
            Err(_) => println!("{}", "Uso: /forget <número> (ver /memory) o /forget all".bright_yellow()),
        }
    }

    /// "/data <archivo> | <pregunta>": prepara los datos (CSV, Excel, OFX) y el agente analista
    /// responde escribiendo y ejecutando Python. "/data setup" instala pandas y matplotlib.
    pub async fn analyze_data(&mut self, argument: &str) -> Result<()> {
        let argument = argument.trim();
        if argument == "setup" {
            return self.setup_data_environment().await;
        }
        let (path_text, question) = match argument.split_once('|') {
            Some((path, question)) => (path.trim(), question.trim()),
            None => (argument, ""),
        };
        if path_text.is_empty() {
            anyhow::bail!("Uso: /data <archivo csv|xlsx|ods|ofx> | <pregunta>   o   /data setup");
        }
        let path = expand_home(path_text);
        anyhow::ensure!(path.is_file(), "No existe '{}'", path.display());
        let question = if question.is_empty() { DATA_DEFAULT_QUESTION } else { question };

        let config = load_config(Path::new(AGENTS_FILE))?;
        let agent = config.agents.iter().find(|a| a.id == DATA_AGENT)
            .with_context(|| format!("Falta el agente '{}' en {}", DATA_AGENT, AGENTS_FILE))?;
        let model = agent.model.clone().unwrap_or_else(|| self.model.clone());
        self.ensure_model_installed(&model, &agent.name).await?;

        // 1. Preparar los datos: CSV limpios en workspace/data y un perfil de cada tabla
        let tables = data::load(&path)?;
        let data_dir = Path::new(WORKSPACE_DIR).join(data::DATA_DIR);
        let mut profiles = Vec::new();
        println!("{}", format!("📊 {}:", path.display()).bright_yellow());
        for table in &tables {
            let csv = data::write_csv(table, &data_dir)?;
            let relative = Path::new(data::DATA_DIR).join(csv.file_name().unwrap_or_default());
            println!("{}", format!("   {} → {} ({} filas, {} columnas)", table.name, relative.display(), table.rows.len(), table.columns.len()).bright_black());
            for note in &table.notes {
                println!("{}", format!("   {}", note).bright_black());
            }
            profiles.push(data::profile(table, &relative));
        }

        // 2. El analista escribe y ejecuta los scripts
        let python = data::python_command();
        let libraries = data::has_analysis_libraries().await;
        if !libraries {
            println!("{}", "   (Sin pandas ni matplotlib: se usará Python estándar y no habrá gráficos. Para instalarlos: /data setup)".bright_black());
        }
        let briefing = format!(
            "DATOS DEL USUARIO (perfil calculado por el programa):\n{}\n\
             Ejecuta los scripts con: {} data/<script>.py\n\
             Librerías disponibles: {}\n\n\
             PREGUNTA DEL USUARIO: {}",
            profiles.join("\n"), python,
            if libraries { "pandas y matplotlib (y la biblioteca estándar de Python)" } else { "SOLO la biblioteca estándar de Python (csv, statistics, collections, datetime); NO hay pandas ni matplotlib" },
            question
        );
        let workspace = Workspace::new(WORKSPACE_DIR)?;
        println!("{}", format!("🤖 {} con {} (te pedirá confirmación para escribir y ejecutar los scripts)", agent.name, model).bright_green());
        self.append_to_log(&format!("Usuario (/data {})", path.display()), question)?;
        let summary = agent.run(&self.client, &model, &workspace, &briefing, config.vision.as_ref(),
            &mut ConsoleApprover::new(), Some(&self.log_file)).await?;
        println!("\n{} {}", format!("{}:", agent.name).bright_blue(), summary);
        self.append_to_log(&agent.name, &summary)?;
        self.messages.push(Message { role: "user".into(), content: format!("[Análisis de {}] {}", path.display(), question) });
        self.messages.push(Message { role: "assistant".into(), content: summary });
        Ok(())
    }

    /// "/data setup": crea un entorno de Python propio (.venv-data) con pandas y matplotlib.
    async fn setup_data_environment(&self) -> Result<()> {
        if data::has_analysis_libraries().await {
            println!("{}", format!("✅ pandas y matplotlib ya están disponibles ({}).", data::python_command()).bright_green());
            return Ok(());
        }
        println!("{}", "Se creará un entorno de Python propio del programa en ./.venv-data con uv (no modifica el Python del sistema)".bright_yellow());
        println!("{}", "y se descargarán desde PyPI pandas y matplotlib con sus dependencias (unos 60-80 MB).".bright_yellow());
        if !ask_yes_no("¿Instalar?") {
            println!("{}", "No se instaló nada. /data seguirá funcionando con Python estándar, sin gráficos.".bright_black());
            return Ok(());
        }
        let venv = Path::new(data::VENV_DIR);
        let uv_available = tokio::process::Command::new("uv").arg("--version").output().await.is_ok_and(|o| o.status.success());
        if uv_available {
            // Con uv: entorno e instalación mucho más rápidos que venv + pip
            if !venv.join("bin/python").exists() {
                let status = tokio::process::Command::new("uv").arg("venv").arg(venv).status().await
                    .context("No se pudo ejecutar uv venv")?;
                anyhow::ensure!(status.success(), "uv no pudo crear el entorno {}", venv.display());
            }
            let status = tokio::process::Command::new("uv").args(["pip", "install", "--python"]).arg(venv.join("bin/python"))
                .args(["pandas", "matplotlib"]).status().await
                .context("No se pudo ejecutar uv pip install")?;
            anyhow::ensure!(status.success(), "uv no pudo instalar pandas y matplotlib (¿hay conexión a internet?)");
        } else {
            println!("{}", "   (uv no está instalado; se usa python3 -m venv y pip)".bright_black());
            if !venv.join("bin/python").exists() {
                let status = tokio::process::Command::new("python3").args(["-m", "venv"]).arg(venv).status().await
                    .context("No se pudo ejecutar python3 -m venv")?;
                anyhow::ensure!(status.success(), "No se pudo crear el entorno ({}). En Debian/Ubuntu: sudo apt install python3-venv", venv.display());
            }
            let status = tokio::process::Command::new(venv.join("bin/pip"))
                .args(["install", "--disable-pip-version-check", "pandas", "matplotlib"]).status().await
                .context("No se pudo ejecutar pip")?;
            anyhow::ensure!(status.success(), "pip no pudo instalar pandas y matplotlib (¿hay conexión a internet?)");
        }
        anyhow::ensure!(data::has_analysis_libraries().await, "La instalación terminó, pero pandas o matplotlib no se pueden importar");
        println!("{}", "✅ Listo: /data usará pandas y podrá generar gráficos.".bright_green());
        self.append_to_log("Sistema", "Instalados pandas y matplotlib en ./.venv-data")?;
        Ok(())
    }

    /// "/audio <archivo> | <instrucción>": transcribe con whisper.cpp; guarda la transcripción en
    /// workspace/audio y en la biblioteca, y si hay instrucción se la pasa al modelo.
    /// "/audio setup" instala whisper.cpp y su modelo.
    pub async fn process_audio(&mut self, argument: &str) -> Result<()> {
        let argument = argument.trim();
        if argument == "setup" {
            if audio::is_installed() {
                println!("{}", "✅ whisper.cpp y su modelo ya están instalados.".bright_green());
                return Ok(());
            }
            println!("{}", "Se descargará whisper.cpp desde GitHub y se compilará en ./.whisper (unos minutos),".bright_yellow());
            println!("{}", format!("y se descargará su modelo '{}' desde Hugging Face (466 MB).", audio::MODEL_NAME).bright_yellow());
            if !ask_yes_no("¿Instalar?") {
                println!("{}", "No se instaló nada.".bright_black());
                return Ok(());
            }
            let started = std::time::Instant::now();
            audio::setup().await?;
            println!("{}", format!("✅ Listo en {} min. Ya puedes usar /audio <archivo>.", started.elapsed().as_secs() / 60).bright_green());
            self.append_to_log("Sistema", "Instalado whisper.cpp en ./.whisper")?;
            return Ok(());
        }
        let (path_text, instruction) = match argument.split_once('|') {
            Some((path, instruction)) => (path.trim(), instruction.trim()),
            None => (argument, ""),
        };
        if path_text.is_empty() {
            anyhow::bail!("Uso: /audio <archivo de audio o vídeo> | <instrucción>   o   /audio setup");
        }
        let path = expand_home(path_text);
        anyhow::ensure!(path.is_file(), "No existe '{}'", path.display());
        anyhow::ensure!(audio::is_installed(), "whisper.cpp no está instalado. Instálalo con /audio setup");

        println!("{}", format!("🎙️  Transcribiendo {} con whisper ({})...", path.display(), audio::MODEL_NAME).bright_yellow());
        let started = std::time::Instant::now();
        let transcript = audio::transcribe(&path, "auto").await?;
        anyhow::ensure!(!transcript.trim().is_empty(), "No se reconoció ninguna voz en el audio");
        println!("{}", format!("   ({} s, {} palabras)", started.elapsed().as_secs(), transcript.split_whitespace().count()).bright_black());

        // Guardar la transcripción en workspace/audio y en la biblioteca
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "audio".into());
        let dir = Path::new(WORKSPACE_DIR).join("audio");
        std::fs::create_dir_all(&dir)?;
        let file = dir.join(format!("{}.txt", orchestrator::slugify(&stem)));
        std::fs::write(&file, &transcript)?;
        let source = file.display().to_string().trim_start_matches("./").to_string();
        let saved = library::global().upsert(library::EntryKind::Audio, &source, &stem, &transcript, "");
        if let Err(e) = saved {
            println!("{}", format!("⚠️  No se pudo guardar en la biblioteca: {:#}", e).bright_yellow());
        } else {
            library::ensure_embeddings(&self.client, false).await;
        }
        self.append_to_log(&format!("Transcripción de {}", path.display()), &transcript)?;
        println!("{}", format!("📝 Transcripción guardada en {} y en la biblioteca.", file.display()).bright_green());

        if instruction.is_empty() {
            let preview: String = transcript.chars().take(600).collect();
            println!("{}{}", preview, if transcript.chars().count() > 600 { "\n..." } else { "" });
            println!("{}", format!("   Para trabajar con ella: /audio {} | <instrucción>, o pregúntame sobre la reunión.", path.display()).bright_black());
            return Ok(());
        }
        let prompt = format!("Transcripción del audio '{}':\n\n{}\n\nInstrucción: {}", stem, transcript, instruction);
        let note = format!("[Transcripción de {} guardada en {} y en la biblioteca] {}", stem, file.display(), instruction);
        self.send_message_with_history(prompt, Some(note)).await
    }

    /// "/export <archivo.md> [formato]" o "/export last [formato]": convierte a Word (por defecto),
    /// PDF, ODT o HTML. "last" exporta la última respuesta del modelo.
    pub async fn export(&self, argument: &str) -> Result<()> {
        let argument = argument.trim();
        if argument.is_empty() {
            anyhow::bail!("Uso: /export <archivo.md> [docx|pdf|odt|html]  o  /export last [docx|pdf|odt|html]");
        }
        // El formato es la última palabra si es un formato conocido (la ruta puede tener espacios)
        let (target, format) = match argument.rsplit_once(char::is_whitespace) {
            Some((rest, last)) if export::Format::parse(last).is_some() && !rest.trim().is_empty() =>
                (rest.trim(), export::Format::parse(last).unwrap()),
            _ => (argument, export::Format::Docx),
        };
        let input = if target == "last" {
            let answer = self.messages.iter().rev().find(|m| m.role == "assistant")
                .context("Todavía no hay ninguna respuesta del modelo que exportar")?;
            let dir = Path::new(WORKSPACE_DIR).join("exports");
            std::fs::create_dir_all(&dir)?;
            let file = dir.join(format!("respuesta-{}.md", Local::now().format("%Y%m%d-%H%M%S")));
            std::fs::write(&file, &answer.content)?;
            file
        } else {
            let path = expand_home(target);
            if path.is_file() {
                path
            } else {
                // Rutas relativas a workspace/ (p. ej. council/informe.md)
                let in_workspace = Path::new(WORKSPACE_DIR).join(target);
                anyhow::ensure!(in_workspace.is_file(), "No existe '{}'", target);
                in_workspace
            }
        };
        println!("{}", format!("📄 Exportando {} a {}...", input.display(), format.extension()).bright_yellow());
        let output = export::convert(&input, format).await?;
        println!("{}", format!("✅ Documento generado: {}", output.display()).bright_green());
        self.append_to_log("Exportación", &format!("{} → {}", input.display(), output.display()))?;
        Ok(())
    }

    /// "/refresh <url>": vuelve a descargar una página y actualiza su copia en la biblioteca.
    pub async fn refresh_page(&self, url: &str) -> Result<()> {
        let page = read_page(&self.web_scraper, url, true).await?;
        println!("{}", format!("✅ Página actualizada en la biblioteca ({} caracteres).", page.text.chars().count()).bright_green());
        self.append_to_log("Página web actualizada (/refresh)", &format!("URL: {}\n\n{}",
            page.url, page.text.chars().take(MAX_LOGGED_PAGE_CHARS).collect::<String>()))
    }

    /// "/council [consejo] <idea>": apertura independiente, pausa para el usuario, debate y
    /// síntesis del moderador; el informe se guarda en workspace/council/ y puede pasar a /project.
    pub async fn run_council(&mut self, input: &str) -> Result<()> {
        let councils = council::load_councils(Path::new(council::COUNCILS_FILE))?;
        if input.trim().is_empty() {
            show_councils(&councils);
            return Ok(());
        }
        let (council, idea) = council::split_council_idea(&councils, input);
        if idea.is_empty() {
            anyhow::bail!("Falta la idea. Uso: /council {} <idea>", council.id);
        }

        // Comprobar todos los modelos antes de empezar
        let mut members_models: Vec<(String, String)> = Vec::new();
        for member in &council.members {
            let model = council.member_model(member, &self.model).to_string();
            self.ensure_model_installed(&model, &member.name).await?;
            members_models.push((member.name.clone(), model));
        }
        let moderator_model = council.moderator(&self.model).to_string();
        self.ensure_model_installed(&moderator_model, "moderador del consejo").await?;

        let total = council.members.len() * (1 + council.debate_rounds) + 1;
        println!("\n{}", format!("🏛️  {} · {} miembros · {} intervenciones", council.name, council.members.len(), total).bright_yellow().bold());
        for (name, model) in &members_models {
            println!("{}", format!("   - {} ({})", name, model).bright_black());
        }
        println!("{}", "   Cada intervención tarda de segundos a un par de minutos en CPU.".bright_black());
        self.append_to_log(&format!("Usuario (/council {})", council.id), idea)?;
        let started = std::time::Instant::now();
        let mut transcript: Vec<council::Intervention> = Vec::new();

        // 1. Apertura: cada miembro analiza la idea sin ver a los demás
        println!("\n{}", "━━━ APERTURA ━━━".bright_yellow());
        let mut latest: Vec<council::Intervention> = Vec::new();
        let turns = council.members.iter().zip(&members_models).map(|(member, (_, model))| council::Turn {
            member: member.name.clone(),
            model: model.clone(),
            header: format!("🗣️  {} · apertura ({})", member.name, model),
            messages: with_memory(council::opening_messages(council, member, idea)),
            temperature: council::member_temperature(member),
        }).collect();
        for (member, result) in council::speak_all(&self.client, council.think, turns, council.parallel).await {
            match result {
                Ok(text) => {
                    let intervention = council::Intervention { member: member.clone(), phase: "Apertura".into(), text };
                    self.append_to_log(&format!("Consejo · {} · Apertura", member), &intervention.text)?;
                    latest.push(intervention.clone());
                    transcript.push(intervention);
                }
                Err(e) => println!("{}", format!("   ⚠️  {} no pudo intervenir: {:#}", member, e).bright_yellow()),
            }
        }
        if latest.is_empty() {
            anyhow::bail!("Ningún miembro pudo intervenir");
        }

        // 2. Turno del usuario
        println!("\n{}", "✋ Tu turno: añade un comentario u orientación para el debate.".bright_green());
        print!("{}", "   (Enter para continuar sin comentarios, 'fin' para pasar directamente a la síntesis): ".bright_green());
        io::stdout().flush()?;
        let mut answer = String::new();
        io::stdin().read_line(&mut answer)?;
        let answer = answer.trim().to_string();
        let skip_debate = answer.eq_ignore_ascii_case("fin");
        let user_note = (!answer.is_empty() && !skip_debate).then_some(answer);
        if let Some(note) = &user_note {
            self.append_to_log("Usuario (aporte al consejo)", note)?;
        }

        // 3. Debate
        if !skip_debate {
            for round in 1..=council.debate_rounds {
                println!("\n{}", format!("━━━ DEBATE · RONDA {} ━━━", round).bright_yellow());
                let mut next: Vec<council::Intervention> = Vec::new();
                // Cada miembro responde a la ronda anterior: las intervenciones de esta ronda son independientes
                let turns = council.members.iter().zip(&members_models).map(|(member, (_, model))| council::Turn {
                    member: member.name.clone(),
                    model: model.clone(),
                    header: format!("🗣️  {} · debate ({})", member.name, model),
                    messages: with_memory(council::debate_messages(council, member, idea, user_note.as_deref(), &latest, round)),
                    temperature: council::member_temperature(member),
                }).collect();
                for (member, result) in council::speak_all(&self.client, council.think, turns, council.parallel).await {
                    match result {
                        Ok(text) => {
                            let intervention = council::Intervention { member: member.clone(), phase: format!("Debate {}", round), text };
                            self.append_to_log(&format!("Consejo · {} · Debate {}", member, round), &intervention.text)?;
                            next.push(intervention.clone());
                            transcript.push(intervention);
                        }
                        Err(e) => println!("{}", format!("   ⚠️  {} no pudo intervenir: {:#}", member, e).bright_yellow()),
                    }
                }
                if !next.is_empty() {
                    latest = next;
                }
            }
        }

        // 4. Síntesis del moderador
        println!("\n{}", "━━━ SÍNTESIS ━━━".bright_yellow());
        let messages = with_memory(council::synthesis_messages(council, idea, user_note.as_deref(), &transcript));
        let report = council::speak(&self.client, &moderator_model, council.think, &messages, council::moderator_temperature(),
            &format!("🧑‍⚖️  Moderador ({})", moderator_model)).await?;
        self.append_to_log("Consejo · Moderador · Síntesis", &report)?;

        let dir = Path::new(WORKSPACE_DIR).join("council");
        std::fs::create_dir_all(&dir)?;
        let now = Local::now();
        let slug: String = orchestrator::slugify(idea).chars().take(40).collect::<String>().trim_end_matches('-').to_string();
        let file = dir.join(format!("{}-{}.md", if slug.is_empty() { "idea".to_string() } else { slug }, now.format("%Y%m%d-%H%M")));
        let document = council::render_document(council, idea, user_note.as_deref(), &report, &transcript, &members_models,
            &now.format("%Y-%m-%d %H:%M").to_string());
        std::fs::write(&file, document)?;
        println!("\n{}", format!("📄 Informe guardado en {} ({} min)", file.display(), started.elapsed().as_secs() / 60).bright_green());
        println!("{}", format!("   Para compartirlo en Word o PDF: /export {} docx  (o pdf)", file.display()).bright_black());

        // El informe queda en la conversación para poder hacer preguntas sobre él
        self.messages.push(Message { role: "user".into(), content: format!("Consejo sobre esta idea: {}", idea) });
        self.messages.push(Message { role: "assistant".into(), content: report.clone() });

        // 5. Pasar el resultado a /project
        if let Some(improved) = council::extract_section(&report, "Versión mejorada") {
            println!("{}", "Si la idea es algo que los agentes puedan construir (una web, un documento, un prototipo...),".bright_black());
            if ask_yes_no("¿Pasar la versión mejorada de la idea a /project?") {
                let brief = format!("{}\n\n(Definido por el {}; informe completo en {})", improved, council.name, file.display());
                self.run_new_project(&brief).await?;
            }
        }
        Ok(())
    }

    /// "/skills": lista los skills instalados, su estado de confianza y los que no son válidos.
    pub fn show_skills(&self) {
        let catalog = skills::catalog();
        println!("\n{}", format!("=== SKILLS ({}) ===", skills::SKILLS_DIR).bright_yellow());
        if catalog.items.is_empty() && catalog.invalid.is_empty() {
            println!("{}", "No hay skills. Crea uno con /skill new <nombre> o instala uno descargado con /skill install <carpeta o .zip>.".bright_black());
            return;
        }
        for item in &catalog.items {
            let active = if self.active_skills.contains(&item.skill.name) { " [activo]".bright_green().to_string() } else { String::new() };
            let status = match (item.trust, &item.entry) {
                (skills::Trust::Trusted, Some(e)) if e.origin == skills::Origin::Creado => "✅ creado por ti".bright_green().to_string(),
                (skills::Trust::Trusted, Some(e)) => format!("✅ instalado · riesgo {} · revisado {}", e.risk, e.reviewed).bright_green().to_string(),
                (skills::Trust::Modified, _) => "⚠️  cambió desde su revisión: /skill review para volver a revisarlo".bright_yellow().to_string(),
                _ => "⚠️  sin revisar: /skill review para revisarlo y habilitarlo".bright_yellow().to_string(),
            };
            println!("{}{}  {}", item.skill.name.bright_cyan(), active, status);
            println!("   {}", item.skill.description.chars().take(160).collect::<String>().bright_black());
        }
        for (dir, problems) in &catalog.invalid {
            println!("{}  {}", dir.bright_red(), "❌ no cumple el formato de skill:".bright_red());
            for problem in problems {
                println!("   - {}", problem);
            }
        }
        println!("{}", "Solo los skills ✅ están disponibles para el modelo. Activar a mano: /skill <nombre> · desactivar: /skill off".bright_black());
    }

    /// "/skill ...": off, install <ruta>, review <nombre>, new <nombre>, o <nombre> para activarlo.
    pub async fn skill_command(&mut self, argument: &str) -> Result<()> {
        let (sub, rest) = argument.split_once(char::is_whitespace).unwrap_or((argument, ""));
        match sub {
            "" => {
                println!("{}", "Uso: /skill <nombre> | /skill off | /skill new <nombre> | /skill install <carpeta o .zip> | /skill review <nombre>".bright_yellow());
                Ok(())
            }
            "install" => self.install_skill(rest.trim()).await,
            "new" => self.create_skill(rest.trim()).await,
            "review" => self.review_installed_skill(rest.trim()).await,
            _ => {
                self.toggle_skill(argument);
                Ok(())
            }
        }
    }

    /// Modelo (y think) para revisar y redactar skills: [skills] model, o el del orquestador, o el del chat.
    async fn skills_model(&self) -> Result<(String, Option<bool>)> {
        let config = load_config(Path::new(AGENTS_FILE))?;
        let (model, think) = match (&config.skills.model, &config.orchestrator.model) {
            (Some(m), _) => (m.clone(), config.skills.think),
            (None, Some(m)) => (m.clone(), config.orchestrator.think),
            (None, None) => (self.model.clone(), None),
        };
        self.ensure_model_installed(&model, "revisor de skills").await?;
        Ok((model, think))
    }

    /// Análisis automático + revisión del modelo + confirmación proporcional al riesgo.
    /// Devuelve el riesgo si el usuario acepta.
    async fn review_and_confirm(&self, skill: &skills::Skill, origin: &str, action: &str) -> Result<Option<skill_review::Risk>> {
        println!("{}", format!("🔍 Revisando la seguridad de '{}'...", skill.name).bright_yellow());
        if let Some(requirements) = &skill.compatibility {
            println!("{}", format!("   Requisitos que declara el skill: {}", requirements).bright_black());
        }
        let report = skill_review::scan(&skill.dir)?;
        let (model, think) = self.skills_model().await?;
        println!("{}", format!("   El modelo {} está leyendo el skill (puede tardar unos minutos)...", model).bright_black());
        let started = std::time::Instant::now();
        let review = skill_review::model_review(&self.client, &model, think, &skill.name, &skill.description, &skill.dir, &report).await;
        println!("{}", format!("   ({} s)", started.elapsed().as_secs()).bright_black());
        let risk = skill_review::overall_risk(&report, review.as_ref().ok());
        skill_review::print_report(&skill.name, origin, &report, review.as_ref(), &model, risk);
        self.append_to_log(&format!("Revisión de seguridad del skill {}", skill.name), &format!(
            "Origen: {}\nRiesgo global: {}\nHallazgos automáticos: {}\nRevisión del modelo: {}",
            origin, risk.label(), report.findings.len(),
            review.as_ref().map(|r| format!("{} — {}", r.risk, r.summary)).unwrap_or_else(|e| format!("no disponible ({:#})", e))
        ))?;

        let accepted = match risk {
            skill_review::Risk::Alto => {
                println!("{}", "⛔ Riesgo ALTO: no se recomienda instalarlo.".bright_red());
                print!("{}", format!("   Para {} igualmente, escribe su nombre ({}); Enter para cancelar: ", action, skill.name).bright_green());
                io::stdout().flush()?;
                let mut answer = String::new();
                io::stdin().read_line(&mut answer)?;
                answer.trim() == skill.name
            }
            skill_review::Risk::Medio => {
                println!("{}", "⚠️  Riesgo MEDIO: revisa los hallazgos antes de decidir.".bright_yellow());
                ask_yes_no(&format!("¿{} el skill '{}'?", capitalize(action), skill.name))
            }
            skill_review::Risk::Bajo => ask_yes_no(&format!("¿{} el skill '{}'?", capitalize(action), skill.name)),
        };
        Ok(accepted.then_some(risk))
    }

    /// "/skill install <carpeta o .zip>": revisa un skill descargado y, si lo aceptas, lo copia a skills/.
    async fn install_skill(&mut self, source: &str) -> Result<()> {
        if source.is_empty() {
            anyhow::bail!("Uso: /skill install <carpeta del skill o archivo .zip>");
        }
        let source_path = expand_home(source);
        if !source_path.exists() {
            anyhow::bail!("No existe '{}'", source_path.display());
        }
        // Un .zip se extrae en una carpeta temporal para revisarlo antes de instalar nada
        let temp = std::env::temp_dir().join(format!("ollama-cli-skill-{}", std::process::id()));
        let root = if source_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")) {
            let _ = std::fs::remove_dir_all(&temp);
            std::fs::create_dir_all(&temp)?;
            let status = tokio::process::Command::new("unzip").arg("-q").arg(&source_path).arg("-d").arg(&temp)
                .status().await.context("No se pudo ejecutar unzip (¿está instalado?)")?;
            if !status.success() {
                anyhow::bail!("unzip no pudo extraer {}", source_path.display());
            }
            temp.clone()
        } else {
            source_path.clone()
        };
        let result = self.install_from(&root, &source_path.display().to_string()).await;
        let _ = std::fs::remove_dir_all(&temp);
        result
    }

    async fn install_from(&mut self, root: &Path, origin: &str) -> Result<()> {
        let candidates = skill_review::find_skill_dirs(root);
        let skill_dir = match candidates.as_slice() {
            [] => anyhow::bail!("No se encontró ningún SKILL.md en {}", origin),
            [one] => one.clone(),
            many => {
                println!("{}", "Hay varios skills en esa ubicación. Instala uno indicando su carpeta:".bright_yellow());
                for dir in many {
                    println!("   /skill install {}", dir.display());
                }
                return Ok(());
            }
        };
        let skill = skills::load_downloaded_skill(&skill_dir).map_err(|problems| {
            anyhow::anyhow!("El skill no cumple el formato estándar:\n   - {}", problems.join("\n   - "))
        })?;
        let destination = Path::new(skills::SKILLS_DIR).join(&skill.name);
        if destination.exists() {
            println!("{}", format!("⚠️  Ya hay un skill '{}' instalado: si continúas, se reemplazará.", skill.name).bright_yellow());
        }
        let Some(risk) = self.review_and_confirm(&skill, origin, "instalar").await? else {
            println!("{}", "No se instaló el skill.".bright_yellow());
            return Ok(());
        };
        if destination.exists() {
            std::fs::remove_dir_all(&destination)?;
        }
        skill_review::copy_skill(&skill.dir, &destination)?;
        let installed = skills::load_skill(&destination).map_err(|p| anyhow::anyhow!("{}", p.join("; ")))?;
        skills::register(Path::new(skills::SKILLS_DIR), &installed, skills::Origin::Instalado, risk.label())?;
        println!("{}", format!("✅ Skill '{}' instalado en {} (riesgo {}).", installed.name, destination.display(), risk.label()).bright_green());
        println!("{}", "   El modelo ya puede usarlo; cada script que quiera ejecutar te pedirá confirmación.".bright_black());
        Ok(())
    }

    /// "/skill new <nombre>": crea un skill a partir de unas preguntas; el modelo redacta la
    /// descripción y las instrucciones y el programa genera un encabezado siempre válido.
    async fn create_skill(&mut self, name: &str) -> Result<()> {
        let problems = skills::name_problems(name, name);
        if !problems.is_empty() {
            anyhow::bail!("Nombre no válido: {}. Usa minúsculas, números y guiones, p. ej. /skill new actas-reunion", problems.join("; "));
        }
        if Path::new(skills::SKILLS_DIR).join(name).exists() {
            anyhow::bail!("Ya existe un skill llamado '{}'", name);
        }
        println!("{}", format!("🧩 Nuevo skill '{}'. Responde unas preguntas (Enter vacío para cancelar):", name).bright_green());
        let what = ask_line("¿Qué debe hacer el skill?")?;
        if what.is_empty() {
            println!("{}", "Cancelado.".bright_yellow());
            return Ok(());
        }
        let when = ask_line("¿Cuándo debe usarse? (p. ej. cuando pida un acta de reunión)")?;
        println!("{}", "Pasos, reglas o ejemplos importantes, uno por línea (línea vacía para terminar):".bright_cyan());
        let mut steps = Vec::new();
        loop {
            let line = ask_line("  ")?;
            if line.is_empty() {
                break;
            }
            steps.push(line);
        }

        let (model, think) = self.skills_model().await?;
        println!("{}", format!("✍️  {} está redactando el skill...", model).bright_yellow());
        let (description, instructions) = match draft_skill(&self.client, &model, think, name, &what, &when, &steps).await {
            Ok(draft) => draft,
            Err(e) => {
                println!("{}", format!("⚠️  El modelo no pudo redactarlo ({:#}); se crea directamente con tus respuestas.", e).bright_yellow());
                basic_skill_text(&what, &when, &steps)
            }
        };
        let content = skills::render_skill_md(name, &description, &instructions)?;
        println!("\n{}", "===== SKILL.md =====".bright_yellow());
        println!("{}", content);
        println!("{}", "====================".bright_yellow());
        if !ask_yes_no("¿Guardar este skill?") {
            println!("{}", "No se guardó.".bright_yellow());
            return Ok(());
        }
        let skill = skills::save_created_skill(Path::new(skills::SKILLS_DIR), name, &content)?;
        println!("{}", format!("✅ Skill '{}' creado en {}.", skill.name, skill.dir.display()).bright_green());
        println!("{}", "   Puedes editar SKILL.md cuando quieras y añadir carpetas references/, assets/ o scripts/.".bright_black());
        println!("{}", format!("   Pruébalo pidiendo algo que coincida con su descripción, o actívalo con /skill {}.", skill.name).bright_black());
        Ok(())
    }

    /// "/skill review <nombre>": revisa un skill copiado a mano en skills/ (o que cambió) y lo habilita.
    async fn review_installed_skill(&mut self, name: &str) -> Result<()> {
        if name.is_empty() {
            anyhow::bail!("Uso: /skill review <nombre>");
        }
        let catalog = skills::catalog();
        let Some(item) = catalog.items.iter().find(|i| i.skill.name == name) else {
            anyhow::bail!("No hay ningún skill válido llamado '{}' en {}. Usa /skills para ver la lista.", name, skills::SKILLS_DIR);
        };
        if item.entry.as_ref().is_some_and(|e| e.origin == skills::Origin::Creado) {
            println!("{}", "Este skill lo creaste tú con /skill new: no necesita revisión.".bright_black());
            return Ok(());
        }
        match self.review_and_confirm(&item.skill, &item.skill.dir.display().to_string(), "habilitar").await? {
            Some(risk) => {
                skills::register(Path::new(skills::SKILLS_DIR), &item.skill, skills::Origin::Instalado, risk.label())?;
                println!("{}", format!("✅ Skill '{}' habilitado (riesgo {}).", name, risk.label()).bright_green());
            }
            None => println!("{}", format!("El skill '{}' sigue deshabilitado. Puedes borrar su carpeta: {}/{}", name, skills::SKILLS_DIR, name).bright_yellow()),
        }
        Ok(())
    }

    /// "/skill <nombre>": activa un skill para esta conversación; "/skill off" desactiva todos.
    pub fn toggle_skill(&mut self, argument: &str) {
        let name = argument.trim();
        if name == "off" {
            self.active_skills.clear();
            println!("{}", "🧩 Skills activados a mano: ninguno.".bright_green());
            return;
        }
        match skills::catalog().find_trusted(name) {
            Some(skill) => {
                if !self.active_skills.contains(&skill.name) {
                    self.active_skills.push(skill.name.clone());
                }
                println!("{}", format!("🧩 Skill '{}' activado para esta conversación. El modelo seguirá sus instrucciones.", skill.name).bright_green());
                if self.models_without_tools.contains(&self.model) {
                    println!("{}", "   Este modelo no admite herramientas: podrá seguir las instrucciones, pero no leer archivos del skill ni ejecutar sus scripts.".bright_black());
                }
            }
            None => println!("{}", format!("No hay ningún skill disponible llamado '{}'. Usa /skills para ver la lista.", name).bright_yellow()),
        }
    }

    /// "/library": muestra el contenido de la biblioteca.
    pub fn show_library(&self) {
        let library = library::global();
        println!("\n{}", format!("=== BIBLIOTECA ({}) ===", library::LIBRARY_DIR).bright_yellow());
        if library.is_empty() {
            println!("{}", "Está vacía. Se llena al leer páginas web (/web o read_webpage) y con /load para tus documentos.".bright_black());
            return;
        }
        for kind in [library::EntryKind::Document, library::EntryKind::Web, library::EntryKind::Audio] {
            let entries: Vec<_> = library.entries().iter().filter(|e| e.kind == kind).collect();
            if entries.is_empty() {
                continue;
            }
            let title = match kind {
                library::EntryKind::Document => "Documentos",
                library::EntryKind::Web => "Páginas web",
                library::EntryKind::Audio => "Transcripciones de audio",
            };
            println!("{}", format!("{} ({}):", title, entries.len()).bright_green());
            for entry in entries {
                println!("  {}  {}", entry.source.bright_cyan(), format!("{} caracteres · actualizado {}", entry.chars, entry.updated).bright_black());
            }
        }
        let total: usize = library.entries().iter().map(|e| e.chars).sum();
        println!("{}", format!("Total: {} entradas, {} caracteres, {} fragmentos indexados.",
            library.entries().len(), total, library.index().chunks.len()).bright_black());
        println!("{}", "Actualizar una página: /refresh <url> · Quitar una entrada: /library remove <url o ruta>".bright_black());
    }

    /// "/library remove <origen>": quita una página o documento de la biblioteca.
    pub fn remove_from_library(&self, source: &str) -> Result<()> {
        let source = if source.starts_with("http") { normalize_url(source) } else { source.trim().trim_start_matches("./").to_string() };
        if library::global().remove(&source)? {
            println!("{}", format!("🗑️  Quitado de la biblioteca: {}", source).bright_green());
            if source.starts_with(library::DOCS_DIR.trim_start_matches("./")) {
                println!("{}", "   Si el archivo sigue en doc_input, el próximo /load lo volverá a añadir.".bright_black());
            }
        } else {
            println!("{}", format!("No hay nada en la biblioteca con el origen '{}'. Usa /library para ver el contenido.", source).bright_yellow());
        }
        Ok(())
    }

    /// Herramientas que se ofrecen al modelo del chat: search_library si la biblioteca tiene
    /// contenido y web_search/read_webpage si la búsqueda web está activada.
    fn chat_tools(&self) -> Vec<serde_json::Value> {
        if self.models_without_tools.contains(&self.model) {
            return Vec::new();
        }
        let mut names = Vec::new();
        if !library::global().is_empty() {
            names.push(SEARCH_LIBRARY_TOOL.to_string());
        }
        if !skills::catalog().trusted().is_empty() {
            names.extend([ACTIVATE_SKILL_TOOL, READ_SKILL_FILE_TOOL, RUN_SKILL_SCRIPT_TOOL].map(String::from));
        }
        if self.web_tools_enabled() {
            names.push(WEB_SEARCH_TOOL.to_string());
            names.push(READ_WEBPAGE_TOOL.to_string());
        }
        tools::definitions_for(&names)
    }

    /// Lee [chat] web_tools de agents.toml en cada mensaje, para que los cambios se apliquen sin reiniciar.
    fn web_tools_enabled(&self) -> bool {
        match load_config(Path::new(AGENTS_FILE)) {
            Ok(config) => config.chat.web_tools,
            Err(e) => {
                println!("{}", format!("⚠️  No se pudo leer {} ({:#}); el chat responde sin búsqueda web.", AGENTS_FILE, e).bright_yellow());
                false
            }
        }
    }

    pub async fn process_web_url(&mut self, url: &str, question: Option<&str>) -> Result<()> {
        if self.rag_only {
            println!("{}", RAG_ONLY_NO_WEB.bright_yellow());
            return Ok(());
        }
        // Usa la copia de la biblioteca si existe (para actualizarla: /refresh <url>)
        match read_page(&self.web_scraper, url, false).await {
            Ok(page) => {
                if page.saved_on.is_some() {
                    println!("{}", format!("   Para descargarla de nuevo: /refresh {}", page.url).bright_black());
                }
                // La página completa va al log (para reutilizarla); al modelo solo lo necesario
                self.append_to_log("Página web (/web)", &format!("URL: {}\n\n{}",
                    page.url, page.text.chars().take(MAX_LOGGED_PAGE_CHARS).collect::<String>()))?;
                let total = page.text.chars().count();
                let (prompt, note) = if let Some(q) = question {
                    let content = self.page_content_for_question(&page.url, &page.text, q).await;
                    (format!(
                        "He leído el siguiente contenido de la página web '{}':\n\n{}\n\nBasándote SOLO en este contenido, responde a la siguiente pregunta: {}\n\nSi la información no está en el texto, indícalo claramente.",
                        page.url, content, q
                    ), format!("[Consulté la página {} (guardada en la biblioteca)] {}", page.url, q))
                } else {
                    let content: String = page.text.chars().take(WEB_SUMMARY_CHARS).collect();
                    let continues = if total > WEB_SUMMARY_CHARS {
                        format!("\n\n[La página continúa: se muestran {} de {} caracteres.]", WEB_SUMMARY_CHARS, total)
                    } else {
                        String::new()
                    };
                    (format!(
                        "Por favor, proporciona un resumen claro y conciso del siguiente contenido de la página web '{}':\n\n{}{}",
                        page.url, content, continues
                    ), format!("[Resume la página {} (guardada en la biblioteca)]", page.url))
                };
                
                self.send_message_with_history(prompt, Some(note)).await?;
            }
            Err(e) => {
                println!("{}: {}", "Error al acceder a la URL".bright_red(), e);
                println!("{}", "💡 Sugerencia: Algunas páginas con JavaScript no se pueden extraer fácilmente.".bright_yellow());
                println!("{}", "   También puedes probar con: /wiki <término> para buscar en Wikipedia".bright_cyan());
            }
        }
        Ok(())
    }

    /// Ejecuta "/agent [id] <tarea>" con el agente indicado (o el primero de agents.toml).
    pub async fn run_agent(&mut self, input: &str) -> Result<()> {
        let config = load_config(Path::new(AGENTS_FILE))?;
        let (agent, task) = split_agent_task(&config.agents, input);
        if task.is_empty() {
            anyhow::bail!("Falta la tarea. Uso: /agent {} <tarea>", agent.id);
        }
        let model = agent.model.clone().unwrap_or_else(|| self.model.clone());
        self.ensure_model_installed(&model, &agent.name).await?;
        self.ensure_vision_installed(&config, std::slice::from_ref(agent)).await?;

        // Si la tarea nombra un proyecto de ./workspace, el agente trabaja dentro de él, con su lista de
        // archivos y su historial: sin eso, los modelos pequeños no miran el proyecto e inventan otro
        let project = orchestrator::mentioned_project(task, &existing_projects())
            .and_then(|folder| {
                let dir = Path::new(WORKSPACE_DIR).join(&folder);
                let snapshot = orchestrator::snapshot(&folder, &Workspace::new(&dir).ok()?).ok()?;
                Some((dir, snapshot))
            });
        let (workspace, briefing) = match &project {
            Some((dir, snapshot)) => {
                let workspace = Workspace::new(dir)?
                    .with_write_check(orchestrator::without_folder_prefix(Workspace::new(dir)?.root().to_path_buf(), snapshot.folder.clone()));
                println!("{}", format!("🤖 {} con {} en el proyecto workspace/{} ({} archivos)", agent.name, model, snapshot.folder,
                    snapshot.files.len()).bright_green());
                (workspace, orchestrator::existing_project_briefing(snapshot, task))
            }
            None => {
                let workspace = Workspace::new(WORKSPACE_DIR)?;
                println!("{}", format!("🤖 {} con {} en {}", agent.name, model, workspace.root().display()).bright_green());
                (workspace, task.to_string())
            }
        };
        println!("{}", "   Te pediré confirmación antes de escribir archivos o ejecutar comandos.".bright_black());
        self.append_to_log(&format!("Usuario (/agent {})", agent.id), task)?;

        let options = crate::agent::RunOptions { require_tool_use: true, ..Default::default() };
        let mut files = Vec::new();
        let summary = agent.run_tracked(&self.client, &model, &workspace, &briefing, config.vision.as_ref(), &mut ConsoleApprover::new(),
            Some(&self.log_file), options, &mut files).await?;
        println!("\n{} {}", format!("{}:", agent.name).bright_blue(), summary);
        if !files.is_empty() {
            println!("{}", format!("📄 Archivos creados o modificados: {}", files.join(", ")).bright_black());
        }
        self.append_to_log(&agent.name, &summary)?;
        Ok(())
    }

    /// "/project <descripción>": el orquestador planifica, pide confirmación y reparte
    /// las tareas entre los agentes, que trabajan en ./workspace/<carpeta del proyecto>.
    /// "/project <carpeta>: <cambios>": igual, pero sobre un proyecto existente.
    pub async fn run_project(&mut self, input: &str) -> Result<()> {
        self.run_project_inner(input, true).await
    }

    /// Planifica siempre un proyecto nuevo, sin interpretar "palabra: ..." como una carpeta
    /// existente (el texto viene del consejo y podría empezar así).
    pub async fn run_new_project(&mut self, description: &str) -> Result<()> {
        self.run_project_inner(description, false).await
    }

    async fn run_project_inner(&mut self, input: &str, allow_continue: bool) -> Result<()> {
        let config = load_config(Path::new(AGENTS_FILE))?;
        let planner_model = config.orchestrator.model.clone().unwrap_or_else(|| self.model.clone());
        self.ensure_model_installed(&planner_model, "orquestador").await?;

        // "carpeta: cambios", o "carpeta cambios" si la primera palabra es un proyecto existente
        let folder_prefix = if allow_continue { orchestrator::split_project_reference(input, &existing_projects()) } else { None };
        let (description, existing) = match folder_prefix {
            Some((folder, changes)) => {
                let root = Workspace::new(WORKSPACE_DIR)?;
                let dir = root.resolve(folder)?;
                if !dir.is_dir() {
                    anyhow::bail!(
                        "No existe el proyecto '{}' en {}.\n   Proyectos existentes: {}\n   \
                         Para crear un proyecto nuevo, descríbelo sin poner '<carpeta>:' al principio.",
                        folder, WORKSPACE_DIR, existing_projects().join(", ")
                    );
                }
                let project = orchestrator::snapshot(folder, &Workspace::new(&dir)?)?;
                println!("{}", format!("🧭 Planificando cambios en workspace/{} ({} archivos) con {}...",
                    folder, project.files.len(), planner_model).bright_yellow());
                (changes.to_string(), Some(project))
            }
            None => {
                println!("{}", format!("🧭 Planificando el proyecto con {}...", planner_model).bright_yellow());
                (input.to_string(), None)
            }
        };
        // 1. Análisis: tipo de proyecto, tecnologías, qué investigar y qué dudas tiene el orquestador
        let started = std::time::Instant::now();
        let analysis = orchestrator::analyze(&self.client, &planner_model, config.orchestrator.think, &description, existing.as_ref()).await?;
        let language = if analysis.language.trim().is_empty() { String::new() } else { format!(" en {}", analysis.language.trim()) };
        let dependencies = if analysis.dependencies.is_empty() { String::new() } else { format!(" · usa {}", analysis.dependencies.join(", ")) };
        println!("{}", format!("🔍 Tipo de proyecto: {}{}{}  ({} s)", analysis.kind_label(), language, dependencies, started.elapsed().as_secs()).bright_yellow());

        // 2. Dudas que cambiarían el plan: se preguntan antes de planificar
        let questions = analysis.questions();
        let description = if config.orchestrator.ask_questions && !questions.is_empty() {
            println!("{}", "❓ Antes de planificar, el orquestador tiene estas dudas (Enter: que decida él):".bright_green());
            let mut answers = Vec::new();
            for (i, question) in questions.iter().enumerate() {
                print!("{} ", format!("   {}. {}\n   >", i + 1, question).bright_green());
                io::stdout().flush()?;
                let mut answer = String::new();
                io::stdin().read_line(&mut answer)?;
                answers.push((question.clone(), answer.trim().to_string()));
            }
            orchestrator::with_clarifications(&description, &answers)
        } else {
            description
        };
        let description = description.as_str();

        // 3. Plan, con las tareas de investigación que haya decidido el análisis
        let started = std::time::Instant::now();
        let mut plan = orchestrator::plan(&self.client, &config, &planner_model, config.orchestrator.think, description, &analysis, existing.as_ref()).await?;
        println!("{}", format!("   ({} s)", started.elapsed().as_secs()).bright_black());
        orchestrator::print_plan(&plan, &config.agents);

        for task in &plan.tasks {
            let agent = config.agents.iter().find(|a| a.id == task.agent).expect("plan validado");
            let model = agent.model.clone().unwrap_or_else(|| self.model.clone());
            self.ensure_model_installed(&model, &agent.name).await?;
        }
        let planned: Vec<Agent> = config.agents.iter().filter(|a| plan.tasks.iter().any(|t| t.agent == a.id)).cloned().collect();
        self.ensure_vision_installed(&config, &planned).await?;
        // Los modelos de la verificación también se comprueban antes de empezar
        if config.verification.enabled {
            for id in [&config.verification.tests_agent, &config.verification.fixer_agent] {
                if let Some(agent) = config.agents.iter().find(|a| &a.id == id) {
                    let model = agent.model.clone().unwrap_or_else(|| self.model.clone());
                    self.ensure_model_installed(&model, &agent.name).await?;
                }
            }
        }

        // Un proyecto nuevo cuyo nombre coincide con una carpeta existente: o se continúa ese
        // proyecto o se usa otra carpeta, pero nunca se mezclan los archivos sin preguntar
        if existing.is_none() && Path::new(WORKSPACE_DIR).join(&plan.folder).exists() {
            println!("{}", format!("⚠️  Ya existe un proyecto en workspace/{}.", plan.folder).bright_yellow());
            if ask_yes_no(&format!("¿Aplicar esta petición a ese proyecto existente (s) o crear uno nuevo en otra carpeta (n)?")) {
                let continuation = format!("{}: {}", plan.folder, description);
                return Box::pin(self.run_project_inner(&continuation, true)).await;
            }
            plan.folder = free_project_folder(&plan.folder);
            println!("{}", format!("   El proyecto nuevo irá en workspace/{}", plan.folder).bright_black());
        }
        let project_dir = Path::new(WORKSPACE_DIR).join(&plan.folder);
        if !ask_yes_no("¿Ejecutar este plan?") {
            println!("{}", "Plan descartado. Puedes reformular la descripción y volver a intentarlo.".bright_yellow());
            return Ok(());
        }

        let workspace = Workspace::new(&project_dir)?;
        // Los agentes y la verificación reciben también el historial del proyecto, si lo hay
        let history = orchestrator::history_section(existing.as_ref().and_then(|p| p.history.as_deref()));
        let request = description;
        let description = format!("{}{}", request, history);
        let description = description.as_str();
        let clarifications = request.split_once("\n\nAclaraciones del usuario:").map_or(String::new(), |(_, c)| format!("\n\nAclaraciones del usuario:{}", c));
        self.append_to_log("Usuario (/project)", &format!("{}{}", input, clarifications))?;
        let started = std::time::Instant::now();
        let mut approver = ConsoleApprover::new();
        let outcomes = orchestrator::run_plan(&self.client, &config, &self.model, &workspace, description, &plan, &mut approver, Some(&self.log_file)).await;

        // Bucle pruebas → corrección → pruebas antes de dar el proyecto por terminado
        // Las tareas que fallaron se le indican a la verificación, para que el corrector las complete
        let unfinished: Vec<String> = outcomes.iter().filter(|o| o.result.is_err()).map(|o| format!("- {}", o.task)).collect();
        let verify_description = if unfinished.is_empty() {
            description.to_string()
        } else {
            format!("{}\n\nTAREAS QUE NO SE COMPLETARON (el proyecto no estará terminado hasta que se hagan):\n{}", description, unfinished.join("\n"))
        };
        let verification = if config.verification.enabled {
            let team: Vec<_> = outcomes.iter().map(|o| o.handoff.clone()).collect();
            Some(verify::verify_project(&self.client, &config, &self.model, &workspace, &verify_description, &team, &mut approver, Some(&self.log_file)).await?)
        } else {
            None
        };

        let completed = outcomes.iter().filter(|o| o.result.is_ok()).count();
        println!("\n{}", "=== RESULTADO DEL PROYECTO ===".bright_yellow());
        println!("Tareas completadas: {}/{}  ({} s)", completed, plan.tasks.len(), started.elapsed().as_secs());
        let mut report = String::new();
        for outcome in &outcomes {
            let status = if outcome.result.is_ok() { "✅" } else { "❌" };
            println!("{} [{}] {}", status, outcome.agent_name.bright_cyan(), outcome.task);
            report.push_str(&format!("{} [{}] {}\n", status, outcome.agent_name, outcome.task));
            if !outcome.handoff.files.is_empty() {
                println!("{}", format!("   📄 {}", outcome.handoff.files.join(", ")).bright_black());
                report.push_str(&format!("   Archivos: {}\n", outcome.handoff.files.join(", ")));
            }
        }
        let handoffs: Vec<_> = outcomes.iter().map(|o| o.handoff.clone()).collect();
        let pending = crate::handoff::all_pending(&handoffs);
        if !pending.is_empty() {
            println!("\n{}", "Pendiente según los agentes:".bright_yellow());
            for item in &pending {
                println!("   - {}", item);
            }
            report.push_str(&format!("Pendiente según los agentes:\n- {}\n", pending.join("\n- ")));
        }
        if let Some(outcome) = &verification {
            let checks = if outcome.checks.is_empty() { String::new() } else { format!(" ({})", outcome.checks.join(", ")) };
            let status = match outcome.status {
                verify::VerificationStatus::Passed if !unfinished.is_empty() =>
                    format!("⚠️  Las comprobaciones pasan{}, pero {} tarea(s) no se completaron: el proyecto puede estar incompleto",
                        checks, unfinished.len()).bright_yellow().bold().to_string(),
                verify::VerificationStatus::Passed =>
                    format!("✅ VERIFICADO en {} ciclo(s){}", outcome.cycles, checks).bright_green().bold().to_string(),
                verify::VerificationStatus::Failed =>
                    format!("❌ NO PASÓ la verificación tras {} ciclo(s){}: el proyecto no está terminado", outcome.cycles, checks).bright_red().bold().to_string(),
                verify::VerificationStatus::Unverifiable =>
                    "⚠️  SIN VERIFICAR: no se encontró nada que comprobar (ni build ni tests)".bright_yellow().bold().to_string(),
                verify::VerificationStatus::Skipped =>
                    "⚠️  SIN VERIFICAR: no se permitió ejecutar las comprobaciones".bright_yellow().bold().to_string(),
            };
            println!("\n{}", status);
            report.push_str(&format!("\nVerificación: {:?} en {} ciclo(s){}\n", outcome.status, outcome.cycles, checks));
            if let (verify::VerificationStatus::Failed, Some(failure)) = (&outcome.status, &outcome.last_failure) {
                let tail: String = failure.chars().rev().take(1_500).collect::<Vec<_>>().into_iter().rev().collect();
                println!("{}\n{}", "Último error:".bright_red(), tail.bright_black());
                println!("{}", format!("   Para seguir corrigiéndolo: /project {}: <describe el error o pega la salida>", plan.folder).bright_black());
                report.push_str(&format!("Último error:\n{}\n", failure));
            }
        }
        // Estado del proyecto para el próximo /project sobre esta carpeta
        let run = crate::project_state::ProjectRun {
            date: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
            request: request.to_string(),
            tasks: outcomes.iter().map(|o| o.handoff.clone()).collect(),
            verification: verification_line(verification.as_ref(), unfinished.len()),
            last_failure: verification.as_ref().and_then(|v| v.last_failure.clone()),
        };
        match crate::project_state::append_run(workspace.root(), run) {
            Ok(path) => println!("{}", format!("🗂️  Estado guardado en {}", path.display()).bright_black()),
            Err(e) => println!("{}", format!("⚠️  No se pudo guardar el estado del proyecto: {:#}", e).bright_yellow()),
        }
        let files = workspace.execute("list_files", &serde_json::json!({}), &mut approver).await;
        println!("\n{} {}\n{}", "📁 Archivos en".bright_yellow(), workspace.root().display(), files.bright_white());
        self.append_to_log("Orquestador", &format!("{}\nArchivos:\n{}", report, files))?;
        Ok(())
    }

    /// Si algún agente puede usar review_visual, su modelo con visión debe estar instalado.
    async fn ensure_vision_installed(&self, config: &AgentsConfig, agents: &[Agent]) -> Result<()> {
        if !agents.iter().any(|a| a.tools.iter().any(|t| t == REVIEW_TOOL)) {
            return Ok(());
        }
        match config.vision.as_ref().and_then(|v| v.model.as_deref()) {
            Some(model) => self.ensure_model_installed(model, "revisor visual").await,
            None => anyhow::bail!("Un agente usa {} pero falta la sección [vision] con un modelo en {}", REVIEW_TOOL, AGENTS_FILE),
        }
    }

    async fn ensure_model_installed(&self, model: &str, role: &str) -> Result<()> {
        if !matches!(self.client.verify_model(model).await, Ok(true)) {
            anyhow::bail!(
                "El modelo '{}' ({}) no está instalado. Cámbialo en {} o descárgalo con: ollama pull {}",
                model, role, AGENTS_FILE, model
            );
        }
        Ok(())
    }

    /// "/set_agents": prueba los modelos locales, recomienda uno por rol, deja elegir y
    /// actualiza agents.toml.
    pub async fn calibrate_models(&mut self) -> Result<()> {
        let config = load_config(Path::new(AGENTS_FILE))?;
        let ram = benchmark::total_ram_bytes();
        let mut candidates = Vec::new();
        println!("\n{}", "=== CALIBRACIÓN DE MODELOS ===".bright_yellow());
        let server = self.client.server_version().await.unwrap_or_else(|| "desconocida".to_string());
        println!("{}", format!("   Servidor {} (versión {})", crate::ollama::SERVER_URL, server).bright_black());
        for model in self.client.get_available_models().await {
            match benchmark::skip_reason(&model, ram) {
                Some(reason) => println!("{}", format!("   ➖ {} (se omite: {})", model.name, reason).bright_black()),
                None => candidates.push(model),
            }
        }
        if candidates.is_empty() {
            anyhow::bail!("No hay modelos locales que se puedan evaluar");
        }
        for (i, model) in candidates.iter().enumerate() {
            println!("{}", format_model_line(i + 1, model).bright_cyan());
        }
        println!("{}", "Cada modelo tarda de 2 a 10 minutos en CPU: 6 pruebas (herramientas, código, textos, diseño, planificación y visión).".bright_black());
        let selected = loop {
            print!("{}", "Modelos a evaluar (Enter = todos, o números separados por comas): ".bright_green());
            io::stdout().flush()?;
            let mut input = String::new();
            if io::stdin().read_line(&mut input)? == 0 {
                println!();
                anyhow::bail!("Calibración cancelada");
            }
            match parse_index_list(&input, candidates.len()) {
                Ok(indexes) => break indexes,
                Err(e) => println!("{} {}", "❌".bright_red(), e),
            }
        };

        let started = std::time::Instant::now();
        let mut reports = Vec::new();
        for (n, &i) in selected.iter().enumerate() {
            let model = &candidates[i];
            println!("\n{}", format!("▶ [{}/{}] {}", n + 1, selected.len(), model.name).bright_green().bold());
            reports.push(benchmark::evaluate_model(&self.client, model, &config).await);
        }
        print_benchmark_summary(&reports);
        println!("{}", format!("Tiempo total: {} min", started.elapsed().as_secs() / 60).bright_black());

        let mut assignments = Vec::new();
        for role in benchmark::roles(&config) {
            let (ranked, fit_count) = benchmark::rank_for_role(&role, &reports);
            println!("\n{}", role.label.bright_yellow());
            println!("   Actual: {}", role.current_model.as_deref().unwrap_or("modelo del chat").bright_white());
            let required: Vec<&str> = role.required.iter().map(|s| s.label()).collect();
            println!("   {}", format!("Debe superar: {}", required.join(" + ")).bright_black());
            for (i, report) in ranked.iter().enumerate() {
                let marks: String = role.required.iter()
                    .map(|s| format!("{} {}", match report.passed(*s) { Some(true) => "✅", Some(false) => "❌", None => "➖" }, s.label()))
                    .collect::<Vec<_>>()
                    .join("  ");
                let speed = report.tokens_per_second.map_or("? tok/s".to_string(), |t| format!("{:.1} tok/s", t));
                let tag = if i == 0 && fit_count > 0 { "  ← recomendado".bright_green().to_string() } else { String::new() };
                println!("   {}. {:<26} {}  {}{}", i + 1, report.model.name, marks, speed.bright_black(), tag);
            }
            let hint = if fit_count > 0 {
                "Enter = recomendado, k = mantener el actual"
            } else {
                "ninguno supera las pruebas; Enter o k = mantener el actual"
            };
            let choice = loop {
                print!("{}", format!("   Elige 1-{} ({}): ", ranked.len(), hint).bright_green());
                io::stdout().flush()?;
                let mut input = String::new();
                if io::stdin().read_line(&mut input)? == 0 {
                    // Fin de la entrada: mantener el modelo actual
                    input = "k".to_string();
                }
                match parse_role_choice(&input, ranked.len(), fit_count > 0) {
                    Some(choice) => break choice,
                    None => println!("{}", "   ❌ Opción no válida.".bright_red()),
                }
            };
            if let Some(i) = choice {
                let report = ranked[i];
                if role.current_model.as_deref() != Some(report.model.name.as_str()) {
                    assignments.push(benchmark::Assignment { key: role.key.clone(), model: report.model.name.clone(), think: report.think });
                }
                println!("{}", format!("   → {}", report.model.name).bright_cyan());
            } else {
                println!("{}", "   → se mantiene el actual".bright_black());
            }
        }

        if assignments.is_empty() {
            println!("\n{}", "No hay cambios que guardar.".bright_yellow());
            return Ok(());
        }
        println!("\n{}", "Cambios:".bright_yellow());
        for a in &assignments {
            let who = match &a.key {
                benchmark::RoleKey::Orchestrator => "orquestador".to_string(),
                benchmark::RoleKey::Vision => "revisor visual".to_string(),
                benchmark::RoleKey::Agent(id) => format!("agente {}", id),
            };
            let think = a.think.map_or(String::new(), |t| format!(" (think = {})", t));
            println!("   {} → {}{}", who, a.model.bright_cyan(), think);
        }
        if !ask_yes_no(&format!("¿Guardar estos cambios en {}?", AGENTS_FILE)) {
            println!("{}", "No se guardó nada.".bright_yellow());
            return Ok(());
        }
        let path = Path::new(AGENTS_FILE);
        let content = if path.exists() { std::fs::read_to_string(path)? } else { DEFAULT_AGENTS.to_string() };
        let updated = benchmark::apply_assignments(&content, &assignments)?;
        parse_config(&updated).context("La configuración resultante no es válida; no se guardó")?;
        if path.exists() {
            std::fs::copy(path, format!("{}.bak", AGENTS_FILE))?;
            println!("{}", format!("   Copia de seguridad: {}.bak", AGENTS_FILE).bright_black());
        }
        std::fs::write(path, updated)?;
        println!("{}", format!("✅ {} actualizado.", AGENTS_FILE).bright_green());
        Ok(())
    }

    /// Muestra los agentes de agents.toml y si su modelo está instalado.
    pub async fn list_agents(&self) -> Result<()> {
        let agents = load_config(Path::new(AGENTS_FILE))?.agents;
        let installed: Vec<String> = self.client.get_available_models().await.into_iter().map(|m| m.name).collect();

        println!("\n{}", format!("=== AGENTES ({}) ===", AGENTS_FILE).bright_yellow());
        for (i, agent) in agents.iter().enumerate() {
            let model = match &agent.model {
                Some(m) if installed.contains(m) => m.bright_green().to_string(),
                Some(m) => format!("{} {}", m.bright_red(), "(no instalado)".bright_red()),
                None => format!("{} (modelo del chat)", self.model).bright_green().to_string(),
            };
            let default = if i == 0 { " [por defecto]".bright_black().to_string() } else { String::new() };
            println!("{}{}  {}", agent.id.bright_cyan(), default, agent.name);
            println!("   Modelo: {}", model);
            println!("   Herramientas: {}", agent.tools.join(", ").bright_black());
        }
        println!("\n{}", "Uso: /agent <id> <tarea>   (edita agents.toml para cambiar modelos o instrucciones)".bright_black());
        Ok(())
    }

    pub async fn search_wikipedia(&mut self, query: &str) -> Result<()> {
        if self.rag_only {
            println!("{}", RAG_ONLY_NO_WEB.bright_yellow());
            return Ok(());
        }
        match self.web_scraper.search_wikipedia(query).await {
            Ok(content) => {
                let prompt = format!(
                    "Basándote en la siguiente información de Wikipedia, responde a la consulta del usuario de manera clara y precisa:\n\n{}\n\nConsulta original: {}",
                    content, query
                );
                self.send_message(prompt).await?;
            }
            Err(e) => {
                println!("{}: {}", "Error en búsqueda de Wikipedia".bright_red(), e);
            }
        }
        Ok(())
    }

    pub fn show_help(&self) {
        println!("\n{}", "=== Comandos disponibles ===".bright_yellow());
        println!("{}  - Salir del programa", "/exit".bright_cyan());
        println!("{}  - Limpiar pantalla y contexto", "/clear".bright_cyan());
        println!("{}  - Mostrar estadísticas", "/stats".bright_cyan());
        println!("{}  - Mostrar ubicación del log", "/log".bright_cyan());
        println!("{}  - Añadir los documentos de ./doc_input a la biblioteca", "/load".bright_cyan());
        println!("{}  - Buscar en documentos (debug)", "/search <término>".bright_cyan());
        println!("{}  - Diagnóstico RAG", "/debug".bright_cyan());
        println!("{}  - Leer una página web", "/web <URL>".bright_cyan());
        println!("{}  - Leer web y preguntar", "/web <URL> | <pregunta>".bright_cyan());
        println!("{}  - Buscar en Wikipedia", "/wiki <término>".bright_cyan());
        println!("{}  - Preguntar sobre una imagen (foto, captura, gráfico)", "/image <ruta> | <pregunta>".bright_cyan());
        println!("{}  - Analizar datos (CSV, Excel, OFX) con Python", "/data <archivo> | <pregunta>".bright_cyan());
        println!("{}  - Instalar pandas y matplotlib para /data", "/data setup".bright_cyan());
        println!("{}  - Transcribir un audio y trabajar con él (p. ej. hacer el acta)", "/audio <archivo> | <instrucción>".bright_cyan());
        println!("{}  - Instalar whisper.cpp para /audio", "/audio setup".bright_cyan());
        println!("{}  - Listar agentes de agents.toml", "/agents".bright_cyan());
        println!("{}  - Encargar una tarea a un agente en ./workspace", "/agent [id] <tarea>".bright_cyan());
        println!("{}  - El orquestador reparte un proyecto nuevo entre los agentes", "/project <descripción>".bright_cyan());
        println!("{}  - Continuar un proyecto existente de ./workspace", "/project <carpeta> <cambios>".bright_cyan());
        println!("{}  - Probar los modelos locales y asignarlos a cada rol", "/set_agents".bright_cyan());
        println!("{}  - Un consejo con varios roles debate una idea", "/council [consejo] <idea>".bright_cyan());
        println!("{}  - Ver los consejos disponibles", "/council".bright_cyan());
        println!("{}  - Responder solo con los documentos de doc_input", "/RAG_only [on|off]".bright_cyan());
        println!("{}  - Listar los skills instalados", "/skills".bright_cyan());
        println!("{}  - Activar un skill para la conversación (off: desactivar)", "/skill <nombre> | /skill off".bright_cyan());
        println!("{}  - Revisar la seguridad de un skill descargado e instalarlo", "/skill install <carpeta o .zip>".bright_cyan());
        println!("{}  - Revisar y habilitar un skill copiado a mano en ./skills", "/skill review <nombre>".bright_cyan());
        println!("{}  - Crear un skill nuevo con ayuda del modelo", "/skill new <nombre>".bright_cyan());
        println!("{}  - Ver la biblioteca (documentos y páginas guardadas)", "/library".bright_cyan());
        println!("{}  - Quitar una entrada de la biblioteca", "/library remove <url o ruta>".bright_cyan());
        println!("{}  - Volver a descargar una página de la biblioteca", "/refresh <url>".bright_cyan());
        println!("{}  - Cambiar de modelo", "/switch <modelo>".bright_cyan());
        println!("{}  - Guardar conversación", "/save [nombre]".bright_cyan());
        println!("{}  - Cargar conversación", "/context <nombre>".bright_cyan());
        println!("{}  - Listar conversaciones", "/history".bright_cyan());
        println!("{}  - Mostrar historial actual", "/show".bright_cyan());
        println!("{}  - Recordar un dato en todas las sesiones", "/remember <dato>".bright_cyan());
        println!("{}  - Ver lo que recuerdo / olvidar un dato", "/memory | /forget <número|all>".bright_cyan());
        println!("{}  - Resumir ya los mensajes antiguos de la conversación", "/compact".bright_cyan());
        println!("{}  - Exportar un Markdown a Word, PDF, ODT o HTML", "/export <archivo.md> [docx|pdf|odt|html]".bright_cyan());
        println!("{}  - Exportar la última respuesta del modelo", "/export last [docx|pdf|odt|html]".bright_cyan());
        println!("{}  - Mostrar esta ayuda", "/help".bright_cyan());
        println!();
        println!("{}", "=== Entrada Multilínea ===".bright_green());
        println!("{}  - Usa triple comillas para entrada multilínea", "\"\"\"".bright_cyan());
        println!("{}", "Ejemplo:".bright_white());
        println!("{}", "  Tú > \"\"\" Este es un texto".bright_black());
        println!("{}", "  ... con múltiples líneas".bright_black());
        println!("{}", "  ... y termina con \"\"\"".bright_black());
        println!();
    }

    pub fn show_stats(&self) {
        println!("\n{}", "=== Estadísticas de la sesión ===".bright_yellow());
        println!("Modelo actual: {}", self.model.bright_cyan());
        println!("Mensajes: {}", self.messages.len().to_string().bright_cyan());
        let summary = if self.summary.is_some() { format!(" (los {} primeros resumidos)", self.summarized) } else { String::new() };
        println!("Historial que lee el modelo: {} caracteres{}", self.history_chars().to_string().bright_cyan(), summary);
        {
            let library = library::global();
            println!("Biblioteca: {} entradas, {} fragmentos", library.entries().len().to_string().bright_cyan(), library.index().chunks.len().to_string().bright_cyan());
        }
        println!("Log: {}", self.log_file.display().to_string().bright_cyan());
        println!();
    }

    pub fn show_log_location(&self) {
        println!("\n{} {}", "📁 Archivo de log:".bright_yellow(), self.log_file.display().to_string().bright_cyan());
        println!("{} cat {}", "Para verlo:".bright_white(), self.log_file.display().to_string().bright_green());
        println!();
    }

    pub async fn search_documents(&self, query: &str) {
        if library::global().is_empty() {
            println!("{}", "⚠️ La biblioteca está vacía. Añade documentos con /load.".bright_yellow());
            return;
        }

        println!("{}", format!("🔎 Buscando: '{}'", query).bright_cyan());
        
        let results = library::hybrid_search(&self.client, query, 5, library::SearchFilter::All).await;
        if results.is_empty() {
            println!("{}", "🔍 No se encontraron resultados.".bright_yellow());
            println!("{}", "💡 Sugerencias:".bright_cyan());
            println!("   - Verifica que los documentos se cargaron correctamente");
            println!("   - Usa palabras más específicas o términos clave del documento");
            println!("   - Revisa con /stats cuántos fragmentos se cargaron");
            return;
        }

        println!("\n{}", "=== RESULTADOS DE BÚSQUEDA ===".bright_green());
        for (i, hit) in results.iter().enumerate() {
            // Cómo se encontró: por palabras, por significado (con su similitud) o por ambos
            let how = match (hit.by_words, hit.similarity) {
                (true, Some(s)) => format!("palabras + significado ({:.2})", s),
                (true, None) => "palabras".to_string(),
                (false, Some(s)) => format!("significado ({:.2})", s),
                (false, None) => String::new(),
            };
            println!("{}. [{}] {}", i + 1, hit.chunk.source.bright_cyan(), how.bright_black());
            println!("   {}", hit.chunk.text.chars().take(300).collect::<String>());
            println!();
        }
        
        println!("{}", "💡 Para preguntar sobre este documento, simplemente escribe tu pregunta.".bright_cyan());
    }

    pub fn debug_rag(&self) {
        library::global().index().debug_info();
    }

    /// "/load": sincroniza los documentos de ./doc_input con la biblioteca.
    pub async fn load_documents(&self) -> Result<()> {
        println!("{}", format!("📂 Revisando {}...", library::DOCS_DIR).bright_yellow());
        let report = library::sync_documents_with_ocr(Path::new(library::DOCS_DIR)).await?;
        if report.created_dir {
            println!("{}", format!("📁 Se creó la carpeta {}.", library::DOCS_DIR).bright_yellow());
            println!("{}", "   Copia ahí tus documentos (.pdf, .md, .txt) y vuelve a ejecutar /load.".bright_cyan());
            return Ok(());
        }
        for (source, error) in &report.errors {
            println!("{} {}: {}", "❌ Error procesando".bright_red(), source, error);
        }
        if !report.ocr.is_empty() {
            println!("{}", format!("🔍 Leídos con OCR: {}", report.ocr.join(", ")).bright_black());
        }
        library::ensure_embeddings(&self.client, true).await;
        let library = library::global();
        println!("{}", format!(
            "✅ Documentos: {} nuevos, {} actualizados, {} quitados, {} sin cambios. La biblioteca tiene {} entradas ({} fragmentos).",
            report.added.len(), report.updated.len(), report.removed.len(), report.unchanged,
            library.entries().len(), library.index().chunks.len()
        ).bright_green());
        Ok(())
    }

    pub async fn switch_model(&mut self, new_model: String, keep_context: bool) -> Result<()> {
        println!("{}", format!("🔄 Cambiando de {} a {}...", self.model, new_model).bright_yellow());
        
        match self.client.verify_model(&new_model).await {
            Ok(true) => {
                if !keep_context {
                    self.messages.clear();
                    println!("{}", "🧹 Historial limpiado.".bright_yellow());
                }
                self.model = new_model.clone();
                self.client.preload_in_background(&self.model);
                println!("{}", format!("✅ Modelo cambiado a: {} (cargándose en segundo plano)", self.model).bright_green());
                self.append_to_log("Sistema", &format!("Modelo cambiado a: {}", new_model))?;
                Ok(())
            }
            _ => {
                println!("{}", format!("⚠️ No se pudo verificar el modelo '{}'. Asegúrate de que esté descargado.", new_model).bright_yellow());
                Err(anyhow::anyhow!("Modelo no disponible"))
            }
        }
    }

    pub fn save_conversation(&self, name: Option<&str>) -> Result<PathBuf> {
        self.conversation_manager.save_conversation(&self.model, &self.messages, self.summary.as_deref(), self.summarized, name)
    }

    pub fn load_conversation(&mut self, name: &str) -> Result<()> {
        let saved = self.conversation_manager.load_conversation(name)?;
        
        self.messages = saved.messages;
        // El resumen guardado evita volver a resumir los mensajes antiguos al cargar
        self.summarized = saved.summarized.min(self.messages.len());
        self.summary = saved.summary.filter(|_| self.summarized > 0);
        
        println!("{}", "✅ Conversación cargada exitosamente".bright_green());
        println!("{} {}", "📝 Modelo original:", saved.model.bright_cyan());
        println!("{} {}", "📅 Creada:", saved.created_at.bright_cyan());
        println!("{} {}", "💬 Mensajes:", saved.message_count.to_string().bright_cyan());
        if self.summary.is_some() {
            println!("{}", format!("🗜️  Con el resumen de los {} primeros mensajes", self.summarized).bright_black());
        }
        
        if self.model != saved.model {
            println!("{}", format!("⚠️ La conversación fue creada con '{}' pero estás usando '{}'", saved.model, self.model).bright_yellow());
            println!("{}", "   Puedes continuar igualmente, pero la calidad puede variar.".bright_yellow());
        }
        
        Ok(())
    }

    pub fn list_conversations(&self) -> Result<()> {
        self.conversation_manager.list_conversations()
    }

    pub fn show_history(&self) {
        if self.messages.is_empty() {
            println!("{}", "💬 No hay mensajes en la conversación actual.".bright_yellow());
            return;
        }

        println!("\n{}", "=== HISTORIAL DE LA CONVERSACIÓN ===".bright_green());
        for (i, msg) in self.messages.iter().enumerate() {
            let role_color = if msg.role == "user" { "🟢" } else { "🔵" };
            let role_name = if msg.role == "user" { "Usuario" } else { self.model.as_str() };
            
            println!("{}", format!("{}. {} {}:", i + 1, role_color, role_name).bright_white());
            let preview = if msg.content.chars().count() > 100 {
                format!("{}...", msg.content.chars().take(100).collect::<String>())
            } else {
                msg.content.clone()
            };
            println!("   {}\n", preview);
        }
    }

    pub fn update_log_file(&mut self) -> Result<()> {
        let log_dir = PathBuf::from("chat_logs");
        if !log_dir.exists() {
            std::fs::create_dir_all(&log_dir)?;
        }

        let timestamp = Local::now().format("%Y%m%d_%H%M%S");
        let log_file = log_dir.join(format!("continuacion_{}.txt", timestamp));

        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_file)?;

        writeln!(file, "=== Conversación Continuada ===")?;
        writeln!(file, "Modelo: {}", self.model)?;
        writeln!(file, "Fecha continuacion: {}", Local::now().format("%Y-%m-%d %H:%M:%S"))?;
        writeln!(file, "================================\n")?;

        for msg in &self.messages {
            let role = if msg.role == "user" { "Usuario" } else { &self.model };
            writeln!(file, "[{}]:", role)?;
            writeln!(file, "{}\n---", msg.content)?;
        }

        self.log_file = log_file;
        println!("{} {}", "📝 Nuevo log creado:".bright_yellow(), self.log_file.display().to_string().bright_cyan());
        
        Ok(())
    }
}

fn print_benchmark_summary(reports: &[benchmark::ModelReport]) {
    println!("\n{}", "=== RESULTADOS ===".bright_yellow());
    let header: Vec<String> = benchmark::Skill::ALL.iter().map(|s| format!("{:<6}", s.label().chars().take(6).collect::<String>())).collect();
    println!("{:<26} {}  {:>9}  {:>6}", "Modelo", header.join(" "), "Velocidad", "Carga");
    for report in reports {
        let marks: Vec<String> = benchmark::Skill::ALL.iter()
            .map(|s| format!("{:<6}", match report.passed(*s) { Some(true) => "✅", Some(false) => "❌", None => "➖" }))
            .collect();
        let speed = report.tokens_per_second.map_or("?".to_string(), |t| format!("{:.1} t/s", t));
        println!("{:<26} {}  {:>9}  {:>5.0}s", report.model.name, marks.join(" "), speed, report.load_seconds);
    }
    println!("{}", "✅ superada  ❌ fallida  ➖ no aplicable".bright_black());
}

/// "1, 3" → [0, 2]. Vacío = todos.
fn parse_index_list(input: &str, count: usize) -> Result<Vec<usize>> {
    let input = input.trim();
    if input.is_empty() {
        return Ok((0..count).collect());
    }
    let mut indexes = Vec::new();
    for part in input.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let n: usize = part.parse().map_err(|_| anyhow::anyhow!("'{}' no es un número", part))?;
        if n == 0 || n > count {
            anyhow::bail!("{} está fuera del rango 1-{}", n, count);
        }
        if !indexes.contains(&(n - 1)) {
            indexes.push(n - 1);
        }
    }
    Ok(indexes)
}

/// Elección de modelo para un rol: Some(Some(i)) = el modelo i, Some(None) = mantener el actual,
/// None = entrada inválida. Enter elige el recomendado (el primero) si lo hay.
fn parse_role_choice(input: &str, count: usize, has_recommended: bool) -> Option<Option<usize>> {
    match input.trim().to_lowercase().as_str() {
        "" => Some(has_recommended.then_some(0)),
        "k" => Some(None),
        n => n.parse::<usize>().ok().filter(|n| (1..=count).contains(n)).map(|n| Some(n - 1)),
    }
}

/// Carpetas de proyectos dentro de ./workspace.
/// Primer nombre libre en ./workspace a partir de `folder`: "web", "web-2", "web-3"...
fn free_project_folder(folder: &str) -> String {
    (2..).map(|n| format!("{}-{}", folder, n))
        .find(|candidate| !Path::new(WORKSPACE_DIR).join(candidate).exists())
        .expect("hay infinitos nombres")
}

pub fn existing_projects() -> Vec<String> {
    let mut projects: Vec<String> = std::fs::read_dir(WORKSPACE_DIR)
        .map(|entries| entries.filter_map(|e| e.ok())
            .filter(|e| e.path().is_dir())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect())
        .unwrap_or_default();
    projects.sort();
    projects
}

/// Instrucciones de sistema del chat según las herramientas ofrecidas y los skills activados
/// a mano (None si no hay nada que indicar).
fn chat_system_prompt(offered: &[serde_json::Value], active_skills: &[String]) -> Option<String> {
    let offers = |name: &str| offered.iter().any(|t| t.pointer("/function/name").and_then(|n| n.as_str()) == Some(name));
    let mut parts = Vec::new();
    if let Some(memory) = memory::prompt_section(Path::new(memory::MEMORY_FILE)) {
        parts.push(memory);
    }
    let catalog = skills::catalog();
    for name in active_skills {
        if let Some(skill) = catalog.find_trusted(name) {
            parts.push(skills::activated_instructions(skill));
        }
    }
    if offers(ACTIVATE_SKILL_TOOL) {
        if let Some(section) = skills::prompt_section(&catalog) {
            parts.push(section);
        }
    }
    if offers(SEARCH_LIBRARY_TOOL) {
        if let Some(section) = library::global().prompt_section() {
            parts.push(section);
        }
    }
    if offers(WEB_SEARCH_TOOL) {
        parts.push(CHAT_WEB_PROMPT.to_string());
    }
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

/// Hasta qué mensaje (exclusivo) se resume: todos los no resumidos salvo los `keep` más recientes.
/// None si no queda nada nuevo que resumir.
fn messages_to_summarize(total: usize, summarized: usize, keep: usize) -> Option<usize> {
    let keep_from = total.saturating_sub(keep);
    (keep_from > summarized).then_some(keep_from)
}

/// "on"/"off" (o sí/no, 1/0) fijan el estado; vacío lo invierte. None si no se entiende.
fn parse_toggle(argument: &str, current: bool) -> Option<bool> {
    match argument.trim().to_lowercase().as_str() {
        "" => Some(!current),
        "on" | "si" | "sí" | "1" | "true" => Some(true),
        "off" | "no" | "0" | "false" => Some(false),
        _ => None,
    }
}

/// Añade los datos de la memoria a las instrucciones (primer mensaje) de una conversación.
fn with_memory(mut messages: Vec<AgentMessage>) -> Vec<AgentMessage> {
    if let (Some(section), Some(first)) = (memory::prompt_section(Path::new(memory::MEMORY_FILE)), messages.first_mut()) {
        if first.role == "system" {
            first.content = format!("{}\n\n{}", first.content, section);
        }
    }
    messages
}

fn show_councils(councils: &[council::Council]) {
    println!("\n{}", format!("=== CONSEJOS ({}) ===", council::COUNCILS_FILE).bright_yellow());
    for (i, c) in councils.iter().enumerate() {
        let default = if i == 0 { " [por defecto]".bright_black().to_string() } else { String::new() };
        println!("{}{}  {}", c.id.bright_cyan(), default, c.name);
        if !c.description.is_empty() {
            println!("   {}", c.description.bright_black());
        }
        let members: Vec<&str> = c.members.iter().map(|m| m.name.as_str()).collect();
        println!("   Miembros: {}", members.join(", "));
    }
    println!("\n{}", "Uso: /council [consejo] <idea>   (edita councils.toml para cambiar roles, modelos o crear consejos)".bright_black());
}

fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    chars.next().map_or(String::new(), |c| c.to_uppercase().collect::<String>() + chars.as_str())
}

const SKILL_WRITER_PROMPT: &str = "Redactas skills en el formato Agent Skills: instrucciones que un asistente de IA local \
(un modelo pequeño) seguirá para una tarea concreta.
- 'descripcion': una o dos frases que digan QUÉ hace el skill y CUÁNDO usarlo, con palabras clave que el usuario usaría. Máximo 300 caracteres.
- 'instrucciones': Markdown con un título, pasos numerados claros y breves, las reglas importantes y, si ayuda, un ejemplo corto \
de entrada y salida. Incluye cómo actuar ante datos que falten (nunca inventarlos). Máximo 60 líneas.
Respeta exactamente lo que pidió el usuario; no añadas funciones que no pidió. Escribe en español.";

/// Pide al modelo la descripción y las instrucciones de un skill nuevo.
async fn draft_skill(client: &OllamaClient, model: &str, think: Option<bool>, name: &str, what: &str, when: &str,
                     steps: &[String]) -> Result<(String, String)> {
    let request = format!(
        "Nombre del skill: {}\nQué debe hacer: {}\nCuándo usarlo: {}\nPasos o reglas del usuario:\n{}",
        name, what, if when.is_empty() { "(no indicado)" } else { when },
        if steps.is_empty() { "(ninguno)".to_string() } else { steps.iter().map(|s| format!("- {}", s)).collect::<Vec<_>>().join("\n") }
    );
    let schema = serde_json::json!({
        "type": "object",
        "properties": { "descripcion": { "type": "string" }, "instrucciones": { "type": "string" } },
        "required": ["descripcion", "instrucciones"],
    });
    let messages = [AgentMessage::new("system", SKILL_WRITER_PROMPT), AgentMessage::new("user", request)];
    let reply = client.chat_once(model, &messages, &[], think, Some(&schema)).await?;
    let draft: serde_json::Value = serde_json::from_str(reply.content.trim())?;
    let description = draft["descripcion"].as_str().unwrap_or("").trim().to_string();
    let instructions = draft["instrucciones"].as_str().unwrap_or("").trim().to_string();
    if description.is_empty() || instructions.is_empty() {
        anyhow::bail!("la respuesta del modelo está incompleta");
    }
    Ok((description.chars().take(1024).collect(), instructions))
}

/// Skill construido directamente con las respuestas del usuario (si el modelo no está disponible).
fn basic_skill_text(what: &str, when: &str, steps: &[String]) -> (String, String) {
    let description = if when.is_empty() { what.to_string() } else { format!("{} Úsalo {}", what.trim_end_matches('.'), when) };
    let mut instructions = format!("# Instrucciones\n\n{}\n", what);
    if !steps.is_empty() {
        instructions.push('\n');
        for (i, step) in steps.iter().enumerate() {
            instructions.push_str(&format!("{}. {}\n", i + 1, step));
        }
    }
    (description.chars().take(1024).collect(), instructions)
}

fn ask_line(question: &str) -> Result<String> {
    print!("{} ", question.bright_cyan());
    io::stdout().flush()?;
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    Ok(answer.trim().to_string())
}

/// Imagen en base64 para el modelo. PNG y JPEG se envían tal cual; otros formatos se convierten
/// a PNG con ffmpeg.
async fn image_as_base64(path: &Path) -> Result<String> {
    use base64::Engine;
    let extension = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let bytes = if matches!(extension.as_str(), "png" | "jpg" | "jpeg") {
        std::fs::read(path)?
    } else {
        let converted = std::env::temp_dir().join(format!("ollama-cli-image-{}.png", std::process::id()));
        let status = tokio::process::Command::new("ffmpeg").args(["-y", "-loglevel", "error", "-i"]).arg(path).arg(&converted)
            .status().await.context("No se pudo convertir la imagen (¿está instalado ffmpeg?)")?;
        anyhow::ensure!(status.success(), "ffmpeg no pudo convertir {} a PNG", path.display());
        let bytes = std::fs::read(&converted)?;
        let _ = std::fs::remove_file(&converted);
        bytes
    };
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

/// Acepta rutas con ~ (carpeta personal).
fn expand_home(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(path),
    }
}

fn ask_yes_no(question: &str) -> bool {
    loop {
        print!("{} ", format!("{} [s/n]:", question).bright_green());
        let _ = io::stdout().flush();
        let mut answer = String::new();
        if io::stdin().read_line(&mut answer).unwrap_or(0) == 0 {
            return false;
        }
        match answer.trim().to_lowercase().as_str() {
            "s" | "si" | "sí" | "y" => return true,
            "n" | "no" => return false,
            _ => {}
        }
    }
}

pub const APP_NAME: &str = env!("CARGO_PKG_NAME");

/// Versión completa: "0.2.0 (9f7b94d, 2026-09-30)". El commit y su fecha los pone
/// build.rs; si se compiló fuera de git, queda solo el número de versión.
pub fn version_string() -> String {
    let version = env!("CARGO_PKG_VERSION");
    let hash = env!("OV_CLIENT_GIT_HASH");
    let date = env!("OV_CLIENT_GIT_DATE");
    match (hash.is_empty(), date.is_empty()) {
        (true, _) => version.to_string(),
        (false, true) => format!("{} ({})", version, hash),
        (false, false) => format!("{} ({}, {})", version, hash, date),
    }
}

/// Encierra las líneas en un marco de ancho fijo. El ancho se mide en caracteres,
/// así que las líneas no deben llevar emojis (ocupan dos columnas y descuadran el marco).
fn boxed(lines: &[String]) -> Vec<String> {
    let width = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0) + 4;
    let mut out = vec![format!("╭{}╮", "─".repeat(width))];
    for line in lines {
        if line.is_empty() {
            out.push(format!("├{}┤", "─".repeat(width)));
        } else {
            let pad = width - 2 - line.chars().count();
            out.push(format!("│  {}{}│", line, " ".repeat(pad)));
        }
    }
    out.push(format!("╰{}╯", "─".repeat(width)));
    out
}

/// Resultado de la verificación en una línea, para el estado del proyecto.
fn verification_line(outcome: Option<&verify::VerificationOutcome>, unfinished: usize) -> String {
    let Some(outcome) = outcome else { return "sin verificación (desactivada)".to_string() };
    let checks = if outcome.checks.is_empty() { String::new() } else { format!(" ({})", outcome.checks.join(", ")) };
    match outcome.status {
        verify::VerificationStatus::Passed if unfinished > 0 =>
            format!("las comprobaciones pasan{}, pero {} tarea(s) no se completaron", checks, unfinished),
        verify::VerificationStatus::Passed => format!("verificado en {} ciclo(s){}", outcome.cycles, checks),
        verify::VerificationStatus::Failed => format!("no pasó la verificación tras {} ciclo(s){}", outcome.cycles, checks),
        verify::VerificationStatus::Unverifiable => "sin verificar: no había nada que comprobar".to_string(),
        verify::VerificationStatus::Skipped => "sin verificar: no se permitió ejecutar las comprobaciones".to_string(),
    }
}

pub fn show_welcome_banner() {
    let lines = [
        format!("{}  v{}", APP_NAME, version_string()),
        "Cliente de terminal para modelos de IA locales".to_string(),
        String::new(),
        format!("Servidor   {} (API de Ollama)", crate::ollama::SERVER_URL),
        "Incluye    chat, documentos (RAG), web, agentes".to_string(),
        "           y consejo de roles".to_string(),
    ];
    println!();
    for (i, line) in boxed(&lines).iter().enumerate() {
        // La primera línea de texto (nombre y versión) resaltada
        if i == 1 {
            println!("  {}", line.bright_cyan().bold());
        } else {
            println!("  {}", line.bright_green());
        }
    }
}

/// Resultado de interpretar lo que el usuario escribe en el menú de modelos.
#[derive(Debug, PartialEq)]
enum ModelChoice {
    Model(String),
    Manual,
    Exit,
    Invalid,
}

fn parse_model_choice(input: &str, models: &[ModelInfo]) -> ModelChoice {
    let input = input.trim();
    match input.to_lowercase().as_str() {
        "s" | "salir" => return ModelChoice::Exit,
        "m" => return ModelChoice::Manual,
        _ => {}
    }
    if let Ok(n) = input.parse::<usize>() {
        return match models.get(n.wrapping_sub(1)) {
            Some(m) => ModelChoice::Model(m.name.clone()),
            None => ModelChoice::Invalid,
        };
    }
    // También se acepta escribir el nombre exacto de un modelo de la lista
    match models.iter().find(|m| m.name == input) {
        Some(m) => ModelChoice::Model(m.name.clone()),
        None => ModelChoice::Invalid,
    }
}

fn format_model_line(index: usize, model: &ModelInfo) -> String {
    let mut details = Vec::new();
    if let Some(params) = &model.parameter_size {
        details.push(params.clone());
    }
    if model.is_remote {
        details.push("nube".to_string());
    } else if model.size_bytes > 0 {
        details.push(format!("{:.1} GB", model.size_bytes as f64 / 1e9));
    }
    if details.is_empty() {
        format!("{:>2}. {}", index, model.name)
    } else {
        format!("{:>2}. {}  ({})", index, model.name, details.join(", "))
    }
}

pub fn show_model_selection_menu(models: &[ModelInfo]) {
    println!("\n{}", "=== SELECCIÓN DE MODELO ===".bright_yellow());
    if models.is_empty() {
        println!("{}", "⚠️ No se encontraron modelos de chat instalados en Ollama.".bright_yellow());
        println!("{}", "   Descarga uno con: ollama pull <modelo>".bright_black());
    }
    for (i, model) in models.iter().enumerate() {
        println!("{}", format_model_line(i + 1, model).bright_cyan());
    }
    println!("{}", " m. Ingresar nombre manualmente".bright_white());
    println!("{}", " s. Salir".bright_red());
    println!();
}

pub async fn select_model(client: &OllamaClient) -> Result<String> {
    let models = client.get_available_models().await;

    loop {
        show_model_selection_menu(&models);

        let prompt = if models.is_empty() {
            "Selecciona una opción (m/s): ".to_string()
        } else {
            format!("Selecciona un modelo (1-{}, m, s): ", models.len())
        };
        print!("{}", prompt.bright_green());
        io::stdout().flush()?;

        let mut choice = String::new();
        if io::stdin().read_line(&mut choice)? == 0 {
            // Fin de la entrada (Ctrl+D): salir en lugar de repetir el menú sin fin
            choice = "s".to_string();
        }

        match parse_model_choice(&choice, &models) {
            ModelChoice::Model(model) => {
                println!("{}", format!("✅ Seleccionado: {}", model).bright_green());
                return Ok(model);
            }
            ModelChoice::Manual => {
                print!("{}", "Ingresa el nombre del modelo: ".bright_cyan());
                io::stdout().flush()?;
                let mut custom_model = String::new();
                io::stdin().read_line(&mut custom_model)?;
                let custom_model = custom_model.trim().to_string();
                if !custom_model.is_empty() {
                    println!("{}", format!("✅ Seleccionado: {}", custom_model).bright_green());
                    return Ok(custom_model);
                }
            }
            ModelChoice::Exit => {
                println!("{}", "¡Hasta luego!".bright_yellow());
                std::process::exit(0);
            }
            ModelChoice::Invalid => {
                println!("{}", "❌ Opción no válida.".bright_red());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxed_lines_share_the_same_width() {
        let lines = ["ov-client  v0.2.0".to_string(), String::new(), "Servidor   http://localhost:11434 (API de Ollama)".to_string()];
        let framed = boxed(&lines);
        assert_eq!(framed.len(), lines.len() + 2);
        let width = framed[0].chars().count();
        assert!(framed.iter().all(|l| l.chars().count() == width), "{:#?}", framed);
        assert!(framed[2].starts_with('├'));
    }

    #[test]
    fn version_string_starts_with_package_version() {
        assert!(version_string().starts_with(env!("CARGO_PKG_VERSION")));
        assert_eq!(APP_NAME, "ov-client");
    }

    fn models() -> Vec<ModelInfo> {
        ["gemma4:12b", "llama3.1:8b"].iter()
            .map(|n| ModelInfo { name: n.to_string(), parameter_size: None, size_bytes: 0, is_remote: false, capabilities: vec![] })
            .collect()
    }

    #[test]
    fn summarizes_all_but_the_recent_messages() {
        assert_eq!(messages_to_summarize(10, 0, 6), Some(4));
        assert_eq!(messages_to_summarize(12, 4, 6), Some(6), "continúa desde lo ya resumido");
        assert_eq!(messages_to_summarize(6, 0, 6), None, "no resume los recientes");
        assert_eq!(messages_to_summarize(9, 4, 6), None, "nada nuevo que resumir");
    }

    #[test]
    fn parses_toggle_arguments() {
        assert_eq!(parse_toggle("", false), Some(true));
        assert_eq!(parse_toggle(" ", true), Some(false));
        assert_eq!(parse_toggle("ON", false), Some(true));
        assert_eq!(parse_toggle("off", true), Some(false));
        assert_eq!(parse_toggle("quizás", true), None);
    }

    #[test]
    fn parses_index_lists() {
        assert_eq!(parse_index_list("", 3).unwrap(), vec![0, 1, 2]);
        assert_eq!(parse_index_list(" 3, 1 ,3", 3).unwrap(), vec![2, 0]);
        assert!(parse_index_list("4", 3).is_err());
        assert!(parse_index_list("a", 3).is_err());
    }

    #[test]
    fn parses_role_choices() {
        assert_eq!(parse_role_choice("\n", 3, true), Some(Some(0)));
        assert_eq!(parse_role_choice("", 3, false), Some(None));
        assert_eq!(parse_role_choice("K", 3, true), Some(None));
        assert_eq!(parse_role_choice("2", 3, true), Some(Some(1)));
        assert_eq!(parse_role_choice("4", 3, true), None);
    }

    #[test]
    fn selects_model_by_number() {
        assert_eq!(parse_model_choice("2\n", &models()), ModelChoice::Model("llama3.1:8b".into()));
    }

    #[test]
    fn selects_model_by_exact_name() {
        assert_eq!(parse_model_choice("gemma4:12b", &models()), ModelChoice::Model("gemma4:12b".into()));
    }

    #[test]
    fn rejects_out_of_range_numbers() {
        assert_eq!(parse_model_choice("0", &models()), ModelChoice::Invalid);
        assert_eq!(parse_model_choice("3", &models()), ModelChoice::Invalid);
    }

    #[test]
    fn handles_manual_and_exit() {
        assert_eq!(parse_model_choice("M", &models()), ModelChoice::Manual);
        assert_eq!(parse_model_choice("s", &models()), ModelChoice::Exit);
    }
}

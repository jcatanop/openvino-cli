use anyhow::Result;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use colored::*;
use futures_util::StreamExt;
use chrono::Local;

use crate::ollama::{OllamaClient, ChatRequest, Message, ModelInfo};
use crate::rag::RAGSystem;
use crate::web_scraper::WebScraper;
use crate::persistence::ConversationManager;
use crate::agent::{Agent, AgentsConfig, load_config, split_agent_task, ConsoleApprover, AGENTS_FILE};
use crate::tools::{Workspace, REVIEW_TOOL};
use crate::orchestrator;

pub const WORKSPACE_DIR: &str = "./workspace";

pub struct ModelCLI {
    pub client: OllamaClient,
    pub model: String,
    pub messages: Vec<Message>,
    pub log_file: PathBuf,
    pub rag: RAGSystem,
    pub web_scraper: WebScraper,
    conversation_manager: ConversationManager,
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

        let rag = RAGSystem::new("./doc_input");
        println!("{} {}", "📁 Directorio de documentos:".bright_yellow(), "./doc_input".bright_cyan());

        Self {
            client: OllamaClient::new(),
            model,
            messages: Vec::new(),
            log_file,
            rag,
            web_scraper: WebScraper::new(),
            conversation_manager: ConversationManager::new(),
        }
    }

    fn append_to_log(&self, role: &str, content: &str) -> Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_file)?;

        let timestamp = Local::now().format("%H:%M:%S");
        writeln!(file, "[{}] {}:", timestamp, role)?;
        writeln!(file, "{}", content)?;
        writeln!(file, "---")?;
        Ok(())
    }

    pub async fn send_message(&mut self, user_input: String) -> Result<()> {
        self.append_to_log("Usuario", &user_input)?;

        let final_message = if self.rag.chunks.is_empty() {
            user_input.clone()
        } else {
            println!("{}", "🔍 Buscando en tus documentos...".bright_yellow());
            
            let context = self.rag.get_relevant_context(&user_input, 5);
            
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

        self.messages.push(Message {
            role: "user".to_string(),
            content: final_message,
        });

        let request = ChatRequest {
            model: self.model.clone(),
            messages: self.messages.clone(),
            stream: true,
        };

        println!("{}", format!("\n🤖 {} está pensando...", self.model).bright_green());

        let response = self.client.send_message(&request).await?;

        let mut stream = response.bytes_stream();
        let mut assistant_response = String::new();

        print!("{} ", format!("{}:", self.model).bright_blue());

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if let Ok(text) = String::from_utf8(chunk.to_vec()) {
                for line in text.lines() {
                    if line.is_empty() { continue; }
                    
                    if let Ok(stream_resp) = serde_json::from_str::<crate::ollama::StreamResponse>(line) {
                        if let Some(msg) = stream_resp.message {
                            assistant_response.push_str(&msg.content);
                            print!("{}", msg.content);
                            io::stdout().flush()?;
                        }
                    }
                }
            }
        }

        println!();
        self.append_to_log(&self.model, &assistant_response)?;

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

    pub async fn process_web_url(&mut self, url: &str, question: Option<&str>) -> Result<()> {
        match self.web_scraper.fetch_url_text(url).await {
            Ok(content) => {
                let max_len = 200000;
                let trimmed_content = if content.chars().count() > max_len {
                    format!("{}... [texto truncado]", content.chars().take(max_len).collect::<String>())
                } else {
                    content
                };
                
                let prompt = if let Some(q) = question {
                    format!(
                        "He leído el siguiente contenido de la página web '{}':\n\n{}\n\nBasándote SOLO en este contenido, responde a la siguiente pregunta: {}\n\nSi la información no está en el texto, indícalo claramente.",
                        url, trimmed_content, q
                    )
                } else {
                    format!(
                        "Por favor, proporciona un resumen claro y conciso del siguiente contenido de la página web '{}':\n\n{}",
                        url, trimmed_content
                    )
                };
                
                self.send_message(prompt).await?;
            }
            Err(e) => {
                println!("{}: {}", "Error al acceder a la URL".bright_red(), e);
                println!("{}", "💡 Sugerencia: Algunas páginas con JavaScript no se pueden extraer fácilmente.".bright_yellow());
                println!("{}", "   También puedes probar con: /wiki <término> para buscar en Wikipedia".bright_cyan());
            }
        }
        Ok(())
    }

    /// Ejecuta "/agente [id] <tarea>" con el agente indicado (o el primero de agents.toml).
    pub async fn run_agent(&mut self, input: &str) -> Result<()> {
        let config = load_config(Path::new(AGENTS_FILE))?;
        let (agent, task) = split_agent_task(&config.agents, input);
        if task.is_empty() {
            anyhow::bail!("Falta la tarea. Uso: /agente {} <tarea>", agent.id);
        }
        let model = agent.model.clone().unwrap_or_else(|| self.model.clone());
        self.ensure_model_installed(&model, &agent.name).await?;
        self.ensure_vision_installed(&config, std::slice::from_ref(agent)).await?;

        let workspace = Workspace::new(WORKSPACE_DIR)?;
        println!("{}", format!("🤖 {} con {} en {}", agent.name, model, workspace.root().display()).bright_green());
        println!("{}", "   Te pediré confirmación antes de escribir archivos o ejecutar comandos.".bright_black());
        self.append_to_log(&format!("Usuario (/agente {})", agent.id), task)?;

        let summary = agent.run(&self.client, &model, &workspace, task, config.vision.as_ref(), &mut ConsoleApprover::new()).await?;
        println!("\n{} {}", format!("{}:", agent.name).bright_blue(), summary);
        self.append_to_log(&agent.name, &summary)?;
        Ok(())
    }

    /// "/proyecto <descripción>": el orquestador planifica, pide confirmación y reparte
    /// las tareas entre los agentes, que trabajan en ./workspace/<carpeta del proyecto>.
    pub async fn run_project(&mut self, description: &str) -> Result<()> {
        let config = load_config(Path::new(AGENTS_FILE))?;
        let planner_model = config.orchestrator.model.clone().unwrap_or_else(|| self.model.clone());
        self.ensure_model_installed(&planner_model, "orquestador").await?;

        println!("{}", format!("🧭 Planificando el proyecto con {}...", planner_model).bright_yellow());
        let started = std::time::Instant::now();
        let plan = orchestrator::plan(&self.client, &config, &planner_model, description).await?;
        println!("{}", format!("   ({} s)", started.elapsed().as_secs()).bright_black());
        orchestrator::print_plan(&plan, &config.agents);

        for task in &plan.tasks {
            let agent = config.agents.iter().find(|a| a.id == task.agent).expect("plan validado");
            let model = agent.model.clone().unwrap_or_else(|| self.model.clone());
            self.ensure_model_installed(&model, &agent.name).await?;
        }
        let planned: Vec<Agent> = config.agents.iter().filter(|a| plan.tasks.iter().any(|t| t.agent == a.id)).cloned().collect();
        self.ensure_vision_installed(&config, &planned).await?;

        let project_dir = Path::new(WORKSPACE_DIR).join(&plan.folder);
        if project_dir.exists() {
            println!("{}", format!("⚠️  La carpeta {} ya existe: los agentes podrán modificar su contenido.", project_dir.display()).bright_yellow());
        }
        if !ask_yes_no("¿Ejecutar este plan?") {
            println!("{}", "Plan descartado. Puedes reformular la descripción y volver a intentarlo.".bright_yellow());
            return Ok(());
        }

        let workspace = Workspace::new(&project_dir)?;
        self.append_to_log("Usuario (/proyecto)", description)?;
        let started = std::time::Instant::now();
        let mut approver = ConsoleApprover::new();
        let outcomes = orchestrator::run_plan(&self.client, &config, &self.model, &workspace, description, &plan, &mut approver).await;

        let completed = outcomes.iter().filter(|o| o.result.is_ok()).count();
        println!("\n{}", "=== RESULTADO DEL PROYECTO ===".bright_yellow());
        println!("Tareas completadas: {}/{}  ({} s)", completed, plan.tasks.len(), started.elapsed().as_secs());
        let mut report = String::new();
        for outcome in &outcomes {
            let status = if outcome.result.is_ok() { "✅" } else { "❌" };
            println!("{} [{}] {}", status, outcome.agent_name.bright_cyan(), outcome.task);
            report.push_str(&format!("{} [{}] {}\n", status, outcome.agent_name, outcome.task));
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
        println!("\n{}", "Uso: /agente <id> <tarea>   (edita agents.toml para cambiar modelos o instrucciones)".bright_black());
        Ok(())
    }

    pub async fn search_wikipedia(&mut self, query: &str) -> Result<()> {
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
        println!("{}  - Cargar documentos (RAG)", "/load".bright_cyan());
        println!("{}  - Buscar en documentos (debug)", "/search <término>".bright_cyan());
        println!("{}  - Diagnóstico RAG", "/debug".bright_cyan());
        println!("{}  - Leer una página web", "/web <URL>".bright_cyan());
        println!("{}  - Leer web y preguntar", "/web <URL> | <pregunta>".bright_cyan());
        println!("{}  - Buscar en Wikipedia", "/wiki <término>".bright_cyan());
        println!("{}  - Listar agentes de agents.toml", "/agentes".bright_cyan());
        println!("{}  - Encargar una tarea a un agente en ./workspace", "/agente [id] <tarea>".bright_cyan());
        println!("{}  - El orquestador reparte un proyecto entre los agentes", "/proyecto <descripción>".bright_cyan());
        println!("{}  - Cambiar de modelo", "/switch <modelo>".bright_cyan());
        println!("{}  - Guardar conversación", "/save [nombre]".bright_cyan());
        println!("{}  - Cargar conversación", "/context <nombre>".bright_cyan());
        println!("{}  - Listar conversaciones", "/history".bright_cyan());
        println!("{}  - Mostrar historial actual", "/show".bright_cyan());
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
        println!("Documentos: {} fragmentos", self.rag.chunks.len().to_string().bright_cyan());
        println!("Log: {}", self.log_file.display().to_string().bright_cyan());
        println!();
    }

    pub fn show_log_location(&self) {
        println!("\n{} {}", "📁 Archivo de log:".bright_yellow(), self.log_file.display().to_string().bright_cyan());
        println!("{} cat {}", "Para verlo:".bright_white(), self.log_file.display().to_string().bright_green());
        println!();
    }

    pub fn search_documents(&self, query: &str) {
        if self.rag.chunks.is_empty() {
            println!("{}", "⚠️ No hay documentos cargados. Usa /load primero.".bright_yellow());
            return;
        }

        println!("{}", format!("🔎 Buscando: '{}'", query).bright_cyan());
        
        let results = self.rag.search(query, 5);
        if results.is_empty() {
            println!("{}", "🔍 No se encontraron resultados.".bright_yellow());
            println!("{}", "💡 Sugerencias:".bright_cyan());
            println!("   - Verifica que los documentos se cargaron correctamente");
            println!("   - Usa palabras más específicas o términos clave del documento");
            println!("   - Revisa con /stats cuántos fragmentos se cargaron");
            return;
        }

        println!("\n{}", "=== RESULTADOS DE BÚSQUEDA ===".bright_green());
        for (i, (chunk, score)) in results.iter().enumerate() {
            println!("{}. [{}] Puntuación: {:.2}",
                i + 1,
                chunk.source.bright_cyan(),
                score
            );
            println!("   {}", chunk.text.chars().take(300).collect::<String>());
            println!();
        }
        
        println!("{}", "💡 Para preguntar sobre este documento, simplemente escribe tu pregunta.".bright_cyan());
    }

    pub fn debug_rag(&self) {
        self.rag.debug_info();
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
                println!("{}", format!("✅ Modelo cambiado a: {}", self.model).bright_green());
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
        self.conversation_manager.save_conversation(&self.model, &self.messages, name)
    }

    pub fn load_conversation(&mut self, name: &str) -> Result<()> {
        let saved = self.conversation_manager.load_conversation(name)?;
        
        self.messages = saved.messages;
        
        println!("{}", "✅ Conversación cargada exitosamente".bright_green());
        println!("{} {}", "📝 Modelo original:", saved.model.bright_cyan());
        println!("{} {}", "📅 Creada:", saved.created_at.bright_cyan());
        println!("{} {}", "💬 Mensajes:", saved.message_count.to_string().bright_cyan());
        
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

pub fn show_welcome_banner() {
    println!("{}", r#"
    ╔═══════════════════════════════════════════╗
    ║     Local CLI con RAG + Web               ║
    ║     Conexión: Ollama local                ║
    ║     📝 Guardado automático                ║
    ║     📚 RAG con documentos                 ║
    ║     🌐 Web scraping mejorado              ║
    ╚═══════════════════════════════════════════╝
    "#.bright_green());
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
        io::stdin().read_line(&mut choice)?;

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

    fn models() -> Vec<ModelInfo> {
        ["gemma4:12b", "llama3.1:8b"].iter()
            .map(|n| ModelInfo { name: n.to_string(), parameter_size: None, size_bytes: 0, is_remote: false })
            .collect()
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

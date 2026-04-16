use anyhow::Result;
use colored::*;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::collections::HashMap;
use futures_util::StreamExt;
use chrono::Local;
use walkdir::WalkDir;
use pdf_extract::extract_text;
use regex::Regex;
use scraper::{Html, Selector};

// ==================== ESTRUCTURAS PARA OLLAMA ====================

#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    stream: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct Message {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct StreamResponse {
    message: Option<Message>,
}

// ==================== SISTEMA RAG PARA DOCUMENTOS ====================

#[derive(Debug, Clone)]
struct DocumentChunk {
    text: String,
    source: String,
    page: Option<u32>,
}

struct RAGSystem {
    chunks: Vec<DocumentChunk>,
    term_frequencies: Vec<HashMap<String, usize>>,
    document_frequencies: HashMap<String, usize>,
    total_documents: usize,
    data_dir: PathBuf,
}

impl RAGSystem {
    fn new(data_dir: &str) -> Self {
        let data_dir = PathBuf::from(data_dir);
        if !data_dir.exists() {
            fs::create_dir_all(&data_dir).expect("No se pudo crear el directorio de datos");
        }

        Self {
            chunks: Vec::new(),
            term_frequencies: Vec::new(),
            document_frequencies: HashMap::new(),
            total_documents: 0,
            data_dir,
        }
    }

    fn load_documents(&mut self) -> Result<()> {
        println!("{}", "📂 Escaneando documentos...".bright_yellow());
        
        for entry in WalkDir::new(&self.data_dir)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            let path = entry.path();
            if path.is_file() {
                if let Some(ext) = path.extension() {
                    match ext.to_string_lossy().as_ref() {
                        "pdf" => self.process_pdf(path)?,
                        "txt" | "md" | "text" => self.process_text(path)?,
                        _ => continue,
                    }
                }
            }
        }

        self.calculate_document_frequencies();
        println!("{}", format!("✅ Documentos procesados: {} fragmentos", self.chunks.len()).bright_green());
        Ok(())
    }

    fn process_pdf(&mut self, path: &Path) -> Result<()> {
        println!("{} {}", "📄 Procesando PDF:".bright_cyan(), path.display());
        let text = extract_text(path)?;
        let chunks = self.split_into_chunks(&text);
        
        for chunk in chunks {
            self.chunks.push(DocumentChunk {
                text: chunk,
                source: path.to_string_lossy().to_string(),
                page: None,
            });
        }
        Ok(())
    }

    fn process_text(&mut self, path: &Path) -> Result<()> {
        println!("{} {}", "📄 Procesando texto:".bright_cyan(), path.display());
        let text = fs::read_to_string(path)?;
        let chunks = self.split_into_chunks(&text);
        
        for chunk in chunks {
            self.chunks.push(DocumentChunk {
                text: chunk,
                source: path.to_string_lossy().to_string(),
                page: None,
            });
        }
        Ok(())
    }

    fn split_into_chunks(&self, text: &str) -> Vec<String> {
        let mut chunks = Vec::new();
        let chunk_size = 1000;
        let overlap = 200;
        let words: Vec<&str> = text.split_whitespace().collect();
        
        if words.is_empty() {
            return chunks;
        }
        
        let mut start = 0;
        while start < words.len() {
            let end = (start + chunk_size).min(words.len());
            let chunk = words[start..end].join(" ");
            chunks.push(chunk);
            if end == words.len() { break; }
            start += chunk_size - overlap;
        }
        chunks
    }

    fn tokenize(&self, text: &str) -> Vec<String> {
        let re = Regex::new(r"[a-zA-Záéíóúñü0-9]+").unwrap();
        re.find_iter(&text.to_lowercase())
            .map(|m| m.as_str().to_string())
            .filter(|word| word.len() > 2)
            .collect()
    }

    fn calculate_document_frequencies(&mut self) {
        self.term_frequencies.clear();
        self.document_frequencies.clear();
        
        for chunk in &self.chunks {
            let terms = self.tokenize(&chunk.text);
            let mut tf = HashMap::new();
            for term in terms {
                *tf.entry(term.clone()).or_insert(0) += 1;
                *self.document_frequencies.entry(term).or_insert(0) += 1;
            }
            self.term_frequencies.push(tf);
        }
        self.total_documents = self.chunks.len();
    }

    fn search(&self, query: &str, top_k: usize) -> Vec<(DocumentChunk, f64)> {
        if self.chunks.is_empty() {
            return Vec::new();
        }

        let query_terms = self.tokenize(query);
        let mut scores = Vec::new();
        
        for (i, chunk) in self.chunks.iter().enumerate() {
            let mut score = 0.0;
            for term in &query_terms {
                if let Some(tf) = self.term_frequencies[i].get(term) {
                    let idf = ((self.total_documents as f64) / 
                              (1.0 + *self.document_frequencies.get(term).unwrap_or(&1) as f64)).ln();
                    score += (*tf as f64) * idf;
                }
            }
            if score > 0.0 {
                scores.push((chunk.clone(), score));
            }
        }
        
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scores.into_iter().take(top_k).collect()
    }

    fn get_relevant_context(&self, question: &str, max_chunks: usize) -> String {
        let results = self.search(question, max_chunks);
        if results.is_empty() {
            return String::new();
        }
        
        let mut context = String::from("Información relevante de tus documentos:\n\n");
        for (i, (chunk, score)) in results.iter().enumerate() {
            context.push_str(&format!("[Documento {}: {} (relevancia: {:.2})]\n", 
                i + 1, chunk.source, score));
            context.push_str(&chunk.text);
            context.push_str("\n\n---\n\n");
        }
        context
    }
}

// ==================== SISTEMA DE WEB SCRAPING MEJORADO ====================

struct WebScraper {
    client: Client,
}

impl WebScraper {
    fn new() -> Self {
        Self {
            client: Client::builder()
                .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
                .build()
                .expect("Error creando cliente HTTP"),
        }
    }

    // Función principal mejorada para extraer texto de una URL
    async fn fetch_url_text(&self, url: &str) -> Result<String> {
        println!("{}", format!("🌐 Accediendo a: {}", url).bright_cyan());
        
        let response = self.client.get(url).send().await?;
        
        if !response.status().is_success() {
            return Err(anyhow::anyhow!("Error HTTP: {}", response.status()));
        }
        
        let html_content = response.text().await?;
        
        // Intentar extracción robusta
        let extracted_text = self.extract_clean_text_robust(&html_content);
        
        if extracted_text.is_empty() || extracted_text.len() < 100 {
            println!("{}", "⚠️ Extracción estándar limitada, usando método alternativo...".bright_yellow());
            let cleaned = self.extract_text_simple(&html_content);
            if cleaned.len() > extracted_text.len() {
                println!("{}", format!("✅ Método alternativo: {} caracteres", cleaned.len()).bright_green());
                return Ok(cleaned);
            }
        }
        
        if extracted_text.is_empty() {
            return Err(anyhow::anyhow!("No se pudo extraer texto de la página"));
        }
        
        println!("{}", format!("✅ Texto extraído: {} caracteres", extracted_text.len()).bright_green());
        Ok(extracted_text)
    }

    // Método robusto de extracción con múltiples selectores
    fn extract_clean_text_robust(&self, html: &str) -> String {
        let document = Html::parse_document(html);
        
        // Lista ampliada de selectores para contenido
        let content_selectors = [
            "article", "main", ".content", ".post-content", ".entry-content",
            ".markdown-body", ".prose", ".description", ".summary", ".body",
            "[role='main']", ".main-content", "#content", "#main",
            "p", "h1", "h2", "h3", "h4", "h5", "h6", "li",
            "div.text", "div.copy", "div[class*='content']",
        ];
        
        let mut extracted_parts = Vec::new();
        
        for selector_str in content_selectors.iter() {
            if let Ok(selector) = Selector::parse(selector_str) {
                for element in document.select(&selector) {
                    let text = element.text().collect::<Vec<_>>().join(" ").trim().to_string();
                    if !text.is_empty() && text.len() > 30 {
                        extracted_parts.push(text);
                    }
                }
            }
        }
        
        // Eliminar duplicados manteniendo orden
        let mut seen = std::collections::HashSet::new();
        let mut result = String::new();
        
        for part in extracted_parts {
            let key = part.chars().take(100).collect::<String>();
            if !seen.contains(&key) {
                seen.insert(key);
                result.push_str(&part);
                result.push('\n');
            }
        }
        
        // Limpiar espacios múltiples
        let cleaned = Regex::new(r"\s+")
            .unwrap()
            .replace_all(&result, " ")
            .to_string();
        
        cleaned
    }

    // Método simple como respaldo (elimina todas las etiquetas HTML)
    fn extract_text_simple(&self, html: &str) -> String {
        // Eliminar etiquetas script y style
        let no_scripts = Regex::new(r"(?s)<script[^>]*>.*?</script>")
            .unwrap()
            .replace_all(html, "");
        
        let no_styles = Regex::new(r"(?s)<style[^>]*>.*?</style>")
            .unwrap()
            .replace_all(&no_scripts, "");
        
        // Eliminar todas las etiquetas HTML
        let text = Regex::new(r"<[^>]*>")
            .unwrap()
            .replace_all(&no_styles, " ");
        
        // Limpiar espacios y líneas vacías
        let cleaned = Regex::new(r"\s+")
            .unwrap()
            .replace_all(&text, " ")
            .to_string();
        
        cleaned.trim().to_string()
    }

    // Buscar en Wikipedia
    async fn search_wikipedia(&self, query: &str) -> Result<String> {
        println!("{}", format!("📚 Buscando en Wikipedia: {}", query).bright_cyan());
        
        let search_url = format!(
            "https://es.wikipedia.org/api/rest_v1/page/summary/{}",
            urlencoding::encode(query)
        );
        
        let response = self.client.get(&search_url).send().await?;
        
        if response.status().is_success() {
            let json: serde_json::Value = response.json().await?;
            if let Some(extract) = json.get("extract").and_then(|e| e.as_str()) {
                let title = json.get("title").and_then(|t| t.as_str()).unwrap_or(query);
                return Ok(format!("=== Wikipedia: {} ===\n\n{}", title, extract));
            }
        }
        
        // Búsqueda alternativa
        let search_url = format!(
            "https://es.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&format=json&origin=*",
            urlencoding::encode(query)
        );
        
        let response = self.client.get(&search_url).send().await?;
        let json: serde_json::Value = response.json().await?;
        
        if let Some(results) = json.get("query").and_then(|q| q.get("search")).and_then(|s| s.as_array()) {
            if let Some(first_result) = results.first() {
                if let Some(title) = first_result.get("title").and_then(|t| t.as_str()) {
                    let page_url = format!(
                        "https://es.wikipedia.org/api/rest_v1/page/summary/{}",
                        urlencoding::encode(title)
                    );
                    let response = self.client.get(&page_url).send().await?;
                    let json: serde_json::Value = response.json().await?;
                    if let Some(extract) = json.get("extract").and_then(|e| e.as_str()) {
                        return Ok(format!("=== Wikipedia: {} ===\n\n{}", title, extract));
                    }
                }
            }
        }
        
        Err(anyhow::anyhow!("No se encontraron resultados en Wikipedia"))
    }
}

// ==================== ESTRUCTURA PRINCIPAL ====================

struct ModelCLI {
    client: Client,
    model: String,
    messages: Vec<Message>,
    api_url: String,
    log_file: PathBuf,
    rag: RAGSystem,
    web_scraper: WebScraper,
}

impl ModelCLI {
    fn new(model: String) -> Self {
        let log_dir = PathBuf::from("chat_logs");
        if !log_dir.exists() {
            fs::create_dir_all(&log_dir).expect("No se pudo crear el directorio de logs");
        }

        let timestamp = Local::now().format("%Y%m%d_%H%M%S");
        let log_file = log_dir.join(format!("conversacion_{}.txt", timestamp));

        let mut file = OpenOptions::new()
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
            client: Client::new(),
            model,
            messages: Vec::new(),
            api_url: "http://localhost:11434/api/chat".to_string(),
            log_file,
            rag,
            web_scraper: WebScraper::new(),
        }
    }

    fn append_to_log(&self, role: &str, content: &str) -> Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_file)?;

        let timestamp = Local::now().format("%H:%M:%S");
        writeln!(file, "[{}] {}:", timestamp, role)?;
        writeln!(file, "{}", content)?;
        writeln!(file, "---")?;
        Ok(())
    }

    async fn send_message(&mut self, user_input: String) -> Result<()> {
        self.append_to_log("Usuario", &user_input)?;

        let final_prompt = if self.rag.chunks.is_empty() {
            user_input.clone()
        } else {
            println!("{}", "🔍 Buscando en tus documentos...".bright_yellow());
            let context = self.rag.get_relevant_context(&user_input, 3);
            
            if context.is_empty() {
                println!("{}", "⚠️ No encontré información relevante en tus documentos".bright_yellow());
                user_input.clone()
            } else {
                format!(
                    "Contexto de tus documentos:\n{}\n\nPregunta: {}\n\nResponde basándote en el contexto proporcionado. Si la información no está en el contexto, indícalo claramente.",
                    context, user_input
                )
            }
        };

        self.messages.push(Message {
            role: "user".to_string(),
            content: final_prompt,
        });

        let request = ChatRequest {
            model: self.model.clone(),
            messages: self.messages.clone(),
            stream: true,
        };

        println!("{}", format!("\n🤖 {} está pensando...", self.model).bright_green());

        let response = self.client
            .post(&self.api_url)
            .json(&request)
            .send()
            .await?;

        let mut stream = response.bytes_stream();
        let mut assistant_response = String::new();

        print!("{} ", format!("{}:", self.model).bright_blue());

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if let Ok(text) = String::from_utf8(chunk.to_vec()) {
                for line in text.lines() {
                    if line.is_empty() { continue; }
                    
                    if let Ok(stream_resp) = serde_json::from_str::<StreamResponse>(line) {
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

        Ok(())
    }

    // Procesar una URL web
    async fn process_web_url(&mut self, url: &str, question: Option<&str>) -> Result<()> {
        match self.web_scraper.fetch_url_text(url).await {
            Ok(content) => {
                let max_len = 8000;
                let trimmed_content = if content.len() > max_len {
                    format!("{}... [texto truncado]", &content[..max_len])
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

    // Buscar en Wikipedia
    async fn search_wikipedia(&mut self, query: &str) -> Result<()> {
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

    fn show_help(&self) {
        println!("\n{}", "=== Comandos disponibles ===".bright_yellow());
        println!("{}  - Salir del programa", "/exit".bright_cyan());
        println!("{}  - Limpiar la pantalla", "/clear".bright_cyan());
        println!("{}  - Mostrar estadísticas", "/stats".bright_cyan());
        println!("{}  - Mostrar ubicación del log", "/log".bright_cyan());
        println!("{}  - Cargar documentos", "/load".bright_cyan());
        println!("{}  - Buscar en documentos", "/search <término>".bright_cyan());
        println!("{}  - Leer una página web", "/web <URL>".bright_cyan());
        println!("{}  - Leer web y preguntar", "/web <URL> | <pregunta>".bright_cyan());
        println!("{}  - Buscar en Wikipedia", "/wiki <término>".bright_cyan());
        println!("{}  - Cambiar de modelo", "/switch".bright_cyan());
        println!("{}  - Mostrar esta ayuda", "/help".bright_cyan());
        println!();
    }

    fn show_stats(&self) {
        println!("\n{}", "=== Estadísticas de la sesión ===".bright_yellow());
        println!("Modelo actual: {}", self.model.bright_cyan());
        println!("Mensajes: {}", self.messages.len().to_string().bright_cyan());
        println!("Documentos: {} fragmentos", self.rag.chunks.len().to_string().bright_cyan());
        println!("Log: {}", self.log_file.display().to_string().bright_cyan());
        println!();
    }

    fn show_log_location(&self) {
        println!("\n{} {}", "📁 Archivo de log:".bright_yellow(), self.log_file.display().to_string().bright_cyan());
        println!("{} cat {}", "Para verlo:".bright_white(), self.log_file.display().to_string().bright_green());
        println!();
    }

    fn search_documents(&self, query: &str) {
        if self.rag.chunks.is_empty() {
            println!("{}", "⚠️ No hay documentos cargados. Usa /load primero.".bright_yellow());
            return;
        }

        let results = self.rag.search(query, 5);
        if results.is_empty() {
            println!("{}", "🔍 No se encontraron resultados.".bright_yellow());
            return;
        }

        println!("\n{}", "=== Resultados de búsqueda ===".bright_green());
        for (i, (chunk, score)) in results.iter().enumerate() {
            println!("{}. [Relevancia: {:.2}] {}", i + 1, score, chunk.source.bright_cyan());
            println!("   {}", chunk.text.chars().take(150).collect::<String>());
            println!();
        }
    }

    async fn switch_model(&mut self, new_model: String) -> Result<()> {
        println!("{}", format!("🔄 Cambiando de {} a {}...", self.model, new_model).bright_yellow());
        
        let check_url = "http://localhost:11434/api/show";
        let check_response = self.client
            .post(check_url)
            .json(&serde_json::json!({ "name": new_model }))
            .send()
            .await;
            
        match check_response {
            Ok(response) if response.status().is_success() => {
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
}

// ==================== FUNCIONES DE SELECCIÓN DE MODELO ====================

fn show_welcome_banner() {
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

fn show_model_selection_menu() {
    println!("\n{}", "=== SELECCIÓN DE MODELO ===".bright_yellow());
    println!("{}", "1. Llama 3.2 3B (Recomendado)".bright_cyan());
    println!("{}", "2. DeepSeek R1 7B (Más potente)".bright_cyan());
    println!("{}", "3. Phi-3.5 (Bueno para contexto largo)".bright_cyan());
    println!("{}", "4. Gemma 2 2B (Más rápido)".bright_cyan());
    println!("{}", "5. Ingresar modelo personalizado".bright_cyan());
    println!("{}", "6. Salir".bright_red());
    println!();
}

async fn get_available_models() -> Vec<String> {
    let client = Client::new();
    match client.get("http://localhost:11434/api/tags").send().await {
        Ok(response) => {
            if let Ok(json) = response.json::<serde_json::Value>().await {
                if let Some(models) = json.get("models").and_then(|m| m.as_array()) {
                    return models.iter()
                        .filter_map(|m| m.get("name").and_then(|n| n.as_str()))
                        .map(|s| s.to_string())
                        .collect();
                }
            }
        }
        Err(_) => {}
    }
    Vec::new()
}

async fn select_model() -> Result<String> {
    let available_models = get_available_models().await;
    
    if !available_models.is_empty() {
        println!("{}", format!("📦 Modelos disponibles: {}", available_models.join(", ")).bright_green());
    }
    
    loop {
        show_model_selection_menu();
        
        print!("{}", "Selecciona una opción (1-6): ".bright_green());
        io::stdout().flush()?;
        
        let mut choice = String::new();
        io::stdin().read_line(&mut choice)?;
        let choice = choice.trim();
        
        match choice {
            "1" => {
                let model = "llama3.2:3b".to_string();
                println!("{}", format!("✅ Seleccionado: {}", model).bright_green());
                return Ok(model);
            }
            "2" => {
                let model = "deepseek-r1:7b".to_string();
                println!("{}", format!("✅ Seleccionado: {}", model).bright_green());
                return Ok(model);
            }
            "3" => {
                let model = "phi3.5".to_string();
                println!("{}", format!("✅ Seleccionado: {}", model).bright_green());
                return Ok(model);
            }
            "4" => {
                let model = "gemma2:2b".to_string();
                println!("{}", format!("✅ Seleccionado: {}", model).bright_green());
                return Ok(model);
            }
            "5" => {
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
            "6" => {
                println!("{}", "¡Hasta luego!".bright_yellow());
                std::process::exit(0);
            }
            _ => {
                println!("{}", "❌ Opción no válida.".bright_red());
            }
        }
    }
}

// ==================== FUNCIÓN PRINCIPAL ====================

#[tokio::main]
async fn main() -> Result<()> {
    show_welcome_banner();

    let client = Client::new();
    match client.get("http://localhost:11434").send().await {
        Ok(_) => println!("{}", "✓ Ollama conectado correctamente".bright_green()),
        Err(_) => {
            println!("{}", "✗ Error: No se pudo conectar a Ollama".bright_red());
            println!("  Asegúrate de que 'ollama serve' esté corriendo");
            return Ok(());
        }
    }

    let selected_model = select_model().await?;
    let mut cli = ModelCLI::new(selected_model.clone());
    
    println!("\n{}", format!("🚀 Usando modelo: {}", selected_model).bright_white());
    println!("{}", "Bienvenido! Escribe /help para ver los comandos disponibles.".bright_white());
    println!("{}", "📁 Documentos en './doc_input'".bright_cyan());
    println!("{}", "🌐 Ejemplos: /web https://ejemplo.com | ¿Qué dice sobre X?".bright_magenta());
    println!("{}", "📚 O busca en Wikipedia: /wiki inteligencia artificial".bright_magenta());
    
    loop {
        print!("\n{} ", "Tú >".bright_green());
        io::stdout().flush()?;
        
        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let input = input.trim();
        
        match input {
            "/exit" | "/quit" => {
                println!("{}", "¡Hasta luego!".bright_yellow());
                break;
            }
            "/clear" => {
                print!("\x1B[2J\x1B[1;1H");
                continue;
            }
            "/help" => {
                cli.show_help();
                continue;
            }
            "/stats" => {
                cli.show_stats();
                continue;
            }
            "/log" => {
                cli.show_log_location();
                continue;
            }
            "/load" => {
                if let Err(e) = cli.rag.load_documents() {
                    println!("{}: {}", "Error".bright_red(), e);
                }
                continue;
            }
            "/switch" => {
                match select_model().await {
                    Ok(new_model) => {
                        if let Err(e) = cli.switch_model(new_model).await {
                            println!("{}: {}", "Error".bright_red(), e);
                        }
                    }
                    Err(e) => println!("{}: {}", "Error".bright_red(), e),
                }
                continue;
            }
            cmd if cmd.starts_with("/search ") => {
                let query = cmd.trim_start_matches("/search ").trim();
                if !query.is_empty() {
                    cli.search_documents(query);
                } else {
                    println!("{}", "Uso: /search <término>".bright_yellow());
                }
                continue;
            }
            cmd if cmd.starts_with("/web ") => {
                let rest = cmd.trim_start_matches("/web ").trim();
                if rest.contains('|') {
                    let parts: Vec<&str> = rest.split('|').collect();
                    let url = parts[0].trim();
                    let question = parts[1].trim();
                    if !url.is_empty() && !question.is_empty() {
                        cli.process_web_url(url, Some(question)).await?;
                    } else {
                        println!("{}", "Uso: /web <URL> | <pregunta>".bright_yellow());
                    }
                } else if !rest.is_empty() {
                    cli.process_web_url(rest, None).await?;
                } else {
                    println!("{}", "Uso: /web <URL>".bright_yellow());
                }
                continue;
            }
            cmd if cmd.starts_with("/wiki ") => {
                let query = cmd.trim_start_matches("/wiki ").trim();
                if !query.is_empty() {
                    cli.search_wikipedia(query).await?;
                } else {
                    println!("{}", "Uso: /wiki <término>".bright_yellow());
                }
                continue;
            }
            "" => continue,
            _ => {
                if let Err(e) = cli.send_message(input.to_string()).await {
                    println!("{}: {}", "Error".bright_red(), e);
                }
            }
        }
    }
    
    Ok(())
}
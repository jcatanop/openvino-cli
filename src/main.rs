use anyhow::Result;
use colored::*;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::collections::{HashMap, HashSet};
use futures_util::StreamExt;
use chrono::Local;
use walkdir::WalkDir;
use pdf_extract::extract_text;
use regex::Regex;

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
    // Índice TF-IDF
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

    // Cargar todos los documentos del directorio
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

        // Calcular frecuencias de documentos para TF-IDF
        self.calculate_document_frequencies();
        
        println!("{}", format!("✅ Documentos procesados: {} fragmentos", self.chunks.len()).bright_green());
        Ok(())
    }

    // Procesar archivo PDF
    fn process_pdf(&mut self, path: &Path) -> Result<()> {
        println!("{} {}", "📄 Procesando PDF:".bright_cyan(), path.display());
        
        let text = extract_text(path)?;
        let chunks = self.split_into_chunks(&text);
        
        for chunk in chunks {
            self.chunks.push(DocumentChunk {
                text: chunk,
                source: path.to_string_lossy().to_string(),
                page: None, // Podríamos mejorar para extraer números de página
            });
        }
        
        Ok(())
    }

    // Procesar archivo de texto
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

    // Dividir texto en fragmentos
    fn split_into_chunks(&self, text: &str) -> Vec<String> {
        let mut chunks = Vec::new();
        let chunk_size = 1000; // Palabras por fragmento
        let overlap = 200;      // Palabras de solapamiento
        
        let words: Vec<&str> = text.split_whitespace().collect();
        
        if words.is_empty() {
            return chunks;
        }
        
        let mut start = 0;
        while start < words.len() {
            let end = (start + chunk_size).min(words.len());
            let chunk = words[start..end].join(" ");
            chunks.push(chunk);
            
            if end == words.len() {
                break;
            }
            
            start += chunk_size - overlap;
        }
        
        chunks
    }

    // Tokenizar texto
    fn tokenize(&self, text: &str) -> Vec<String> {
        let re = Regex::new(r"[a-zA-Záéíóúñü0-9]+").unwrap();
        re.find_iter(&text.to_lowercase())
            .map(|m| m.as_str().to_string())
            .filter(|word| word.len() > 2) // Ignorar palabras muy cortas
            .collect()
    }

    // Calcular frecuencias de términos para TF-IDF
    fn calculate_document_frequencies(&mut self) {
        self.term_frequencies.clear();
        self.document_frequencies.clear();
        
        // Calcular frecuencias por documento
        for chunk in &self.chunks {
            let terms = self.tokenize(&chunk.text);
            let mut tf = HashMap::new();
            
            // Contar términos en este fragmento
            for term in terms {
                *tf.entry(term.clone()).or_insert(0) += 1;
                
                // Registrar en qué documentos aparece (para IDF)
                *self.document_frequencies.entry(term).or_insert(0) += 1;
            }
            
            self.term_frequencies.push(tf);
        }
        
        self.total_documents = self.chunks.len();
    }

    // Buscar fragmentos relevantes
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
                    // TF-IDF = (frecuencia en documento) * log(total docs / docs con término)
                    let idf = ((self.total_documents as f64) / 
                              (1.0 + *self.document_frequencies.get(term).unwrap_or(&1) as f64)).ln();
                    score += (*tf as f64) * idf;
                }
            }
            
            if score > 0.0 {
                scores.push((chunk.clone(), score));
            }
        }
        
        // Ordenar por relevancia descendente
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scores.into_iter().take(top_k).collect()
    }

    // Obtener contexto relevante para una pregunta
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

// ==================== ESTRUCTURA PRINCIPAL ====================

struct DeepSeekCLI {
    client: Client,
    model: String,
    messages: Vec<Message>,
    api_url: String,
    log_file: PathBuf,
    rag: RAGSystem,  // Sistema RAG integrado
}

impl DeepSeekCLI {
    fn new(model: String) -> Self {
        // Crear directorio de logs si no existe
        let log_dir = PathBuf::from("deepseek_logs");
        if !log_dir.exists() {
            fs::create_dir_all(&log_dir).expect("No se pudo crear el directorio de logs");
        }

        // Crear nombre de archivo con timestamp
        let timestamp = Local::now().format("%Y%m%d_%H%M%S");
        let log_file = log_dir.join(format!("conversacion_{}.txt", timestamp));

        // Crear el archivo y escribir encabezado
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_file)
            .expect("No se pudo crear el archivo de log");

        writeln!(file, "=== DeepSeek Conversación ===").expect("Error escribiendo encabezado");
        writeln!(file, "Modelo: {}", model).expect("Error escribiendo modelo");
        writeln!(file, "Fecha: {}", Local::now().format("%Y-%m-%d %H:%M:%S")).expect("Error escribiendo fecha");
        writeln!(file, "================================\n").expect("Error escribiendo separador");

        println!("{} {}", "📝 Historial guardado en:".bright_yellow(), log_file.display().to_string().bright_cyan());

        // Inicializar sistema RAG
        let rag = RAGSystem::new("./documentos");
        println!("{} {}", "📁 Directorio de documentos:".bright_yellow(), "./documentos".bright_cyan());

        Self {
            client: Client::new(),
            model,
            messages: Vec::new(),
            api_url: "http://localhost:11434/api/chat".to_string(),
            log_file,
            rag,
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
        // Guardar mensaje del usuario en archivo
        self.append_to_log("Usuario", &user_input)?;

        // Verificar si es una pregunta sobre documentos
        let final_prompt = if self.rag.chunks.is_empty() {
            // No hay documentos cargados
            user_input.clone()
        } else {
            // Buscar contexto relevante en documentos
            println!("{}", "🔍 Buscando en tus documentos...".bright_yellow());
            let context = self.rag.get_relevant_context(&user_input, 3);
            
            if context.is_empty() {
                println!("{}", "⚠️ No encontré información relevante en tus documentos".bright_yellow());
                user_input.clone()
            } else {
                // Construir prompt con contexto
                format!(
                    "Contexto de tus documentos:\n{}\n\nPregunta: {}\n\nResponde basándote en el contexto proporcionado. Si la información no está en el contexto, indícalo claramente.",
                    context, user_input
                )
            }
        };

        // Agregar mensaje del usuario al historial
        self.messages.push(Message {
            role: "user".to_string(),
            content: final_prompt,
        });

        // Preparar la solicitud
        let request = ChatRequest {
            model: self.model.clone(),
            messages: self.messages.clone(),
            stream: true,
        };

        println!("{}", "\n🤖 DeepSeek está pensando...".bright_green());

        // Enviar solicitud con streaming
        let response = self.client
            .post(&self.api_url)
            .json(&request)
            .send()
            .await?;

        let mut stream = response.bytes_stream();
        let mut assistant_response = String::new();

        print!("{} ", "DeepSeek:".bright_blue());

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if let Ok(text) = String::from_utf8(chunk.to_vec()) {
                // Procesar cada línea JSON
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

        println!(); // Línea nueva después del streaming

        // Guardar respuesta de DeepSeek en archivo
        self.append_to_log("DeepSeek", &assistant_response)?;

        // Guardar respuesta en el historial
        self.messages.push(Message {
            role: "assistant".to_string(),
            content: assistant_response,
        });

        Ok(())
    }

    fn show_help() {
        println!("\n{}", "=== Comandos disponibles ===".bright_yellow());
        println!("{}  - Salir del programa", "/exit".bright_cyan());
        println!("{}  - Limpiar la pantalla", "/clear".bright_cyan());
        println!("{}  - Mostrar estadísticas de la sesión", "/stats".bright_cyan());
        println!("{}  - Mostrar ubicación del archivo de log", "/log".bright_cyan());
        println!("{}  - Cargar/recargar documentos", "/load".bright_cyan());
        println!("{}  - Buscar en documentos (modo debug)", "/search <término>".bright_cyan());
        println!("{}  - Mostrar esta ayuda", "/help".bright_cyan());
        println!("{}  - Cualquier otro texto se enviará a DeepSeek", "/otro".bright_white());
        println!();
    }

    fn show_stats(&self) {
        println!("\n{}", "=== Estadísticas de la sesión ===".bright_yellow());
        println!("Modelo: {}", self.model.bright_cyan());
        println!("Mensajes en el historial: {}", self.messages.len().to_string().bright_cyan());
        println!("API local: {}", self.api_url.bright_cyan());
        println!("Archivo de log: {}", self.log_file.display().to_string().bright_cyan());
        println!("Documentos cargados: {} fragmentos", self.rag.chunks.len().to_string().bright_cyan());
        println!();
    }

    fn show_log_location(&self) {
        println!("\n{} {}", "📁 Archivo de log:".bright_yellow(), self.log_file.display().to_string().bright_cyan());
        println!("{} cat {}", "Para verlo:".bright_white(), self.log_file.display().to_string().bright_green());
        println!();
    }

    // Función para buscar en documentos (modo debug)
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
            println!("{}. [Relevancia: {:.2}] {}", 
                i + 1, 
                score, 
                chunk.source.bright_cyan());
            println!("   {}", chunk.text.chars().take(150).collect::<String>());
            println!();
        }
    }
}

// ==================== FUNCIÓN PRINCIPAL ====================

#[tokio::main]
async fn main() -> Result<()> {
    println!("{}", r#"
    ╔═══════════════════════════════════════════╗
    ║     DeepSeek Local CLI con RAG            ║
    ║     Modelo: deepseek-r1:7b                ║
    ║     Conexión: Ollama local                ║
    ║     📝 Guardado automático en archivo     ║
    ║     📚 RAG con documentos (sin GPU)       ║
    ╚═══════════════════════════════════════════╝
    "#.bright_green());

    // Verificar que Ollama está corriendo
    let client = Client::new();
    match client.get("http://localhost:11434").send().await {
        Ok(_) => println!("{}", "✓ Ollama conectado correctamente".bright_green()),
        Err(_) => {
            println!("{}", "✗ Error: No se pudo conectar a Ollama".bright_red());
            println!("  Asegúrate de que 'ollama serve' esté corriendo");
            return Ok(());
        }
    }

    // Inicializar CLI
    let mut cli = DeepSeekCLI::new("deepseek-r1:7b".to_string());
    
    println!("\n{}", "Bienvenido! Escribe /help para ver los comandos disponibles.".bright_white());
    println!("{}", "📁 Coloca tus PDFs y TXT en la carpeta './documentos'".bright_cyan());
    
    // Bucle principal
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
                DeepSeekCLI::show_help();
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
            cmd if cmd.starts_with("/search ") => {
                let query = cmd.trim_start_matches("/search ").trim();
                if !query.is_empty() {
                    cli.search_documents(query);
                } else {
                    println!("{}", "Uso: /search <término>".bright_yellow());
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
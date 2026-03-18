use anyhow::Result;
use colored::*;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::PathBuf;
use futures_util::StreamExt;
use chrono::Local;

// Estructuras para la API de Ollama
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

struct DeepSeekCLI {
    client: Client,
    model: String,
    messages: Vec<Message>,
    api_url: String,
    log_file: PathBuf,  // Nuevo: ruta del archivo de log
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

        Self {
            client: Client::new(),
            model,
            messages: Vec::new(),
            api_url: "http://localhost:11434/api/chat".to_string(),
            log_file,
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

        // Agregar mensaje del usuario al historial
        self.messages.push(Message {
            role: "user".to_string(),
            content: user_input,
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
        println!();
    }

    fn show_log_location(&self) {
        println!("\n{} {}", "📁 Archivo de log:".bright_yellow(), self.log_file.display().to_string().bright_cyan());
        println!("{} cat {}", "Para verlo:".bright_white(), self.log_file.display().to_string().bright_green());
        println!();
    }
}

// Agregar chrono al Cargo.toml
// [dependencies]
// chrono = "0.4"

#[tokio::main]
async fn main() -> Result<()> {
    println!("{}", r#"
    ╔═══════════════════════════════════════╗
    ║     DeepSeek Local CLI con Rust       ║
    ║     Modelo: deepseek-r1:7b            ║
    ║     Conexión: Ollama local            ║
    ║     Guardado automático en archivo    ║
    ╚═══════════════════════════════════════╝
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
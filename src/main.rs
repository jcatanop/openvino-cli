use anyhow::Result;
use colored::*;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::{self, Write};
use futures_util::StreamExt;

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
struct ChatResponse {
    message: Message,
}

#[derive(Debug, Deserialize)]
struct StreamResponse {
    message: Option<Message>,
    done: bool,
}

struct DeepSeekCLI {
    client: Client,
    model: String,
    messages: Vec<Message>,
    api_url: String,
}

impl DeepSeekCLI {
    fn new(model: String) -> Self {
        Self {
            client: Client::new(),
            model,
            messages: Vec::new(),
            api_url: "http://localhost:11434/api/chat".to_string(),
        }
    }

    async fn send_message(&mut self, user_input: String) -> Result<()> {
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
        println!("{}  - Mostrar esta ayuda", "/help".bright_cyan());
        println!("{}  - Cualquier otro texto se enviará a DeepSeek", "/otro".bright_white());
        println!();
    }

    fn show_stats(&self) {
        println!("\n{}", "=== Estadísticas de la sesión ===".bright_yellow());
        println!("Modelo: {}", self.model.bright_cyan());
        println!("Mensajes en el historial: {}", self.messages.len().to_string().bright_cyan());
        println!("API local: {}\n", self.api_url.bright_cyan());
    }

}

#[tokio::main]
async fn main() -> Result<()> {
    println!("{}", r#"
    ╔═══════════════════════════════════════╗
    ║     DeepSeek Local CLI con Rust       ║
    ║     Modelo: deepseek-r1:7b            ║
    ║     Conexión: Ollama local            ║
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

mod ollama;
mod rag;
mod web_scraper;
mod persistence;
mod cli;
mod tools;
mod agent;
mod orchestrator;
mod vision;
mod benchmark;
mod browser;
mod chat_log;
mod library;
mod skills;
mod skill_review;
mod council;
mod ocr;
mod export;
mod memory;
mod data;
mod audio;
mod verify;
mod handoff;
mod project_state;

use anyhow::Result;
use std::io::{self, Write};
use colored::*;

use cli::{ModelCLI, show_welcome_banner, select_model};
use ollama::OllamaClient;

#[tokio::main]
async fn main() -> Result<()> {
    if std::env::args().skip(1).any(|a| a == "--version" || a == "-V") {
        println!("{} {}", cli::APP_NAME, cli::version_string());
        return Ok(());
    }

    show_welcome_banner();
    browser::remove_stale_temp_dirs();

    let client = OllamaClient::new();
    match client.check_connection().await {
        Ok(_) => {
            let version = client.server_version().await
                .map(|v| format!(" (servidor v{})", v)).unwrap_or_default();
            println!("{}", format!("  ✓ Conectado a {}{}", ollama::SERVER_URL, version).bright_green());
        }
        Err(_) => {
            println!("{}", format!("  ✗ Error: no se pudo conectar a {}", ollama::SERVER_URL).bright_red());
            println!("    Asegúrate de que el servidor esté corriendo ('ollama serve' u ov-serve).");
            return Ok(());
        }
    }

    let selected_model = select_model(&client).await?;
    let mut cli = ModelCLI::new(selected_model.clone());
    // La primera carga del modelo tarda: empieza ya, mientras el usuario escribe su primera pregunta
    cli.client.preload_in_background(&selected_model);
    // Bibliotecas creadas antes de la búsqueda por significado: calcular los vectores que falten
    if !library::global().is_empty() {
        library::ensure_embeddings(&client, true).await;
    }
    
    println!("\n{}", format!("🚀 {} v{} con el modelo {}", cli::APP_NAME, cli::version_string(), selected_model).bright_cyan());
    println!("{}", "   ⏳ El modelo se está cargando en segundo plano; ya puedes escribir.".bright_black());
    println!("{}", "   ¡Bienvenido! Escribe tu pregunta, o /help para ver todos los comandos.".bright_cyan());
    println!();
    println!("{}", "   Para empezar:".bright_white());
    println!("{}", "   📁 Copia documentos en ./doc_input, usa /load y pregunta sobre ellos");
    println!("{}", "   🌐 /web https://ejemplo.com | ¿Qué dice sobre X?");
    println!("{}", "   📚 /wiki inteligencia artificial");
    println!("{}", "   ✍️  Texto de varias líneas: empieza y termina con \"\"\"");
    println!("{}", "   👋 /exit para salir");
    
    fn read_multiline_input() -> Result<String> {
        let mut input = String::new();
        // Fin de la entrada (Ctrl+D): salir en lugar de repetir el bucle sin fin
        if io::stdin().read_line(&mut input)? == 0 {
            println!();
            return Ok("/exit".to_string());
        }
        let input = input.trim();
        
        // Si comienza con """, leer hasta encontrar otro """
        if input.starts_with("\"\"\"") {
            let mut multiline_content = String::new();
            let first_line = input.trim_start_matches("\"\"\"").trim();
            if !first_line.is_empty() {
                multiline_content.push_str(first_line);
            }
            
            loop {
                print!("... ");
                io::stdout().flush()?;
                let mut line = String::new();
                if io::stdin().read_line(&mut line)? == 0 {
                    break;
                }
                let line = line.trim();
                
                if line.ends_with("\"\"\"") {
                    let content = line.trim_end_matches("\"\"\"");
                    if !content.is_empty() {
                        multiline_content.push('\n');
                        multiline_content.push_str(content);
                    }
                    break;
                } else {
                    if !multiline_content.is_empty() {
                        multiline_content.push('\n');
                    }
                    multiline_content.push_str(line);
                }
            }
            
            Ok(multiline_content)
        } else {
            Ok(input.to_string())
        }
    }

    loop {
        let prompt = if cli.rag_only() { "Tú (solo documentos) >" } else { "Tú >" };
        print!("\n{} ", prompt.bright_green());
        io::stdout().flush()?;
        
        let input = read_multiline_input()?;
        
        match input.as_str() {
            "/exit" | "/quit" => {
                println!("{}", "¡Hasta luego!".bright_yellow());
                break;
            }
            "/clear" => {
                cli.clear_history();
                println!("{}", "🧹 Historial de conversación limpiado.".bright_yellow());
                continue;
            }
            "/compact" => {
                cli.maybe_compact(true).await;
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
                if let Err(e) = cli.load_documents().await {
                    println!("{}: {}", "Error".bright_red(), e);
                }
                continue;
            }
            "/debug" => {
                cli.debug_rag();
                continue;
            }
            "/switch" => {
                match select_model(&client).await {
                    Ok(new_model) => {
                        if let Err(e) = cli.switch_model(new_model, true).await {
                            println!("{}: {}", "Error".bright_red(), e);
                        }
                    }
                    Err(e) => println!("{}: {}", "Error".bright_red(), e),
                }
                continue;
            }
            cmd if cmd == "/save" || cmd.starts_with("/save ") => {
                let mut name = cmd.trim_start_matches("/save").trim().to_string();
                if name.is_empty() {
                    print!("{}", "Nombre para la conversación (opcional, Enter para auto-nombrar): ".bright_cyan());
                    io::stdout().flush()?;
                    io::stdin().read_line(&mut name)?;
                }
                let name = name.trim();
                let name_option = if name.is_empty() { None } else { Some(name) };
                if let Err(e) = cli.save_conversation(name_option) {
                    println!("{}: {}", "Error".bright_red(), e);
                }
                continue;
            }
            cmd if cmd == "/context" || cmd.starts_with("/context ") => {
                let mut name = cmd.trim_start_matches("/context").trim().to_string();
                if name.is_empty() {
                    print!("{}", "Nombre de la conversación a cargar: ".bright_cyan());
                    io::stdout().flush()?;
                    io::stdin().read_line(&mut name)?;
                }
                let name = name.trim();
                if !name.is_empty() {
                    if let Err(e) = cli.load_conversation(name) {
                        println!("{}: {}", "Error".bright_red(), e);
                    } else {
                        if let Err(e) = cli.update_log_file() {
                            println!("{}: {}", "Warning".bright_yellow(), e);
                        }
                    }
                } else {
                    println!("{}", "Debes especificar un nombre.".bright_yellow());
                }
                continue;
            }
            "/history" => {
                if let Err(e) = cli.list_conversations() {
                    println!("{}: {}", "Error".bright_red(), e);
                }
                continue;
            }
            "/show" => {
                cli.show_history();
                continue;
            }
            cmd if cmd.starts_with("/switch ") => {
                let new_model = cmd.trim_start_matches("/switch ").trim();
                if !new_model.is_empty() {
                    if let Err(e) = cli.switch_model(new_model.to_string(), true).await {
                        println!("{}: {}", "Error".bright_red(), e);
                    }
                } else {
                    println!("{}", "Uso: /switch <nombre_del_modelo>".bright_yellow());
                }
                continue;
            }
            cmd if cmd == "/search" || cmd.starts_with("/search ") => {
                let query = cmd.trim_start_matches("/search").trim();
                if !query.is_empty() {
                    cli.search_documents(query).await;
                } else {
                    println!("{}", "Uso: /search <término>".bright_yellow());
                }
                continue;
            }
            cmd if cmd == "/web" || cmd.starts_with("/web ") => {
                let rest = cmd.trim_start_matches("/web").trim();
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
            cmd if cmd == "/wiki" || cmd.starts_with("/wiki ") => {
                let query = cmd.trim_start_matches("/wiki").trim();
                if !query.is_empty() {
                    cli.search_wikipedia(query).await?;
                } else {
                    println!("{}", "Uso: /wiki <término>".bright_yellow());
                }
                continue;
            }
            cmd if cmd == "/project" || cmd.starts_with("/project ") => {
                let description = cmd.trim_start_matches("/project").trim();
                if !description.is_empty() {
                    if let Err(e) = cli.run_project(description).await {
                        println!("{}: {:#}", "Error".bright_red(), e);
                    }
                } else {
                    println!("{}", "Uso: /project <descripción>           (proyecto nuevo)".bright_yellow());
                    println!("{}", "     /project <carpeta> <cambios>     (continuar un proyecto; también con ':' tras la carpeta)".bright_yellow());
                    let projects = cli::existing_projects();
                    if !projects.is_empty() {
                        println!("{}", format!("     Proyectos en ./workspace: {}", projects.join(", ")).bright_black());
                    }
                }
                continue;
            }
            "/set_agents" => {
                if let Err(e) = cli.calibrate_models().await {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            cmd if cmd.to_lowercase() == "/rag_only" || cmd.to_lowercase().starts_with("/rag_only ") => {
                cli.set_rag_only(&cmd["/rag_only".len()..]);
                continue;
            }
            cmd if cmd == "/council" || cmd.starts_with("/council ") => {
                if let Err(e) = cli.run_council(cmd.trim_start_matches("/council").trim()).await {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            "/skills" => {
                cli.show_skills();
                continue;
            }
            cmd if cmd == "/skill" || cmd.starts_with("/skill ") => {
                if let Err(e) = cli.skill_command(cmd.trim_start_matches("/skill").trim()).await {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            cmd if cmd == "/image" || cmd.starts_with("/image ") => {
                if let Err(e) = cli.ask_about_image(cmd.trim_start_matches("/image").trim()).await {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            cmd if cmd == "/export" || cmd.starts_with("/export ") => {
                if let Err(e) = cli.export(cmd.trim_start_matches("/export")).await {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            cmd if cmd == "/remember" || cmd.starts_with("/remember ") => {
                let text = cmd.trim_start_matches("/remember").trim();
                if text.is_empty() {
                    println!("{}", "Uso: /remember <dato que quieres que recuerde>".bright_yellow());
                } else {
                    cli.remember(text);
                }
                continue;
            }
            "/memory" => {
                cli.show_memory();
                continue;
            }
            cmd if cmd == "/forget" || cmd.starts_with("/forget ") => {
                cli.forget(cmd.trim_start_matches("/forget"));
                continue;
            }
            cmd if cmd == "/data" || cmd.starts_with("/data ") => {
                if let Err(e) = cli.analyze_data(cmd.trim_start_matches("/data")).await {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            cmd if cmd == "/audio" || cmd.starts_with("/audio ") => {
                if let Err(e) = cli.process_audio(cmd.trim_start_matches("/audio")).await {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            "/library" => {
                cli.show_library();
                continue;
            }
            cmd if cmd.starts_with("/library remove") => {
                let source = cmd.trim_start_matches("/library remove").trim();
                if source.is_empty() {
                    println!("{}", "Uso: /library remove <url o ruta>".bright_yellow());
                } else if let Err(e) = cli.remove_from_library(source) {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            cmd if cmd == "/refresh" || cmd.starts_with("/refresh ") => {
                let url = cmd.trim_start_matches("/refresh").trim();
                if url.is_empty() {
                    println!("{}", "Uso: /refresh <url>".bright_yellow());
                } else if let Err(e) = cli.refresh_page(url).await {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            "/agents" => {
                if let Err(e) = cli.list_agents().await {
                    println!("{}: {:#}", "Error".bright_red(), e);
                }
                continue;
            }
            cmd if cmd == "/agent" || cmd.starts_with("/agent ") => {
                let task = cmd.trim_start_matches("/agent").trim();
                if !task.is_empty() {
                    if let Err(e) = cli.run_agent(task).await {
                        println!("{}: {:#}", "Error".bright_red(), e);
                    }
                } else {
                    println!("{}", "Uso: /agent [id] <tarea>".bright_yellow());
                }
                continue;
            }
            "" => continue,
            cmd if looks_like_command(cmd) => {
                println!("{} {}", "❌ Comando desconocido:".bright_red(), cmd.split_whitespace().next().unwrap_or(cmd));
                println!("{}", "   Escribe /help para ver los comandos disponibles.".bright_yellow());
                continue;
            }
            _ => {
                if let Err(e) = cli.send_message(input).await {
                    println!("{}: {}", "Error".bright_red(), e);
                }
            }
        }
    }

    // Cerrar el Firefox que se haya abierto para leer páginas con JavaScript
    browser::shutdown().await;
    Ok(())
}

/// Una entrada es un comando si su primera palabra empieza por '/' y no contiene otra '/'
/// (así una ruta como /home/usuario/notas.txt se puede enviar al modelo como texto).
fn looks_like_command(input: &str) -> bool {
    let first = input.split_whitespace().next().unwrap_or("");
    first.len() > 1 && first.starts_with('/') && !first[1..].contains('/')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_unknown_commands_but_not_paths() {
        assert!(looks_like_command("/proyecto una web"));
        assert!(looks_like_command("/wikii"));
        assert!(!looks_like_command("/home/usuario/notas.txt ¿qué contiene?"));
        assert!(!looks_like_command("/"));
        assert!(!looks_like_command("hola /help"));
    }
}

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use chrono::Local;
use colored::*;
use crate::ollama::Message;

#[derive(Serialize, Deserialize)]
pub struct SavedConversation {
    pub model: String,
    pub created_at: String,
    pub last_updated: String,
    pub messages: Vec<Message>,
    pub message_count: usize,
}

pub struct ConversationManager {
    save_dir: PathBuf,
}

impl ConversationManager {
    pub fn new() -> Self {
        let save_dir = PathBuf::from("./conversaciones");
        if !save_dir.exists() {
            fs::create_dir_all(&save_dir).expect("No se pudo crear el directorio de conversaciones");
        }
        
        Self { save_dir }
    }

    pub fn save_conversation(
        &self,
        model: &str,
        messages: &[Message],
        name: Option<&str>,
    ) -> Result<PathBuf> {
        let filename = if let Some(custom_name) = name {
            format!("{}.json", custom_name)
        } else {
            let timestamp = Local::now().format("%Y%m%d_%H%M%S");
            format!("conversacion_{}.json", timestamp)
        };

        let save_path = self.save_dir.join(filename);
        
        let saved = SavedConversation {
            model: model.to_string(),
            created_at: Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
            last_updated: Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
            messages: messages.to_vec(),
            message_count: messages.len(),
        };

        let json = serde_json::to_string_pretty(&saved)?;
        fs::write(&save_path, json)?;
        
        println!("{} {}", "💾 Conversación guardada en:".bright_green(), save_path.display().to_string().bright_cyan());
        Ok(save_path)
    }

    pub fn load_conversation(&self, name: &str) -> Result<SavedConversation> {
        let load_path = self.save_dir.join(format!("{}.json", name));
        
        if !load_path.exists() {
            return Err(anyhow::anyhow!("No se encontró la conversación '{}'", name));
        }

        let json = fs::read_to_string(&load_path)?;
        let saved: SavedConversation = serde_json::from_str(&json)?;
        
        Ok(saved)
    }

    pub fn list_conversations(&self) -> Result<()> {
        if !self.save_dir.exists() {
            println!("{}", "📁 No hay conversaciones guardadas aún.".bright_yellow());
            println!("{}", "   Usa '/save' para guardar la conversación actual.".bright_cyan());
            return Ok(());
        }

        let entries: Vec<_> = fs::read_dir(&self.save_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().map_or(false, |ext| ext == "json"))
            .collect();

        if entries.is_empty() {
            println!("{}", "📁 No hay conversaciones guardadas aún.".bright_yellow());
            return Ok(());
        }

        println!("\n{}", "=== CONVERSACIONES GUARDADAS ===".bright_green());
        
        for entry in entries {
            let path = entry.path();
            let filename = path.file_stem().unwrap_or_default().to_string_lossy();
            
            if let Ok(json) = fs::read_to_string(&path) {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&json) {
                    let created = parsed.get("created_at").and_then(|c| c.as_str()).unwrap_or("Desconocida");
                    let model = parsed.get("model").and_then(|m| m.as_str()).unwrap_or("Desconocido");
                    let msg_count = parsed.get("message_count").and_then(|m| m.as_u64()).unwrap_or(0);
                    
                    println!("{}", format!("  📄 {}", filename).bright_cyan());
                    println!("     📅 {} | 🤖 {} | 💬 {} mensajes", created, model, msg_count);
                    println!();
                }
            }
        }
        
        Ok(())
    }
}

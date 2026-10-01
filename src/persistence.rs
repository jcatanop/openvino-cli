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
    /// Resumen de los mensajes antiguos (/compact): así /load no tiene que volver a calcularlo.
    /// Las conversaciones guardadas antes no lo tienen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Cuántos de los primeros mensajes cubre el resumen
    #[serde(default)]
    pub summarized: usize,
}

pub struct ConversationManager {
    save_dir: PathBuf,
}

impl ConversationManager {
    /// La carpeta no se crea aquí, sino la primera vez que se guarda una conversación.
    pub fn new() -> Self {
        Self::with_dir("./conversaciones")
    }

    pub fn with_dir(save_dir: impl Into<PathBuf>) -> Self {
        Self { save_dir: save_dir.into() }
    }

    pub fn save_conversation(
        &self,
        model: &str,
        messages: &[Message],
        summary: Option<&str>,
        summarized: usize,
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
            summary: summary.map(String::from),
            summarized: if summary.is_some() { summarized.min(messages.len()) } else { 0 },
        };

        let json = serde_json::to_string_pretty(&saved)?;
        fs::create_dir_all(&self.save_dir)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_folder_only_when_saving() {
        let dir = std::env::temp_dir().join(format!("conversaciones_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let manager = ConversationManager::with_dir(&dir);
        assert!(!dir.exists(), "no debe crearse al iniciar");
        manager.list_conversations().unwrap();
        assert!(manager.load_conversation("x").is_err());
        assert!(!dir.exists(), "listar o cargar no debe crearla");

        let messages = vec![Message { role: "user".into(), content: "hola".into() }];
        manager.save_conversation("modelo", &messages, None, 0, Some("prueba")).unwrap();
        assert!(dir.join("prueba.json").exists());
        assert_eq!(manager.load_conversation("prueba").unwrap().messages.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn keeps_the_summary_and_reads_old_files_without_it() {
        let dir = std::env::temp_dir().join(format!("conversaciones_resumen_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let manager = ConversationManager::with_dir(&dir);
        let messages: Vec<Message> = (0..4).map(|i| Message { role: "user".into(), content: format!("m{}", i) }).collect();
        manager.save_conversation("modelo", &messages, Some("- hablamos de X"), 2, Some("con_resumen")).unwrap();
        let saved = manager.load_conversation("con_resumen").unwrap();
        assert_eq!((saved.summary.as_deref(), saved.summarized), (Some("- hablamos de X"), 2));
        // Formato anterior, sin los campos nuevos
        fs::write(dir.join("antigua.json"), r#"{"model":"m","created_at":"a","last_updated":"b","messages":[],"message_count":0}"#).unwrap();
        let old = manager.load_conversation("antigua").unwrap();
        assert_eq!((old.summary, old.summarized), (None, 0));
        let _ = fs::remove_dir_all(&dir);
    }
}

//! Memoria a largo plazo: datos que el usuario pide recordar (su nombre, su empresa, sus
//! preferencias...) y que el modelo tiene en cuenta en todas las sesiones.
//! Se guardan en memory.json, que se crea al recordar el primer dato.

use anyhow::{bail, Result};
use chrono::Local;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const MEMORY_FILE: &str = "./memory.json";
const MAX_FACTS: usize = 60;
const MAX_FACT_CHARS: usize = 300;

/// Frases que suelen introducir un dato que el usuario quiere que se recuerde.
const TRIGGERS: [&str; 12] = [
    "recuerda que", "recuérdalo", "no olvides que", "ten en cuenta que", "me llamo", "mi nombre es",
    "prefiero", "mi empresa", "trabajo en", "vivo en", "siempre quiero", "nunca quiero",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fact {
    pub text: String,
    pub added: String,
}

pub fn load(path: &Path) -> Vec<Fact> {
    std::fs::read_to_string(path).ok()
        .and_then(|json| serde_json::from_str(&json).ok())
        .unwrap_or_default()
}

fn save(path: &Path, facts: &[Fact]) -> Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(facts)?)?;
    Ok(())
}

/// Añade un dato. Devuelve false si ya estaba.
pub fn add(path: &Path, text: &str) -> Result<bool> {
    let text = text.trim().trim_end_matches('.').trim();
    if text.is_empty() {
        bail!("No hay nada que recordar");
    }
    if text.chars().count() > MAX_FACT_CHARS {
        bail!("El dato es demasiado largo (máximo {} caracteres): resúmelo en una frase", MAX_FACT_CHARS);
    }
    let mut facts = load(path);
    if facts.iter().any(|f| f.text.to_lowercase() == text.to_lowercase()) {
        return Ok(false);
    }
    if facts.len() >= MAX_FACTS {
        bail!("La memoria está llena ({} datos). Borra alguno con /forget <número>", MAX_FACTS);
    }
    facts.push(Fact { text: text.to_string(), added: Local::now().format("%Y-%m-%d").to_string() });
    save(path, &facts)?;
    Ok(true)
}

/// Borra el dato número `number` (empezando en 1).
pub fn remove(path: &Path, number: usize) -> Result<Fact> {
    let mut facts = load(path);
    if number == 0 || number > facts.len() {
        bail!("No hay ningún dato con el número {}. Usa /memory para ver la lista", number);
    }
    let removed = facts.remove(number - 1);
    save(path, &facts)?;
    Ok(removed)
}

pub fn clear(path: &Path) -> Result<usize> {
    let count = load(path).len();
    if path.exists() {
        std::fs::remove_file(path)?;
    }
    Ok(count)
}

/// Sección para las instrucciones del modelo (None si no hay datos).
pub fn prompt_section(path: &Path) -> Option<String> {
    let facts = load(path);
    if facts.is_empty() {
        return None;
    }
    let list: Vec<String> = facts.iter().map(|f| format!("- {}", f.text)).collect();
    Some(format!(
        "Datos sobre el usuario que te pidió recordar (tenlos en cuenta cuando sean pertinentes; no los repitas si no vienen al caso):\n{}",
        list.join("\n")
    ))
}

/// Si el mensaje contiene una frase del tipo "recuerda que..." o "me llamo...", devuelve esa
/// frase para proponer recordarla. Las preguntas no cuentan.
pub fn suggest(message: &str) -> Option<String> {
    for sentence in message.split(['.', '\n', '!']) {
        let sentence = sentence.trim();
        if sentence.is_empty() || sentence.contains('?') || sentence.contains('¿') {
            continue;
        }
        let lower = sentence.to_lowercase();
        if let Some(trigger) = TRIGGERS.iter().find(|t| lower.contains(*t)) {
            // "Recuerda que X" → "X"; en el resto se guarda la frase entera
            let text = match ["recuerda que", "no olvides que", "ten en cuenta que"].iter().find(|p| **p == *trigger) {
                Some(prefix) => {
                    let start = lower.find(prefix).unwrap() + prefix.len();
                    sentence[start..].trim().to_string()
                }
                None => sentence.to_string(),
            };
            let text = strip_greeting(text.trim_matches(|c: char| c == ',' || c == ':' || c.is_whitespace()));
            if text.chars().count() >= 6 && text.chars().count() <= MAX_FACT_CHARS {
                return Some(capitalize(&text));
            }
        }
    }
    None
}

/// "Hola, me llamo X" → "me llamo X": el saludo no aporta nada al dato.
fn strip_greeting(text: &str) -> String {
    let lower = text.to_lowercase();
    for greeting in ["buenos días", "buenas tardes", "buenas noches", "buenas", "hola"] {
        if lower.starts_with(greeting) {
            return text[greeting.len()..].trim_start_matches(|c: char| c == ',' || c == '!' || c.is_whitespace()).to_string();
        }
    }
    text.to_string()
}

fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    chars.next().map_or(String::new(), |c| c.to_uppercase().collect::<String>() + chars.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_file(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("memory_test_{}_{}.json", name, std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    #[test]
    fn adds_lists_and_removes_facts() {
        let path = temp_file("crud");
        assert!(prompt_section(&path).is_none());
        assert!(!path.exists(), "el archivo solo se crea al recordar algo");
        assert!(add(&path, "Mi empresa es AppOX.").unwrap());
        assert!(!add(&path, "mi empresa es appox").unwrap(), "no duplica");
        assert!(add(&path, "Prefiero respuestas cortas").unwrap());
        assert_eq!(load(&path).len(), 2);
        assert!(prompt_section(&path).unwrap().ends_with("- Mi empresa es AppOX\n- Prefiero respuestas cortas"));
        assert_eq!(remove(&path, 1).unwrap().text, "Mi empresa es AppOX");
        assert!(remove(&path, 5).is_err());
        assert_eq!(clear(&path).unwrap(), 1);
        assert!(!path.exists());
    }

    #[test]
    fn suggests_facts_from_explicit_phrases() {
        assert_eq!(suggest("Recuerda que el lanzamiento es el 15 de marzo. Gracias").as_deref(), Some("El lanzamiento es el 15 de marzo"));
        assert_eq!(suggest("Hola, me llamo Norex y necesito ayuda").as_deref(), Some("Me llamo Norex y necesito ayuda"));
        assert_eq!(suggest("Buenos días, trabajo en AppOX").as_deref(), Some("Trabajo en AppOX"));
        assert_eq!(suggest("Prefiero que respondas en tono formal").as_deref(), Some("Prefiero que respondas en tono formal"));
        assert_eq!(suggest("¿Recuerdas que te dije mi nombre?"), None, "las preguntas no cuentan");
        assert_eq!(suggest("Escribe un poema sobre el mar"), None);
    }
}

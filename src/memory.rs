//! Memoria a largo plazo: datos que el usuario pide recordar (su nombre, su empresa, sus
//! preferencias...) y que el modelo tiene en cuenta en todas las sesiones.
//! Se guardan en memory.json, que se crea al recordar el primer dato.
//!
//! Es una memoria canónica: los datos con un tema único (nombre, trabajo, residencia...) tienen una
//! sola versión vigente. Un dato nuevo del mismo tema sustituye al anterior, así el modelo nunca ve
//! dos versiones contradictorias. Los datos sin tema (preferencias, fechas...) se acumulan.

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

/// Temas con un solo valor vigente, y las frases que los identifican.
const TOPICS: [(&str, &[&str]); 6] = [
    ("nombre", &["me llamo", "mi nombre es"]),
    ("trabajo", &["trabajo en", "mi empresa", "trabajo para"]),
    ("cargo", &["mi cargo es", "mi puesto es", "trabajo como"]),
    ("residencia", &["vivo en", "resido en"]),
    ("correo", &["mi correo", "mi email", "mi e-mail"]),
    ("teléfono", &["mi teléfono", "mi telefono", "mi número de teléfono", "mi móvil"]),
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fact {
    pub text: String,
    pub added: String,
    /// Tema con un único valor vigente (nombre, trabajo...). Los datos guardados antes no lo tienen:
    /// se deduce al leerlos.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    /// Fecha en que se sustituyó por última vez un dato de este tema
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated: Option<String>,
}

/// Resultado de recordar un dato.
#[derive(Debug, PartialEq)]
pub enum Added {
    New,
    Duplicate,
    /// Sustituyó a estos datos del mismo tema
    Replaced(Vec<Fact>),
}

/// Tema de un dato, según las frases que contiene. None si no tiene un tema único.
pub fn topic_of(text: &str) -> Option<&'static str> {
    let lower = text.to_lowercase();
    // "trabajo como" es un cargo, no una empresa: se mira antes que "trabajo en"
    let ordered = [2, 0, 1, 3, 4, 5];
    ordered.iter().map(|&i| TOPICS[i])
        .find(|(_, phrases)| phrases.iter().any(|p| lower.contains(p)))
        .map(|(topic, _)| topic)
}

pub fn load(path: &Path) -> Vec<Fact> {
    let mut facts: Vec<Fact> = std::fs::read_to_string(path).ok()
        .and_then(|json| serde_json::from_str(&json).ok())
        .unwrap_or_default();
    for fact in &mut facts {
        if fact.topic.is_none() {
            fact.topic = topic_of(&fact.text).map(String::from);
        }
    }
    facts
}

/// Datos guardados del mismo tema que `text` (y distintos de él): los que sustituiría.
pub fn same_topic(path: &Path, text: &str) -> Vec<Fact> {
    let Some(topic) = topic_of(text) else { return Vec::new() };
    let text = normalize(text);
    load(path).into_iter()
        .filter(|f| f.topic.as_deref() == Some(topic) && f.text.to_lowercase() != text.to_lowercase())
        .collect()
}

fn normalize(text: &str) -> &str {
    text.trim().trim_end_matches('.').trim()
}

fn save(path: &Path, facts: &[Fact]) -> Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(facts)?)?;
    Ok(())
}

/// Añade un dato. Si tiene un tema que ya estaba, sustituye a los datos de ese tema (ocupa el lugar
/// del primero). Quien llama decide antes si quiere sustituirlos (ver `same_topic`).
pub fn add(path: &Path, text: &str) -> Result<Added> {
    let text = normalize(text);
    if text.is_empty() {
        bail!("No hay nada que recordar");
    }
    if text.chars().count() > MAX_FACT_CHARS {
        bail!("El dato es demasiado largo (máximo {} caracteres): resúmelo en una frase", MAX_FACT_CHARS);
    }
    let mut facts = load(path);
    if facts.iter().any(|f| f.text.to_lowercase() == text.to_lowercase()) {
        return Ok(Added::Duplicate);
    }
    let today = Local::now().format("%Y-%m-%d").to_string();
    let topic = topic_of(text);
    let position = topic.and_then(|t| facts.iter().position(|f| f.topic.as_deref() == Some(t)));
    let replaced: Vec<Fact> = match topic {
        Some(t) => {
            let (old, kept): (Vec<Fact>, Vec<Fact>) = facts.into_iter().partition(|f| f.topic.as_deref() == Some(t));
            facts = kept;
            old
        }
        None => Vec::new(),
    };
    if replaced.is_empty() && facts.len() >= MAX_FACTS {
        bail!("La memoria está llena ({} datos). Borra alguno con /forget <número>", MAX_FACTS);
    }
    let fact = Fact {
        text: text.to_string(),
        added: replaced.first().map_or(today.clone(), |f| f.added.clone()),
        topic: topic.map(String::from),
        updated: (!replaced.is_empty()).then_some(today),
    };
    match position {
        Some(i) => facts.insert(i.min(facts.len()), fact),
        None => facts.push(fact),
    }
    save(path, &facts)?;
    Ok(if replaced.is_empty() { Added::New } else { Added::Replaced(replaced) })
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

/// Datos que proponer recordar de un mensaje. Una frase que mezcla varios temas ("Me llamo Norex y
/// trabajo en AppOX") se separa en un dato por tema, para que cada uno se pueda sustituir por separado.
pub fn suggest_all(message: &str) -> Vec<String> {
    let Some(fact) = suggest(message) else { return Vec::new() };
    let parts: Vec<String> = fact.split(|c| c == ',' || c == ';')
        .flat_map(|p| p.split(" y "))
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();
    let with_topic: Vec<&String> = parts.iter().filter(|p| topic_of(p).is_some()).collect();
    let distinct: std::collections::HashSet<_> = with_topic.iter().filter_map(|p| topic_of(p)).collect();
    // Solo se separa si cada parte con tema es de un tema distinto y no se pierde nada sin tema
    if distinct.len() >= 2 && with_topic.len() == parts.len() && distinct.len() == parts.len() {
        parts.iter().map(|p| capitalize(p)).collect()
    } else {
        vec![fact]
    }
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
        assert_eq!(add(&path, "Mi empresa es AppOX.").unwrap(), Added::New);
        assert_eq!(add(&path, "mi empresa es appox").unwrap(), Added::Duplicate, "no duplica");
        assert_eq!(add(&path, "Prefiero respuestas cortas").unwrap(), Added::New);
        assert_eq!(load(&path).len(), 2);
        assert!(prompt_section(&path).unwrap().ends_with("- Mi empresa es AppOX\n- Prefiero respuestas cortas"));
        assert_eq!(remove(&path, 1).unwrap().text, "Mi empresa es AppOX");
        assert!(remove(&path, 5).is_err());
        assert_eq!(clear(&path).unwrap(), 1);
        assert!(!path.exists());
    }

    #[test]
    fn detects_topics() {
        assert_eq!(topic_of("Me llamo Norex"), Some("nombre"));
        assert_eq!(topic_of("Trabajo en AppOX"), Some("trabajo"));
        assert_eq!(topic_of("Mi empresa es AppOX"), Some("trabajo"));
        assert_eq!(topic_of("Trabajo como desarrollador"), Some("cargo"));
        assert_eq!(topic_of("Vivo en Madrid"), Some("residencia"));
        assert_eq!(topic_of("Prefiero respuestas cortas"), None);
        assert_eq!(topic_of("El lanzamiento es el 15 de marzo"), None);
    }

    #[test]
    fn a_new_fact_replaces_the_old_one_of_the_same_topic() {
        let path = temp_file("canonica");
        add(&path, "Me llamo Norex").unwrap();
        add(&path, "Trabajo en AppOX").unwrap();
        add(&path, "Prefiero respuestas cortas").unwrap();
        assert!(same_topic(&path, "Prefiero tono formal").is_empty(), "las preferencias se acumulan");
        assert!(same_topic(&path, "trabajo en appox.").is_empty(), "el mismo dato no es un conflicto");
        let old = same_topic(&path, "Mi empresa es Biddox");
        assert_eq!(old.len(), 1);
        assert_eq!(old[0].text, "Trabajo en AppOX");

        match add(&path, "Mi empresa es Biddox").unwrap() {
            Added::Replaced(replaced) => assert_eq!(replaced[0].text, "Trabajo en AppOX"),
            other => panic!("debía sustituir: {:?}", other),
        }
        let facts = load(&path);
        let texts: Vec<&str> = facts.iter().map(|f| f.text.as_str()).collect();
        assert_eq!(texts, vec!["Me llamo Norex", "Mi empresa es Biddox", "Prefiero respuestas cortas"], "ocupa el lugar del anterior");
        assert!(facts[1].updated.is_some());
        assert!(prompt_section(&path).unwrap().contains("Biddox") && !prompt_section(&path).unwrap().contains("AppOX"));
        let _ = clear(&path);
    }

    #[test]
    fn old_files_get_topics_and_duplicates_are_consolidated() {
        let path = temp_file("antigua");
        // Formato anterior, sin temas, con dos datos contradictorios
        std::fs::write(&path, r#"[{"text":"Trabajo en AppOX","added":"2026-01-01"},{"text":"Prefiero tú","added":"2026-01-02"},{"text":"Trabajo en Acme","added":"2026-02-01"}]"#).unwrap();
        let facts = load(&path);
        assert_eq!(facts[0].topic.as_deref(), Some("trabajo"));
        assert_eq!(facts[1].topic, None);
        assert_eq!(same_topic(&path, "Trabajo en Biddox").len(), 2);
        assert!(matches!(add(&path, "Trabajo en Biddox").unwrap(), Added::Replaced(old) if old.len() == 2));
        let texts: Vec<String> = load(&path).into_iter().map(|f| f.text).collect();
        assert_eq!(texts, vec!["Trabajo en Biddox", "Prefiero tú"]);
        let _ = clear(&path);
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

    #[test]
    fn splits_sentences_that_mix_topics() {
        assert_eq!(suggest_all("Hola, me llamo Norex y trabajo en AppOX. ¿Qué puedes hacer?"), vec!["Me llamo Norex", "Trabajo en AppOX"]);
        assert_eq!(suggest_all("Me llamo Ana, vivo en Bogotá y trabajo como diseñadora"), vec!["Me llamo Ana", "Vivo en Bogotá", "Trabajo como diseñadora"]);
        // Con una parte sin tema no se separa: se perdería información
        assert_eq!(suggest_all("Me llamo Norex y necesito ayuda"), vec!["Me llamo Norex y necesito ayuda"]);
        assert_eq!(suggest_all("Prefiero respuestas cortas y en español"), vec!["Prefiero respuestas cortas y en español"]);
        assert!(suggest_all("Escribe un poema").is_empty());
    }
}

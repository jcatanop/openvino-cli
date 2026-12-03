//! Consejo (/council): varios miembros con roles distintos analizan una idea, debaten entre sí
//! y un moderador sintetiza el resultado.
//!
//! Para evitar que un mismo modelo con distintos "sombreros" se dé la razón a sí mismo:
//! - la apertura es independiente (ningún miembro ve a los demás),
//! - cada rol tiene criterios concretos y hay un abogado del diablo,
//! - el moderador debe recoger los desacuerdos, no ocultarlos.

use anyhow::{bail, Context, Result};
use colored::*;
use serde::Deserialize;
use std::collections::HashSet;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use crate::ollama::{AgentMessage, OllamaClient};

pub const COUNCILS_FILE: &str = "./councils.toml";
/// Configuración por defecto, usada si no existe councils.toml
const DEFAULT_COUNCILS: &str = include_str!("../councils.toml");
const DEFAULT_TEMPERATURE: f64 = 0.8;
const MODERATOR_TEMPERATURE: f64 = 0.3;
const MAX_DEBATE_ROUNDS: usize = 3;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CouncilsFile {
    #[serde(rename = "council", default)]
    councils: Vec<Council>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Council {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Modelo por defecto de los miembros y del moderador (si se omite, el del chat)
    pub model: Option<String>,
    pub think: Option<bool>,
    #[serde(default = "default_rounds")]
    pub debate_rounds: usize,
    pub moderator_model: Option<String>,
    /// Intervenciones que se generan a la vez en la apertura y en cada ronda de debate (son
    /// independientes entre sí). 1 = una a una, mostrando el texto a medida que se genera.
    #[serde(default = "default_parallel")]
    pub parallel: usize,
    #[serde(rename = "member", default)]
    pub members: Vec<Member>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    pub id: String,
    pub name: String,
    pub focus: String,
    pub model: Option<String>,
    pub temperature: Option<f64>,
}

fn default_rounds() -> usize {
    1
}

/// ov-serve genera hasta 4 peticiones a la vez por defecto (--parallel); Ollama también (OLLAMA_NUM_PARALLEL).
/// Si el servidor atiende de una en una, las peticiones simplemente esperan su turno.
fn default_parallel() -> usize {
    4
}

const MAX_PARALLEL: usize = 16;

impl Council {
    pub fn member_model<'a>(&'a self, member: &'a Member, chat_model: &'a str) -> &'a str {
        member.model.as_deref().or(self.model.as_deref()).unwrap_or(chat_model)
    }

    pub fn moderator<'a>(&'a self, chat_model: &'a str) -> &'a str {
        self.moderator_model.as_deref().or(self.model.as_deref()).unwrap_or(chat_model)
    }
}

pub fn load_councils(path: &Path) -> Result<Vec<Council>> {
    let content = if path.exists() {
        std::fs::read_to_string(path).with_context(|| format!("No se pudo leer {}", path.display()))?
    } else {
        DEFAULT_COUNCILS.to_string()
    };
    parse_councils(&content).with_context(|| format!("Error en {}", path.display()))
}

fn parse_councils(content: &str) -> Result<Vec<Council>> {
    let councils = toml::from_str::<CouncilsFile>(content)?.councils;
    if councils.is_empty() {
        bail!("no hay ningún [[council]] definido");
    }
    let mut ids = HashSet::new();
    for council in &councils {
        if council.id.trim().is_empty() || council.id.contains(char::is_whitespace) {
            bail!("el id '{}' no es válido: no puede estar vacío ni tener espacios", council.id);
        }
        if !ids.insert(council.id.as_str()) {
            bail!("el consejo '{}' está repetido", council.id);
        }
        if council.members.len() < 2 {
            bail!("el consejo '{}' necesita al menos 2 miembros", council.id);
        }
        if council.parallel == 0 || council.parallel > MAX_PARALLEL {
            bail!("'parallel' del consejo '{}' debe estar entre 1 y {}", council.id, MAX_PARALLEL);
        }
        if council.debate_rounds > MAX_DEBATE_ROUNDS {
            bail!("el consejo '{}' tiene {} rondas de debate; el máximo es {}", council.id, council.debate_rounds, MAX_DEBATE_ROUNDS);
        }
        let mut member_ids = HashSet::new();
        for member in &council.members {
            if !member_ids.insert(member.id.as_str()) {
                bail!("el miembro '{}' está repetido en el consejo '{}'", member.id, council.id);
            }
            if member.focus.trim().is_empty() {
                bail!("el miembro '{}' del consejo '{}' no tiene 'focus'", member.id, council.id);
            }
            if member.temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
                bail!("la temperatura de '{}' debe estar entre 0 y 2", member.id);
            }
        }
    }
    Ok(councils)
}

/// "/council [consejo] <idea>": si la primera palabra es el id de un consejo, se usa ese;
/// si no, el primero de la lista con todo el texto como idea.
pub fn split_council_idea<'a>(councils: &'a [Council], input: &'a str) -> (&'a Council, &'a str) {
    let input = input.trim();
    let (first, rest) = input.split_once(char::is_whitespace).unwrap_or((input, ""));
    match councils.iter().find(|c| c.id == first) {
        Some(council) => (council, rest.trim()),
        None => (&councils[0], input),
    }
}

/// Intervención de un miembro en una fase del consejo.
#[derive(Debug, Clone)]
pub struct Intervention {
    pub member: String,
    pub phase: String,
    pub text: String,
}

fn member_system_prompt(council: &Council, member: &Member) -> String {
    format!(
        "Participas en el {} que analiza una idea. Tu rol: {}.\nTus criterios:\n{}\n\n\
         Reglas:\n- Habla SOLO desde tu rol y tus criterios; otros miembros cubren los demás aspectos.\n\
         - Sé concreto y específico para esta idea: evita generalidades que valdrían para cualquier proyecto.\n\
         - Distingue datos de supuestos: marca como SUPUESTO cualquier cifra o dato que no venga de la idea o del usuario.\n\
         - Sé creativo al proponer: busca formas de hacer crecer la idea, no solo de evaluarla.\n\
         - Responde en español, en unas 200-250 palabras, con viñetas.",
        council.name, member.name, member.focus.trim()
    )
}

pub fn opening_messages(council: &Council, member: &Member, idea: &str) -> Vec<AgentMessage> {
    vec![
        AgentMessage::new("system", member_system_prompt(council, member)),
        AgentMessage::new("user", format!(
            "IDEA A ANALIZAR:\n{}\n\nAnalízala desde tu rol con este formato:\n\
             **Fortalezas**\n**Debilidades**\n**Oportunidades**\n**Riesgos**\n\
             **Propuestas** (ideas concretas y creativas que la mejoren o la hagan crecer)",
            idea
        )),
    ]
}

pub fn debate_messages(council: &Council, member: &Member, idea: &str, user_note: Option<&str>,
                       previous: &[Intervention], round: usize) -> Vec<AgentMessage> {
    let others: String = previous.iter()
        .filter(|i| i.member != member.name)
        .map(|i| format!("### {}\n{}\n", i.member, i.text.trim()))
        .collect::<Vec<_>>()
        .join("\n");
    let own = previous.iter().find(|i| i.member == member.name).map_or("(no intervino)".to_string(), |i| i.text.trim().to_string());
    let note = user_note.map_or(String::new(), |n| format!("\nAPORTE DEL USUARIO (tenlo muy en cuenta):\n{}\n", n));
    vec![
        AgentMessage::new("system", member_system_prompt(council, member)),
        AgentMessage::new("user", format!(
            "IDEA:\n{}\n{}\nTU INTERVENCIÓN ANTERIOR:\n{}\n\nINTERVENCIONES DE LOS DEMÁS MIEMBROS:\n{}\n\
             Ronda de debate {}. Responde a los demás desde tu rol, citando a quién respondes:\n\
             **Discrepo**: qué propuestas o afirmaciones de otros no compartes y por qué.\n\
             **Apoyo y mejoro**: qué propuestas de otros apoyas y cómo las mejorarías desde tu área.\n\
             **Idea nueva**: una propuesta que combine aportes de varios miembros.\n\
             No repitas tu intervención anterior.",
            idea, note, own, others, round
        )),
    ]
}

const MODERATOR_PROMPT: &str = "Eres el moderador y secretario de un consejo que ha analizado una idea. \
No añades opiniones propias: sintetizas con fidelidad lo que dijeron los miembros, indicando qué rol aportó cada punto.
Es importante que NO ocultes los desacuerdos: si los miembros discreparon, recógelo.
Mantén marcados como SUPUESTO los datos y cifras que no vengan de la idea o del usuario.
Responde en español con exactamente estas secciones en Markdown:
# Informe del consejo: <título corto de la idea>
## Resumen ejecutivo
## Análisis DAFO
(Fortalezas, Debilidades, Oportunidades y Amenazas, con el rol entre paréntesis)
## Consensos
## Desacuerdos
## Versión mejorada de la idea
(una descripción completa y concreta de la idea que integre las mejores propuestas del consejo, \
redactada para que alguien pueda ponerla en marcha)
## Supuestos a validar
## Preguntas abiertas
## Próximos pasos";

pub fn synthesis_messages(council: &Council, idea: &str, user_note: Option<&str>, transcript: &[Intervention]) -> Vec<AgentMessage> {
    let text: String = transcript.iter()
        .map(|i| format!("### {} — {}\n{}\n", i.member, i.phase, i.text.trim()))
        .collect::<Vec<_>>()
        .join("\n");
    let note = user_note.map_or(String::new(), |n| format!("\nAPORTE DEL USUARIO:\n{}\n", n));
    vec![
        AgentMessage::new("system", MODERATOR_PROMPT),
        AgentMessage::new("user", format!("CONSEJO: {}\nIDEA ORIGINAL:\n{}\n{}\nINTERVENCIONES:\n{}", council.name, idea, note, text)),
    ]
}

pub fn temperature_options(temperature: f64) -> serde_json::Value {
    serde_json::json!({ "temperature": temperature })
}

pub fn member_temperature(member: &Member) -> f64 {
    member.temperature.unwrap_or(DEFAULT_TEMPERATURE)
}

pub fn moderator_temperature() -> f64 {
    MODERATOR_TEMPERATURE
}

/// Ejecuta una intervención mostrando el texto a medida que se genera.
pub async fn speak(client: &OllamaClient, model: &str, think: Option<bool>, messages: &[AgentMessage], temperature: f64, header: &str) -> Result<String> {
    println!("\n{}", header.bright_cyan().bold());
    let started = Instant::now();
    let reply = client.chat_stream(model, messages, &[], think, Some(&temperature_options(temperature)), |text| {
        print!("{}", text);
        let _ = io::stdout().flush();
    }).await?;
    println!("\n{}", format!("({} s)", started.elapsed().as_secs()).bright_black());
    Ok(reply.content.trim().to_string())
}

/// Una intervención pendiente de una fase del consejo.
pub struct Turn {
    pub member: String,
    pub model: String,
    pub header: String,
    pub messages: Vec<AgentMessage>,
    pub temperature: f64,
}

/// Ejecuta las intervenciones de una fase. Son independientes entre sí, así que con `parallel` > 1
/// se piden a la vez: el servidor las genera juntas si son del mismo modelo (ov-serve, Ollama con
/// OLLAMA_NUM_PARALLEL) y si no, las encola. Cada una se muestra entera al terminar. Con `parallel`
/// = 1 van de una en una, con el texto en directo. Devuelve los resultados en el orden de `turns`.
pub async fn speak_all(client: &OllamaClient, think: Option<bool>, turns: Vec<Turn>, parallel: usize) -> Vec<(String, Result<String>)> {
    use futures_util::StreamExt;
    if parallel <= 1 || turns.len() <= 1 {
        let mut results = Vec::new();
        for turn in turns {
            let result = speak(client, &turn.model, think, &turn.messages, turn.temperature, &turn.header).await;
            results.push((turn.member, result));
        }
        return results;
    }
    println!("{}", format!("⏳ {} intervenciones a la vez (hasta {} simultáneas); cada una se muestra al terminar...",
        turns.len(), parallel).bright_black());
    // Con varios modelos, se envían agrupados y empezando por el cargado: el servidor tiene un solo
    // modelo de chat en memoria, y así hay como mucho un cambio de modelo por fase
    let models: Vec<String> = turns.iter().map(|t| t.model.clone()).collect();
    let loaded = if models.iter().any(|m| *m != models[0]) { client.loaded_models().await } else { Vec::new() };
    let order = submission_order(&models, &loaded);
    let mut slots: Vec<Option<Turn>> = turns.into_iter().map(Some).collect();
    let ordered: Vec<(usize, Turn)> = order.into_iter().filter_map(|i| slots[i].take().map(|t| (i, t))).collect();
    let started = Instant::now();
    let mut results: Vec<(usize, String, Result<String>)> = futures_util::stream::iter(ordered)
        .map(|(i, turn)| async move {
            let options = temperature_options(turn.temperature);
            let reply = client.chat_stream(&turn.model, &turn.messages, &[], think, Some(&options), |_| {}).await;
            let result = reply.map(|r| r.content.trim().to_string());
            println!("\n{}", turn.header.bright_cyan().bold());
            match &result {
                Ok(text) => println!("{}", text),
                Err(e) => println!("{}", format!("   ⚠️  {:#}", e).bright_yellow()),
            }
            println!("{}", format!("({} s desde el inicio de la fase)", started.elapsed().as_secs()).bright_black());
            (i, turn.member, result)
        })
        .buffer_unordered(parallel)
        .collect()
        .await;
    results.sort_by_key(|(i, _, _)| *i);
    results.into_iter().map(|(_, member, result)| (member, result)).collect()
}

/// Orden de envío de las intervenciones de una fase: agrupadas por modelo, primero el que ya está
/// cargado y después en el orden en que aparece cada modelo. Dentro de cada grupo, el orden original.
fn submission_order(models: &[String], loaded: &[String]) -> Vec<usize> {
    let mut groups: Vec<&String> = Vec::new();
    for model in models {
        if !groups.contains(&model) {
            groups.push(model);
        }
    }
    groups.sort_by_key(|m| !loaded.contains(m));
    groups.iter()
        .flat_map(|group| models.iter().enumerate().filter(move |(_, m)| m == group).map(|(i, _)| i))
        .collect()
}

/// Extrae una sección "## <título>" del informe (hasta la siguiente sección de nivel 2).
pub fn extract_section(report: &str, title: &str) -> Option<String> {
    let lines: Vec<&str> = report.lines().collect();
    let start = lines.iter().position(|l| {
        let l = l.trim();
        l.starts_with("## ") && l.trim_start_matches('#').trim().to_lowercase().starts_with(&title.to_lowercase())
    })?;
    let body: Vec<&str> = lines[start + 1..].iter().take_while(|l| !l.trim_start().starts_with("## ")).copied().collect();
    let text = body.join("\n").trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// Documento Markdown con el informe y todas las intervenciones, para guardar en workspace/council/.
pub fn render_document(council: &Council, idea: &str, user_note: Option<&str>, report: &str,
                       transcript: &[Intervention], models: &[(String, String)], date: &str) -> String {
    let mut doc = format!("{}\n\n---\n\n## Datos del consejo\n\n- **Consejo:** {}\n- **Fecha:** {}\n- **Idea original:** {}\n",
        report.trim(), council.name, date, idea);
    if let Some(note) = user_note {
        doc.push_str(&format!("- **Aporte del usuario:** {}\n", note));
    }
    doc.push_str("- **Miembros:**\n");
    for (member, model) in models {
        doc.push_str(&format!("  - {} ({})\n", member, model));
    }
    doc.push_str("\n## Intervenciones completas\n");
    for i in transcript {
        doc.push_str(&format!("\n### {} — {}\n\n{}\n", i.member, i.phase, i.text.trim()));
    }
    doc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_councils_are_valid() {
        let councils = parse_councils(DEFAULT_COUNCILS).unwrap();
        let ids: Vec<_> = councils.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["negocio", "producto"]);
        assert!(councils.iter().all(|c| c.members.iter().any(|m| m.id == "critico")), "todos tienen abogado del diablo");
        assert_eq!(councils[0].members.len(), 6);
    }

    #[test]
    fn groups_interventions_by_model_starting_with_the_loaded_one() {
        let models: Vec<String> = ["m1", "m2", "m1", "m2", "m3"].iter().map(|m| m.to_string()).collect();
        assert_eq!(submission_order(&models, &[]), vec![0, 2, 1, 3, 4]);
        assert_eq!(submission_order(&models, &["m2".to_string()]), vec![1, 3, 0, 2, 4]);
        let same: Vec<String> = vec!["m".into(); 3];
        assert_eq!(submission_order(&same, &[]), vec![0, 1, 2], "con un solo modelo no cambia nada");
    }

    #[test]
    fn rejects_invalid_councils() {
        let one_member = "[[council]]\nid = \"x\"\nname = \"X\"\n[[council.member]]\nid = \"a\"\nname = \"A\"\nfocus = \"f\"\n";
        assert!(parse_councils(one_member).is_err());
        let duplicated = format!("{}[[council.member]]\nid = \"a\"\nname = \"B\"\nfocus = \"f\"\n", one_member);
        assert!(parse_councils(&duplicated).is_err());
        let ok = format!("{}[[council.member]]\nid = \"b\"\nname = \"B\"\nfocus = \"f\"\n", one_member);
        let councils = parse_councils(&ok).unwrap();
        assert_eq!(councils[0].debate_rounds, 1);
        assert_eq!(councils[0].parallel, 4, "por defecto, las peticiones simultáneas de ov-serve");
        assert_eq!(councils[0].member_model(&councils[0].members[0], "chat"), "chat");
        assert!(parse_councils("").is_err());
        for parallel in ["0", "17"] {
            let invalid = ok.replacen("name = \"X\"\n", &format!("name = \"X\"\nparallel = {}\n", parallel), 1);
            assert!(parse_councils(&invalid).is_err(), "parallel = {}", parallel);
        }
        let one = ok.replacen("name = \"X\"\n", "name = \"X\"\nparallel = 1\n", 1);
        assert_eq!(parse_councils(&one).unwrap()[0].parallel, 1);
    }

    #[test]
    fn splits_council_from_idea() {
        let councils = parse_councils(DEFAULT_COUNCILS).unwrap();
        let (council, idea) = split_council_idea(&councils, "producto Una app para recetas");
        assert_eq!((council.id.as_str(), idea), ("producto", "Una app para recetas"));
        let (council, idea) = split_council_idea(&councils, "Abrir una cafetería de especialidad");
        assert_eq!((council.id.as_str(), idea), ("negocio", "Abrir una cafetería de especialidad"));
    }

    #[test]
    fn opening_is_independent_and_debate_shows_others() {
        let councils = parse_councils(DEFAULT_COUNCILS).unwrap();
        let council = &councils[0];
        let (a, b) = (&council.members[0], &council.members[1]);
        let opening = opening_messages(council, a, "Idea X");
        assert!(opening[0].content.contains(&a.name) && opening[1].content.contains("Idea X"));

        let previous = vec![
            Intervention { member: a.name.clone(), phase: "Apertura".into(), text: "Mi análisis A".into() },
            Intervention { member: b.name.clone(), phase: "Apertura".into(), text: "Mi análisis B".into() },
        ];
        let debate = debate_messages(council, a, "Idea X", Some("Enfócate en jóvenes"), &previous, 1);
        let user = &debate[1].content;
        assert!(user.contains("TU INTERVENCIÓN ANTERIOR:\nMi análisis A"));
        assert!(user.contains(&format!("### {}\nMi análisis B", b.name)));
        assert!(!user.contains(&format!("### {}\nMi análisis A", a.name)), "no se ve a sí mismo entre los demás");
        assert!(user.contains("Enfócate en jóvenes"));
    }

    #[test]
    fn extracts_improved_version_section() {
        let report = "# Informe del consejo: X\n## Resumen ejecutivo\nResumen\n## Versión mejorada de la idea\nUna app que...\ncon dos líneas\n## Supuestos a validar\n- S1";
        assert_eq!(extract_section(report, "Versión mejorada").unwrap(), "Una app que...\ncon dos líneas");
        assert!(extract_section(report, "No existe").is_none());
    }

    #[test]
    fn document_includes_report_and_transcript() {
        let councils = parse_councils(DEFAULT_COUNCILS).unwrap();
        let transcript = vec![Intervention { member: "Finanzas".into(), phase: "Apertura".into(), text: "Costes".into() }];
        let doc = render_document(&councils[0], "Idea", Some("nota"), "# Informe", &transcript,
            &[("Finanzas".into(), "modelo".into())], "2026-09-27");
        assert!(doc.starts_with("# Informe"));
        assert!(doc.contains("**Aporte del usuario:** nota") && doc.contains("### Finanzas — Apertura\n\nCostes"));
    }
}

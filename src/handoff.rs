//! Handoff entre agentes: lo que un agente deja al siguiente al terminar su tarea.
//!
//! Los archivos los registra el programa a partir de las herramientas que se completaron (dato
//! objetivo, aunque la tarea falle a medias). Lo hecho, las decisiones y lo pendiente los declara
//! el agente en su respuesta final, con las secciones que le piden las reglas comunes.

/// Máximo de caracteres de "hecho" de cada agente en las instrucciones de los siguientes.
const MAX_DONE_CHARS: usize = 600;
/// Máximo de elementos de cada lista (decisiones, pendiente) por agente.
const MAX_ITEMS: usize = 6;
/// Máximo de archivos que se listan por agente.
const MAX_FILES: usize = 30;

/// Formato de la respuesta final que se pide en las tareas de un equipo (orquestador y corrector).
/// No va en las reglas comunes: el analista de datos responde al usuario y el agente de pruebas
/// tiene su propio formato (ESTADO: OK | FALLOS).
pub const REPORT_RULES: &str = "Primero haz tu tarea con las herramientas: crea o modifica los archivos con write_file o edit_file. \
Solo cuando estén escritos, responde sin llamar herramientas, en español, con estas tres secciones:
Hecho: lo que hiciste, en una o dos frases.
Decisiones:
- cada decisión que el siguiente agente deba respetar (nombres, estructura, colores, versiones...)
Pendiente:
- lo que no pudiste hacer o falta comprobar (escribe \"- nada\" si no queda nada)";

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Handoff {
    pub agent: String,
    pub task: String,
    pub completed: bool,
    pub error: Option<String>,
    pub done: String,
    pub files: Vec<String>,
    pub decisions: Vec<String>,
    pub pending: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum Section {
    Done,
    Decisions,
    Pending,
}

/// Reconoce el encabezado de una sección ("Hecho:", "**Decisiones**", "## Pendiente"...) y devuelve
/// el texto que lo sigue en la misma línea.
fn section_header(line: &str) -> Option<(Section, String)> {
    let clean = line.trim().trim_start_matches('#').trim().replace("**", "");
    let lower = clean.to_lowercase();
    for (names, section) in [
        (&["hecho", "lo que hice", "resumen"][..], Section::Done),
        (&["decisiones", "decisión", "decision"][..], Section::Decisions),
        (&["pendiente", "pendientes", "falta"][..], Section::Pending),
    ] {
        for name in names {
            if let Some(rest) = lower.strip_prefix(name) {
                let rest_trimmed = rest.trim_start();
                // Solo es encabezado si tras el nombre viene ":" o nada
                if rest_trimmed.is_empty() || rest_trimmed.starts_with(':') {
                    let offset = clean.len() - rest_trimmed.len();
                    let after = clean[offset..].trim_start_matches(':').trim().to_string();
                    return Some((section, after));
                }
            }
        }
    }
    None
}

/// Quita las viñetas del principio ("- ", "* ", "• ", también repetidas: "- - nada").
fn strip_bullets(item: &str) -> &str {
    item.trim().trim_start_matches(|c: char| matches!(c, '-' | '*' | '•') || c.is_whitespace())
}

fn is_nothing(item: &str) -> bool {
    matches!(strip_bullets(item).trim_end_matches('.').to_lowercase().as_str(), "nada" | "ninguno" | "ninguna" | "no" | "n/a" | "")
}

/// Separa la respuesta final de un agente en (hecho, decisiones, pendiente). Si no usa las
/// secciones, todo el texto cuenta como "hecho".
pub fn parse_report(text: &str) -> (String, Vec<String>, Vec<String>) {
    let mut done = Vec::new();
    let mut decisions = Vec::new();
    let mut pending = Vec::new();
    let mut current: Option<Section> = None;
    let mut found_header = false;
    for line in text.lines() {
        if let Some((section, rest)) = section_header(line) {
            found_header = true;
            current = Some(section);
            let rest = strip_bullets(&rest).to_string();
            if !rest.is_empty() {
                match section {
                    Section::Done => done.push(rest),
                    Section::Decisions if !is_nothing(&rest) => decisions.push(rest),
                    Section::Pending if !is_nothing(&rest) => pending.push(rest),
                    _ => {}
                }
            }
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item = strip_bullets(trimmed).to_string();
        match current {
            Some(Section::Decisions) if !is_nothing(&item) => decisions.push(item),
            Some(Section::Pending) if !is_nothing(&item) => pending.push(item),
            Some(Section::Decisions) | Some(Section::Pending) => {}
            Some(Section::Done) | None => done.push(trimmed.to_string()),
        }
    }
    if !found_header {
        return (text.trim().to_string(), Vec::new(), Vec::new());
    }
    (done.join(" "), decisions, pending)
}

impl Handoff {
    /// Handoff de una tarea a partir de su resultado y de los archivos que escribió el agente.
    pub fn new(agent: &str, task: &str, result: &anyhow::Result<String>, files: Vec<String>) -> Self {
        let (done, decisions, pending, error) = match result {
            Ok(report) => {
                let (done, decisions, pending) = parse_report(report);
                (done, decisions, pending, None)
            }
            Err(e) => (String::new(), Vec::new(), Vec::new(), Some(format!("{:#}", e))),
        };
        Handoff { agent: agent.to_string(), task: task.to_string(), completed: result.is_ok(), error, done, files, decisions, pending }
    }

    /// Bloque compacto para las instrucciones de otro agente.
    pub fn render(&self) -> String {
        let mut text = format!("- {}{}\n", self.agent, if self.completed { "" } else { " (NO completó su tarea)" });
        text.push_str(&format!("  Tarea: {}\n", self.task.trim()));
        if let Some(error) = &self.error {
            text.push_str(&format!("  Error: {}\n", truncate(error, 300)));
        }
        if !self.done.is_empty() {
            text.push_str(&format!("  Hecho: {}\n", truncate(&self.done, MAX_DONE_CHARS)));
        }
        if !self.files.is_empty() {
            let shown: Vec<&str> = self.files.iter().take(MAX_FILES).map(String::as_str).collect();
            let more = self.files.len().saturating_sub(MAX_FILES);
            text.push_str(&format!("  Archivos creados o modificados: {}{}\n", shown.join(", "),
                if more > 0 { format!(" (y {} más)", more) } else { String::new() }));
        } else {
            text.push_str("  Archivos creados o modificados: ninguno\n");
        }
        for (label, items) in [("Decisiones", &self.decisions), ("Pendiente", &self.pending)] {
            if !items.is_empty() {
                text.push_str(&format!("  {}:\n", label));
                for item in items.iter().take(MAX_ITEMS) {
                    text.push_str(&format!("    - {}\n", truncate(item, 200)));
                }
            }
        }
        text
    }
}

/// Handoffs de todo el equipo, para las instrucciones de un agente. Vacío si no hay ninguno.
pub fn render_all(handoffs: &[Handoff]) -> String {
    handoffs.iter().map(Handoff::render).collect::<Vec<_>>().join("")
}

/// Lo que quedó pendiente en todo el equipo, con el agente que lo dejó.
pub fn all_pending(handoffs: &[Handoff]) -> Vec<String> {
    handoffs.iter()
        .flat_map(|h| h.pending.iter().map(move |p| format!("{}: {}", h.agent, p)))
        .collect()
}

fn truncate(text: &str, max: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max {
        text.to_string()
    } else {
        format!("{}…", text.chars().take(max).collect::<String>())
    }
}

/// Ruta normalizada de un archivo escrito por un agente ("./src/a.js" → "src/a.js").
pub fn normalize_path(path: &str) -> String {
    path.trim().trim_start_matches("./").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_report_sections() {
        let report = "**Hecho:** Creé la página con la carta.\n\n## Decisiones\n- Color principal #E67E22\n* Fuente: Lora\n\nPendiente:\n- nada";
        let (done, decisions, pending) = parse_report(report);
        assert_eq!(done, "Creé la página con la carta.");
        assert_eq!(decisions, vec!["Color principal #E67E22", "Fuente: Lora"]);
        assert!(pending.is_empty());
    }

    #[test]
    fn nothing_pending_in_any_bullet_style() {
        // Formatos reales de qwen2.5-coder: "Pendiente: - nada" y "- - nada"
        assert!(parse_report("Hecho: x\nPendiente: - nada").2.is_empty());
        assert!(parse_report("Hecho: x\nPendiente:\n- - nada").2.is_empty());
        assert_eq!(parse_report("Hecho: x\nPendiente: - revisar el pie").2, vec!["revisar el pie"]);
    }

    #[test]
    fn text_without_sections_counts_as_done() {
        let (done, decisions, pending) = parse_report("He creado index.html y styles.css.\nTodo listo.");
        assert_eq!(done, "He creado index.html y styles.css.\nTodo listo.");
        assert!(decisions.is_empty() && pending.is_empty());
    }

    #[test]
    fn header_words_inside_sentences_are_not_sections() {
        // "Falta..." al principio de frase sin dos puntos no es un encabezado
        let (done, _, pending) = parse_report("Hecho: index.html\nPendiente: revisar los enlaces del menú");
        assert_eq!(done, "index.html");
        assert_eq!(pending, vec!["revisar los enlaces del menú"]);
        assert!(section_header("Faltaría añadir tests").is_none());
        assert!(section_header("Hecho a mano").is_none());
    }

    #[test]
    fn failed_tasks_keep_their_files() {
        let result: anyhow::Result<String> = Err(anyhow::anyhow!("El agente no terminó tras 25 pasos"));
        let handoff = Handoff::new("Agente de código", "Crear la API", &result, vec!["src/api.js".into()]);
        assert!(!handoff.completed);
        let text = handoff.render();
        assert!(text.contains("NO completó") && text.contains("src/api.js") && text.contains("25 pasos"));
    }

    #[test]
    fn renders_files_decisions_and_pending() {
        let result: anyhow::Result<String> = Ok("Hecho: logo\nDecisiones:\n- naranja #E67E22\nPendiente:\n- versión oscura".into());
        let handoff = Handoff::new("Diseño", "Logo", &result, vec!["logo.svg".into()]);
        let text = handoff.render();
        assert!(text.contains("Archivos creados o modificados: logo.svg"));
        assert!(text.contains("- naranja #E67E22") && text.contains("- versión oscura"));
        assert_eq!(all_pending(&[handoff]), vec!["Diseño: versión oscura"]);
    }

    #[test]
    fn normalizes_paths() {
        assert_eq!(normalize_path("./src/a.js"), "src/a.js");
        assert_eq!(normalize_path("index.html"), "index.html");
    }
}

//! Estado persistente de un proyecto de /project: qué se pidió en cada ejecución, qué hizo cada
//! agente (su handoff) y cómo acabó la verificación. Se guarda en <proyecto>/.ov-client/ y se le
//! da a un /project posterior sobre la misma carpeta, que así sabe lo que se decidió y lo que quedó
//! pendiente, no solo qué archivos hay.

use crate::handoff::Handoff;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Carpeta del programa dentro de cada proyecto. Los agentes no la ven ni pueden escribir en ella.
pub const STATE_DIR: &str = ".ov-client";
const STATE_FILE: &str = "estado.json";
const STATE_MARKDOWN: &str = "estado.md";
/// Ejecuciones que se conservan (las más antiguas se descartan)
const MAX_RUNS: usize = 10;
/// Caracteres máximos del historial que se añade a los prompts
const MAX_HISTORY_CHARS: usize = 4_000;
/// Caracteres del último error que se guardan
const MAX_FAILURE_CHARS: usize = 1_500;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectState {
    #[serde(default)]
    pub runs: Vec<ProjectRun>,
}

/// Una ejecución de /project sobre la carpeta.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectRun {
    pub date: String,
    /// Lo que pidió el usuario, con sus aclaraciones
    pub request: String,
    #[serde(default)]
    pub tasks: Vec<Handoff>,
    /// Resultado de la verificación en una línea ("verificado en 1 ciclo", "no pasó"...)
    #[serde(default)]
    pub verification: String,
    #[serde(default)]
    pub last_failure: Option<String>,
}

/// ¿La ruta (relativa al proyecto) está dentro de la carpeta del programa?
pub fn is_state_path(path: &str) -> bool {
    Path::new(path.trim()).components().any(|c| c.as_os_str() == STATE_DIR)
}

fn state_dir(project: &Path) -> PathBuf {
    project.join(STATE_DIR)
}

/// Estado guardado del proyecto. Si no hay o no se puede leer, uno vacío.
pub fn load(project: &Path) -> ProjectState {
    std::fs::read_to_string(state_dir(project).join(STATE_FILE)).ok()
        .and_then(|json| serde_json::from_str(&json).ok())
        .unwrap_or_default()
}

/// Añade una ejecución y guarda el estado (JSON para el programa y Markdown para leerlo).
pub fn append_run(project: &Path, mut run: ProjectRun) -> Result<PathBuf> {
    run.last_failure = run.last_failure.map(|f| tail(&f, MAX_FAILURE_CHARS));
    let mut state = load(project);
    state.runs.push(run);
    if state.runs.len() > MAX_RUNS {
        let extra = state.runs.len() - MAX_RUNS;
        state.runs.drain(..extra);
    }
    let dir = state_dir(project);
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(STATE_FILE), serde_json::to_string_pretty(&state)?)?;
    let markdown = dir.join(STATE_MARKDOWN);
    std::fs::write(&markdown, state.markdown())?;
    Ok(markdown)
}

impl ProjectState {
    /// Historial compacto para los prompts: las ejecuciones más recientes que quepan en el límite,
    /// en orden cronológico. None si no hay ninguna.
    pub fn history(&self) -> Option<String> {
        let mut blocks: Vec<String> = Vec::new();
        let mut total = 0;
        for (i, run) in self.runs.iter().enumerate().rev() {
            let latest = i + 1 == self.runs.len();
            let block = run.summary(latest);
            if total + block.len() > MAX_HISTORY_CHARS && !blocks.is_empty() {
                break;
            }
            total += block.len();
            blocks.push(block);
        }
        if blocks.is_empty() {
            return None;
        }
        blocks.reverse();
        Some(blocks.join("\n"))
    }

    fn markdown(&self) -> String {
        let mut text = String::from("# Estado del proyecto\n\nLo escribe ov-client al terminar cada /project. \
            Se usa para continuar el proyecto; no lo edites a mano.\n");
        for run in &self.runs {
            text.push_str(&format!("\n## {} · {}\n\n", run.date, first_line(&run.request)));
            text.push_str(&format!("**Petición:**\n\n{}\n\n", run.request.trim()));
            for task in &run.tasks {
                text.push_str(&format!("### {} {}\n\n", if task.completed { "✅" } else { "❌" }, task.agent));
                text.push_str(&format!("- **Tarea:** {}\n", task.task.trim()));
                if let Some(error) = &task.error {
                    text.push_str(&format!("- **Error:** {}\n", error.trim()));
                }
                if !task.done.is_empty() {
                    text.push_str(&format!("- **Hecho:** {}\n", task.done.trim()));
                }
                if !task.files.is_empty() {
                    text.push_str(&format!("- **Archivos:** {}\n", task.files.join(", ")));
                }
                for (label, items) in [("Decisiones", &task.decisions), ("Pendiente", &task.pending)] {
                    if !items.is_empty() {
                        text.push_str(&format!("- **{}:**\n", label));
                        for item in items {
                            text.push_str(&format!("  - {}\n", item));
                        }
                    }
                }
                text.push('\n');
            }
            if !run.verification.is_empty() {
                text.push_str(&format!("**Verificación:** {}\n\n", run.verification));
            }
            if let Some(failure) = &run.last_failure {
                text.push_str(&format!("**Último error:**\n\n```\n{}\n```\n", failure.trim()));
            }
        }
        text
    }
}

impl ProjectRun {
    /// Resumen de una ejecución para los prompts. De la más reciente se incluye también lo
    /// pendiente y el último error; de las anteriores, solo lo esencial.
    fn summary(&self, latest: bool) -> String {
        let mut text = format!("- {} · Petición: {}\n", self.date, truncate(&self.request, 300));
        for task in &self.tasks {
            text.push_str(&format!("  {} {}: {}", if task.completed { "✅" } else { "❌" }, task.agent, truncate(&task.task, 160)));
            if !task.files.is_empty() {
                text.push_str(&format!(" → {}", task.files.join(", ")));
            }
            text.push('\n');
            for decision in task.decisions.iter().take(4) {
                text.push_str(&format!("     · decisión: {}\n", truncate(decision, 160)));
            }
            if latest {
                for pending in task.pending.iter().take(4) {
                    text.push_str(&format!("     · pendiente: {}\n", truncate(pending, 160)));
                }
            }
        }
        if !self.verification.is_empty() {
            text.push_str(&format!("  Verificación: {}\n", self.verification));
        }
        if latest {
            if let Some(failure) = &self.last_failure {
                text.push_str(&format!("  Último error:\n{}\n", tail(failure, 600)));
            }
        }
        text
    }
}

fn first_line(text: &str) -> String {
    truncate(text.lines().next().unwrap_or(""), 80)
}

fn truncate(text: &str, max: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max {
        text.to_string()
    } else {
        format!("{}…", text.chars().take(max).collect::<String>())
    }
}

/// Últimos `max` caracteres (los errores importan por el final).
fn tail(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        text.to_string()
    } else {
        format!("…{}", text.chars().skip(count - max).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn handoff(agent: &str, completed: bool, files: &[&str], pending: &[&str]) -> Handoff {
        Handoff {
            agent: agent.into(),
            task: format!("tarea de {}", agent),
            completed,
            error: (!completed).then(|| "no terminó".to_string()),
            done: "hecho".into(),
            files: files.iter().map(|f| f.to_string()).collect(),
            decisions: vec!["color #E67E22".into()],
            pending: pending.iter().map(|p| p.to_string()).collect(),
        }
    }

    fn run(request: &str, tasks: Vec<Handoff>) -> ProjectRun {
        ProjectRun { date: "2026-10-01 18:00".into(), request: request.into(), tasks, verification: "no pasó".into(),
            last_failure: Some("Error: falta carta_textos.txt".into()) }
    }

    fn temp_project(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("estado_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn saves_and_loads_runs_with_markdown() {
        let dir = temp_project("guardar");
        assert!(load(&dir).history().is_none());
        let markdown = append_run(&dir, run("Web de un restaurante", vec![
            handoff("Diseño", true, &["diseno/logo.svg"], &[]),
            handoff("Textos", false, &[], &["escribir la carta"]),
        ])).unwrap();
        let state = load(&dir);
        assert_eq!(state.runs.len(), 1);
        assert_eq!(state.runs[0].tasks[0].files, vec!["diseno/logo.svg"]);
        let md = std::fs::read_to_string(markdown).unwrap();
        assert!(md.contains("### ✅ Diseño") && md.contains("**Archivos:** diseno/logo.svg") && md.contains("falta carta_textos.txt"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn history_shows_pending_and_failure_only_for_the_latest_run() {
        let state = ProjectState { runs: vec![
            run("Primera petición", vec![handoff("Textos", true, &["a.txt"], &["pendiente viejo"])]),
            run("Segunda petición", vec![handoff("Código", true, &["index.html"], &["pendiente nuevo"])]),
        ] };
        let history = state.history().unwrap();
        assert!(history.find("Primera").unwrap() < history.find("Segunda").unwrap(), "orden cronológico");
        assert!(history.contains("Código: tarea de Código → index.html"));
        assert!(history.contains("decisión: color #E67E22"));
        assert!(history.contains("pendiente nuevo") && !history.contains("pendiente viejo"));
        assert_eq!(history.matches("Último error").count(), 1);
    }

    #[test]
    fn keeps_recent_runs_within_limits() {
        let dir = temp_project("limite");
        for i in 0..(MAX_RUNS + 3) {
            append_run(&dir, run(&format!("petición {}", i), vec![])).unwrap();
        }
        let state = load(&dir);
        assert_eq!(state.runs.len(), MAX_RUNS);
        assert_eq!(state.runs[0].request, "petición 3");
        // Un historial enorme se recorta por las ejecuciones más antiguas
        let long = ProjectState { runs: (0..20).map(|i| run(&format!("{} {}", i, "x".repeat(900)), vec![])).collect() };
        let history = long.history().unwrap();
        assert!(history.len() <= MAX_HISTORY_CHARS + 2_000);
        assert!(history.contains("19 x") && !history.contains("- 2026-10-01 18:00 · Petición: 0 x"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recognizes_state_paths() {
        assert!(is_state_path(".ov-client/estado.json"));
        assert!(is_state_path("./sub/.ov-client/x"));
        assert!(!is_state_path("src/ov-client.rs"));
        assert!(!is_state_path("index.html"));
    }
}

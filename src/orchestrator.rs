use anyhow::{bail, Context, Result};
use colored::*;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::agent::{Agent, AgentsConfig};
use crate::ollama::{AgentMessage, OllamaClient};
use crate::tools::{Approver, Workspace};

const MAX_TASKS: usize = 8;
const MAX_SUMMARY_CHARS: usize = 800;
/// Al continuar un proyecto, el planificador ve el inicio de cada archivo hasta este total
const MAX_PREVIEW_CHARS_PER_FILE: usize = 600;
const MAX_OVERVIEW_CHARS: usize = 12_000;

const PLANNER_PROMPT: &str = "Eres el director de un equipo de agentes de IA que trabajan en un proyecto de software.
Tu trabajo es dividir el proyecto del usuario en tareas concretas y asignar cada una al agente adecuado.

Reglas:
- Para un proyecto nuevo, crea entre 2 y 6 tareas. Para cambios en un proyecto existente, crea solo las necesarias (puede ser una).
- Asigna cada tarea a un único agente de la lista, según su especialidad.
- Cada tarea debe entenderse por sí sola: indica qué hacer y qué archivos crear, con rutas relativas (p. ej. textos/inicio.md, diseno/logo.svg, index.html).
- Ordena las tareas para que lo que otras necesitan se haga antes: normalmente textos y diseño van antes que el código que los usa.
- Cuando una tarea dependa de otra, indica en qué archivos encontrará ese trabajo previo y cómo usarlo
  (p. ej. 'muestra el logo con <img src=assets/logo.svg>', 'usa las clases y variables de assets/styles.css').
- En un proyecto de código nuevo que use un lenguaje con archivo de proyecto o un framework (Rust, React, Vue, Node, Go...), \
la primera tarea de código crea la estructura mínima escribiendo sus archivos: Cargo.toml y src/main.rs; o package.json con \
dependencias y scripts build y test, index.html y el punto de entrada (p. ej. src/main.jsx); o go.mod. Nunca con generadores \
interactivos (create-react-app, npm create, cargo new).
- Mantén el proyecto pequeño y realizable; no añadas tareas que el usuario no pidió. Una aplicación de línea de comandos, \
un script o una biblioteca no necesitan logotipo, estilos ni textos de marketing: no crees tareas de diseño ni de textos para \
ellos salvo que el usuario las pida.
- Si el usuario pide tests, inclúyelos en la tarea de código que implementa la lógica (la lógica y sus tests en la misma tarea).
- Escribe los nombres de archivo exactamente como los exige la herramienta (p. ej. Cargo.toml, con C mayúscula).
- 'carpeta' es un nombre corto para la carpeta del proyecto, en minúsculas y con guiones (p. ej. landing-recetas).
- Escribe las tareas en español.";

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PlannedTask {
    #[serde(rename = "agente")]
    pub agent: String,
    #[serde(rename = "tarea")]
    pub task: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub folder: String,
    pub tasks: Vec<PlannedTask>,
    /// Archivos que ya había en la carpeta si se continúa un proyecto (vacío si es nuevo)
    pub existing_files: Vec<String>,
}

/// Estado de un proyecto existente: sus archivos y un extracto de cada uno para el planificador.
pub struct ProjectSnapshot {
    pub folder: String,
    pub files: Vec<String>,
    overview: String,
}

/// Lee los archivos de la carpeta de un proyecto existente.
pub fn snapshot(folder: &str, workspace: &Workspace) -> Result<ProjectSnapshot> {
    let (files, _) = workspace.files(".")?;
    if files.is_empty() {
        bail!("La carpeta '{}' está vacía", folder);
    }
    let mut overview = String::new();
    for file in &files {
        if overview.chars().count() >= MAX_OVERVIEW_CHARS {
            overview.push_str(&format!("\n### {}\n(contenido omitido)\n", file));
            continue;
        }
        let preview = match std::fs::read_to_string(workspace.root().join(file)) {
            Ok(text) if text.chars().count() > MAX_PREVIEW_CHARS_PER_FILE => {
                format!("{}\n... [continúa]", text.chars().take(MAX_PREVIEW_CHARS_PER_FILE).collect::<String>())
            }
            Ok(text) => text,
            Err(_) => "(archivo binario)".to_string(),
        };
        overview.push_str(&format!("\n### {}\n{}\n", file, preview));
    }
    Ok(ProjectSnapshot { folder: folder.to_string(), files, overview })
}

/// "carpeta: cambios" → Some((carpeta, cambios)) si lo anterior a ':' es una sola palabra.
/// Así una descripción de proyecto nuevo que contenga ':' no se confunde con una carpeta.
pub fn split_folder_prefix(input: &str) -> Option<(&str, &str)> {
    let (folder, changes) = input.split_once(':')?;
    let folder = folder.trim().trim_end_matches('/');
    let changes = changes.trim();
    if folder.is_empty() || folder.contains(char::is_whitespace) || changes.is_empty() {
        return None;
    }
    Some((folder, changes))
}

#[derive(Deserialize)]
struct RawPlan {
    #[serde(rename = "carpeta", default)]
    folder: String,
    #[serde(rename = "tareas")]
    tasks: Vec<PlannedTask>,
}

pub struct TaskOutcome {
    pub agent_name: String,
    pub task: String,
    pub result: Result<String>,
}

/// Esquema JSON que obliga al modelo a devolver un plan con agentes existentes.
fn plan_schema(agents: &[Agent]) -> Value {
    let ids: Vec<&str> = agents.iter().map(|a| a.id.as_str()).collect();
    json!({
        "type": "object",
        "properties": {
            "carpeta": { "type": "string" },
            "tareas": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "agente": { "type": "string", "enum": ids },
                        "tarea": { "type": "string" },
                    },
                    "required": ["agente", "tarea"],
                },
            },
        },
        "required": ["carpeta", "tareas"],
    })
}

fn parse_plan(text: &str, agents: &[Agent]) -> Result<Plan> {
    let raw: RawPlan = serde_json::from_str(text.trim())
        .with_context(|| format!("El plan no es un JSON válido: {}", text.chars().take(200).collect::<String>()))?;
    let tasks: Vec<PlannedTask> = raw.tasks.into_iter().filter(|t| !t.task.trim().is_empty()).collect();
    if tasks.is_empty() {
        bail!("El plan no contiene tareas");
    }
    if tasks.len() > MAX_TASKS {
        bail!("El plan tiene {} tareas; el máximo es {}. Describe un proyecto más acotado.", tasks.len(), MAX_TASKS);
    }
    if let Some(t) = tasks.iter().find(|t| !agents.iter().any(|a| a.id == t.agent)) {
        bail!("El plan asigna una tarea a un agente que no existe: '{}'", t.agent);
    }
    let folder = slugify(&raw.folder);
    Ok(Plan { folder: if folder.is_empty() { "proyecto".to_string() } else { folder }, tasks, existing_files: Vec::new() })
}

/// Convierte un texto en un nombre de carpeta seguro: minúsculas, sin acentos, con guiones.
pub(crate) fn slugify(text: &str) -> String {
    let mut slug = String::new();
    for c in text.to_lowercase().chars() {
        let c = match c {
            'á' | 'à' | 'â' | 'ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ñ' => 'n',
            'ç' => 'c',
            c => c,
        };
        if c.is_ascii_alphanumeric() {
            slug.push(c);
        } else if !slug.ends_with('-') && !slug.is_empty() {
            slug.push('-');
        }
    }
    slug.trim_end_matches('-').chars().take(50).collect::<String>().trim_end_matches('-').to_string()
}

/// Pide al modelo del orquestador que divida el proyecto en tareas para los agentes.
/// `existing`: si se continúa un proyecto, su estado actual; el plan usará su carpeta.
pub async fn plan(
    client: &OllamaClient,
    config: &AgentsConfig,
    model: &str,
    think: Option<bool>,
    description: &str,
    existing: Option<&ProjectSnapshot>,
) -> Result<Plan> {
    // Los agentes de verificación (pruebas y corrección) actúan al final, no reciben tareas
    let agents: Vec<Agent> = config.agents.iter().filter(|a| !config.verification.is_verification_agent(&a.id)).cloned().collect();
    let team: String = agents.iter()
        .map(|a| format!("- {}: {}. {}", a.id, a.name, a.description))
        .collect::<Vec<_>>()
        .join("\n");
    let team = if config.verification.enabled {
        format!("{}\n\nAl terminar, el sistema verificará automáticamente el proyecto (instalación, compilación y tests) \
                 y corregirá los fallos: no crees tareas solo para probar.", team)
    } else {
        team
    };
    let messages = vec![
        AgentMessage::new("system", PLANNER_PROMPT),
        AgentMessage::new("user", match existing {
            None => format!("Agentes disponibles:\n{}\n\nProyecto:\n{}", team, description),
            Some(project) => format!(
                "Agentes disponibles:\n{}\n\nEl proyecto YA EXISTE en la carpeta '{}'. Archivos actuales (inicio de cada uno):\n{}\n\n\
                 Cambios que pide el usuario:\n{}\n\n\
                 Crea solo las tareas necesarias para estos cambios. Si un solo agente puede hacer todo el cambio, \
                 crea UNA única tarea. No crees archivos nuevos si basta con modificar los existentes. \
                 En cada tarea indica qué archivos existentes debe leer y modificar, con las rutas tal como aparecen arriba.",
                team, project.folder, project.overview, description
            ),
        }),
    ];
    let schema = plan_schema(&agents);
    let reply = client.chat_once(model, &messages, &[], think, Some(&schema)).await?;
    let mut plan = parse_plan(&reply.content, &agents)?;
    if let Some(project) = existing {
        plan.folder = project.folder.clone();
        plan.existing_files = project.files.clone();
    }
    Ok(plan)
}

pub fn print_plan(plan: &Plan, agents: &[Agent]) {
    let title = if plan.existing_files.is_empty() { "PLAN DEL PROYECTO" } else { "PLAN DE CAMBIOS" };
    println!("\n{}", format!("=== {} (carpeta: workspace/{}) ===", title, plan.folder).bright_yellow());
    for (i, task) in plan.tasks.iter().enumerate() {
        let name = agents.iter().find(|a| a.id == task.agent).map_or(task.agent.as_str(), |a| a.name.as_str());
        println!("{} {}", format!("{}. [{}]", i + 1, name).bright_cyan(), task.task);
    }
    println!();
}

/// Mensaje para un agente: el proyecto completo, el plan, lo que ya hizo el equipo y su tarea.
fn task_briefing(description: &str, plan: &Plan, index: usize, done: &[TaskOutcome], agents: &[Agent]) -> String {
    // Solo se muestra la tarea propia: con el plan completo a la vista, los modelos pequeños
    // tienden a hacer también el trabajo de los demás agentes.
    let mut briefing = if plan.existing_files.is_empty() {
        format!(
            "Formas parte de un equipo que desarrolla este proyecto (esto es solo contexto, no tu tarea):\n{}\n\n",
            description
        )
    } else {
        format!(
            "Formas parte de un equipo que está modificando un proyecto existente. Cambios pedidos \
             (esto es solo contexto, no tu tarea):\n{}\n\nArchivos que ya tenía el proyecto:\n{}\n\n\
             Antes de empezar, lee con read_file los archivos que tu tarea deba modificar o usar, \
             y modifícalos conservando lo que no haya que cambiar, en lugar de recrearlos desde cero.\n\n",
            description,
            plan.existing_files.join("\n")
        )
    };
    if !done.is_empty() {
        let previous: Vec<String> = done.iter()
            .map(|o| match &o.result {
                Ok(summary) => format!("- {}: {}", o.agent_name, summary.chars().take(MAX_SUMMARY_CHARS).collect::<String>()),
                Err(e) => format!("- {}: NO se completó ({})", o.agent_name, e),
            })
            .collect();
        briefing.push_str(&format!(
            "Trabajo ya realizado por el equipo:\n{}\n\n\
             Antes de empezar, lee con read_file los archivos de ese trabajo que tu tarea deba usar \
             e intégralos tal como están, sin recrearlos.\n\n",
            previous.join("\n")
        ));
    }
    let later: Vec<&str> = plan.tasks[index + 1..].iter()
        .map(|t| agents.iter().find(|a| a.id == t.agent).map_or(t.agent.as_str(), |a| a.name.as_str()))
        .collect();
    if !later.is_empty() {
        briefing.push_str(&format!(
            "Después de ti trabajarán: {}. No hagas su parte.\n\n",
            later.join(", ")
        ));
    }
    briefing.push_str(&format!(
        "TU TAREA (haz solo esto y crea únicamente los archivos que pide):\n{}",
        plan.tasks[index].task
    ));
    briefing
}

/// Ejecuta las tareas del plan en orden, cada una con su agente, dentro de la carpeta del proyecto.
pub async fn run_plan(
    client: &OllamaClient,
    config: &AgentsConfig,
    default_model: &str,
    workspace: &Workspace,
    description: &str,
    plan: &Plan,
    approver: &mut dyn Approver,
    log_file: Option<&std::path::Path>,
) -> Vec<TaskOutcome> {
    let mut outcomes: Vec<TaskOutcome> = Vec::new();
    for (i, task) in plan.tasks.iter().enumerate() {
        let agent = config.agents.iter().find(|a| a.id == task.agent).expect("plan validado");
        let model = agent.model.as_deref().unwrap_or(default_model);
        println!("\n{}", format!("▶ Tarea {}/{} — {} ({})", i + 1, plan.tasks.len(), agent.name, model).bright_green().bold());
        println!("{}", task.task.bright_white());

        let briefing = task_briefing(description, plan, i, &outcomes, &config.agents);
        let result = agent.run(client, model, workspace, &briefing, config.vision.as_ref(), approver, log_file).await;
        match &result {
            Ok(summary) => println!("{} {}", "✅".bright_green(), summary.trim()),
            Err(e) => println!("{} {:#}", "❌ La tarea falló:".bright_red(), e),
        }
        let failed = result.is_err();
        outcomes.push(TaskOutcome { agent_name: agent.name.clone(), task: task.task.clone(), result });

        if failed && i + 1 < plan.tasks.len() && !approver.approve("La tarea anterior falló. ¿Continuar con las siguientes?") {
            break;
        }
    }
    outcomes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agents() -> Vec<Agent> {
        ["codigo", "textos"].iter().map(|id| Agent {
            id: id.to_string(),
            name: id.to_string(),
            description: String::new(),
            model: None,
            think: None,
            tools: vec![],
            prompt: "p".into(),
        }).collect()
    }

    #[test]
    fn parses_valid_plan() {
        let plan = parse_plan(r#"{"carpeta": "Landing Recetas!", "tareas": [
            {"agente": "textos", "tarea": "Escribe textos/inicio.md"},
            {"agente": "codigo", "tarea": "Crea index.html"}]}"#, &agents()).unwrap();
        assert_eq!(plan.folder, "landing-recetas");
        assert_eq!(plan.tasks.len(), 2);
        assert_eq!(plan.tasks[0].agent, "textos");
    }

    #[test]
    fn rejects_unknown_agents_and_empty_plans() {
        assert!(parse_plan(r#"{"carpeta": "x", "tareas": [{"agente": "musica", "tarea": "t"}]}"#, &agents()).is_err());
        assert!(parse_plan(r#"{"carpeta": "x", "tareas": []}"#, &agents()).is_err());
        assert!(parse_plan("no es json", &agents()).is_err());
    }

    #[test]
    fn splits_folder_prefix_only_for_single_words() {
        assert_eq!(split_folder_prefix("sazon-app: cambia el eslogan"), Some(("sazon-app", "cambia el eslogan")));
        assert_eq!(split_folder_prefix(" sazon-app/ :  añade un pie "), Some(("sazon-app", "añade un pie")));
        assert_eq!(split_folder_prefix("Una web de recetas: con logo y textos"), None);
        assert_eq!(split_folder_prefix("Una web de recetas con logo"), None);
        assert_eq!(split_folder_prefix("sazon-app:"), None);
    }

    #[test]
    fn snapshot_lists_files_with_previews() {
        let dir = std::env::temp_dir().join(format!("orch_snapshot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ws = Workspace::new(&dir).unwrap();
        std::fs::create_dir_all(ws.root().join("textos")).unwrap();
        std::fs::write(ws.root().join("index.html"), "<h1>Hola</h1>").unwrap();
        std::fs::write(ws.root().join("textos/largo.md"), "x".repeat(2000)).unwrap();
        let project = snapshot("demo", &ws).unwrap();
        assert_eq!(project.files, vec!["index.html", "textos/largo.md"]);
        assert!(project.overview.contains("### index.html\n<h1>Hola</h1>"));
        assert!(project.overview.contains("[continúa]"));
        assert!(project.overview.chars().count() < 1000);

        let empty = Workspace::new(dir.join("vacio")).unwrap();
        assert!(snapshot("vacio", &empty).is_err());
    }

    #[test]
    fn briefing_for_existing_project_asks_to_modify_files() {
        let mut plan = parse_plan(r#"{"carpeta": "x", "tareas": [{"agente": "codigo", "tarea": "Añade un pie a index.html"}]}"#, &agents()).unwrap();
        plan.existing_files = vec!["index.html".into(), "css/styles.css".into()];
        let briefing = task_briefing("Añadir un pie de página", &plan, 0, &[], &agents());
        assert!(briefing.contains("proyecto existente"));
        assert!(briefing.contains("index.html\ncss/styles.css"));
        assert!(briefing.contains("read_file"));
        assert!(briefing.ends_with("Añade un pie a index.html"));
    }

    #[test]
    fn slugify_makes_safe_folder_names() {
        assert_eq!(slugify("App de Recetas: Sazón"), "app-de-recetas-sazon");
        assert_eq!(slugify("../../etc"), "etc");
        assert_eq!(slugify("¡¡!!"), "");
    }

    #[test]
    fn briefing_includes_previous_work_only_after_first_task() {
        let plan = parse_plan(r#"{"carpeta": "x", "tareas": [
            {"agente": "textos", "tarea": "Escribe textos/inicio.md"},
            {"agente": "codigo", "tarea": "Crea index.html usando textos/inicio.md"}]}"#, &agents()).unwrap();

        let first = task_briefing("Una landing", &plan, 0, &[], &agents());
        assert!(!first.contains("read_file"));
        assert!(!first.contains("index.html"), "no debe mostrar las tareas de otros agentes");
        assert!(first.contains("Después de ti trabajarán: codigo"));

        let done = vec![TaskOutcome { agent_name: "textos".into(), task: plan.tasks[0].task.clone(), result: Ok("Creé textos/inicio.md".into()) }];
        let second = task_briefing("Una landing", &plan, 1, &done, &agents());
        assert!(second.contains("Creé textos/inicio.md"));
        assert!(second.contains("read_file"));
        assert!(!second.contains("Después de ti"));
        assert!(second.ends_with("Crea index.html usando textos/inicio.md"));
    }
}

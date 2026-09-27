use anyhow::{bail, Context, Result};
use colored::*;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::agent::{Agent, AgentsConfig};
use crate::ollama::{AgentMessage, OllamaClient};
use crate::tools::{Approver, Workspace};

const MAX_TASKS: usize = 8;
const MAX_SUMMARY_CHARS: usize = 800;

const PLANNER_PROMPT: &str = "Eres el director de un equipo de agentes de IA que trabajan en un proyecto de software.
Tu trabajo es dividir el proyecto del usuario en tareas concretas y asignar cada una al agente adecuado.

Reglas:
- Crea entre 2 y 6 tareas. Asigna cada tarea a un único agente de la lista, según su especialidad.
- Cada tarea debe entenderse por sí sola: indica qué hacer y qué archivos crear, con rutas relativas (p. ej. textos/inicio.md, diseno/logo.svg, index.html).
- Ordena las tareas para que lo que otras necesitan se haga antes: normalmente textos y diseño van antes que el código que los usa.
- Cuando una tarea dependa de otra, indica en qué archivos encontrará ese trabajo previo y cómo usarlo
  (p. ej. 'muestra el logo con <img src=assets/logo.svg>', 'usa las clases y variables de assets/styles.css').
- Mantén el proyecto pequeño y realizable; no añadas tareas que el usuario no pidió.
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
    Ok(Plan { folder: if folder.is_empty() { "proyecto".to_string() } else { folder }, tasks })
}

/// Convierte un texto en un nombre de carpeta seguro: minúsculas, sin acentos, con guiones.
fn slugify(text: &str) -> String {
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
pub async fn plan(client: &OllamaClient, config: &AgentsConfig, model: &str, think: Option<bool>, description: &str) -> Result<Plan> {
    let team: String = config.agents.iter()
        .map(|a| format!("- {}: {}. {}", a.id, a.name, a.description))
        .collect::<Vec<_>>()
        .join("\n");
    let messages = vec![
        AgentMessage::new("system", PLANNER_PROMPT),
        AgentMessage::new("user", format!("Agentes disponibles:\n{}\n\nProyecto:\n{}", team, description)),
    ];
    let schema = plan_schema(&config.agents);
    let reply = client.chat_once(model, &messages, &[], think, Some(&schema)).await?;
    parse_plan(&reply.content, &config.agents)
}

pub fn print_plan(plan: &Plan, agents: &[Agent]) {
    println!("\n{}", format!("=== PLAN DEL PROYECTO (carpeta: workspace/{}) ===", plan.folder).bright_yellow());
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
    let mut briefing = format!(
        "Formas parte de un equipo que desarrolla este proyecto (esto es solo contexto, no tu tarea):\n{}\n\n",
        description
    );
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
) -> Vec<TaskOutcome> {
    let mut outcomes: Vec<TaskOutcome> = Vec::new();
    for (i, task) in plan.tasks.iter().enumerate() {
        let agent = config.agents.iter().find(|a| a.id == task.agent).expect("plan validado");
        let model = agent.model.as_deref().unwrap_or(default_model);
        println!("\n{}", format!("▶ Tarea {}/{} — {} ({})", i + 1, plan.tasks.len(), agent.name, model).bright_green().bold());
        println!("{}", task.task.bright_white());

        let briefing = task_briefing(description, plan, i, &outcomes, &config.agents);
        let result = agent.run(client, model, workspace, &briefing, config.vision.as_ref(), approver).await;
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

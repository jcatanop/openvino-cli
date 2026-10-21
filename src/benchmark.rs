use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use colored::*;
use serde_json::Value;
use std::collections::HashSet;
use std::future::Future;
use std::time::{Duration, Instant};

use crate::agent::{parse_text_tool_calls, AgentsConfig};
use crate::ollama::{AgentMessage, ChatStats, ModelInfo, OllamaClient};
use crate::orchestrator;
use crate::tools;
use crate::vision;

const TEST_TIMEOUT: Duration = Duration::from_secs(300);
/// Pruebas de un mismo modelo que se piden a la vez. Son independientes, y el servidor (ov-serve con
/// --parallel, u Ollama con OLLAMA_NUM_PARALLEL) las genera juntas; si no puede, las pone en cola.
const PARALLEL_TESTS: usize = 4;
/// Con varias pruebas a la vez cada una puede esperar a las demás: se le da más margen
const PARALLEL_TEST_TIMEOUT: Duration = Duration::from_secs(TEST_TIMEOUT.as_secs() * 2);
/// Pide unos 80 tokens: basta para medir la velocidad de generación sin alargar la carga
const SPEED_PROMPT: &str = "Escribe los números del 1 al 40 en cifras, separados por comas. No escribas nada más.";
/// Un modelo que ocupa más de esta fracción de la RAM total no se evalúa
const MAX_RAM_FRACTION: f64 = 0.85;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Skill {
    Tools,
    Code,
    Text,
    Design,
    Planning,
    Vision,
}

impl Skill {
    pub const ALL: [Skill; 6] = [Skill::Tools, Skill::Code, Skill::Text, Skill::Design, Skill::Planning, Skill::Vision];

    pub fn label(self) -> &'static str {
        match self {
            Skill::Tools => "Herramientas",
            Skill::Code => "Código",
            Skill::Text => "Textos",
            Skill::Design => "Diseño",
            Skill::Planning => "Planificación",
            Skill::Vision => "Visión",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TestResult {
    pub skill: Skill,
    /// None: la prueba no se pudo realizar (p. ej. el modelo no tiene visión o falta python3)
    pub passed: Option<bool>,
    pub seconds: f64,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct ModelReport {
    pub model: ModelInfo,
    /// Valor de `think` usado en las pruebas y que se guardará en agents.toml
    pub think: Option<bool>,
    pub load_seconds: f64,
    pub tokens_per_second: Option<f64>,
    pub results: Vec<TestResult>,
}

impl ModelReport {
    pub fn passed(&self, skill: Skill) -> Option<bool> {
        self.results.iter().find(|r| r.skill == skill).and_then(|r| r.passed)
    }
}

/// Modelos que no se evaluarán y por qué (en la nube o demasiado grandes para la RAM).
pub fn skip_reason(model: &ModelInfo, total_ram_bytes: Option<u64>) -> Option<String> {
    if model.is_remote {
        return Some("modelo en la nube".to_string());
    }
    if let Some(ram) = total_ram_bytes {
        if model.size_bytes as f64 > ram as f64 * MAX_RAM_FRACTION {
            return Some(format!(
                "ocupa {:.1} GB y el equipo tiene {:.1} GB de RAM",
                model.size_bytes as f64 / 1e9, ram as f64 / 1e9
            ));
        }
    }
    None
}

pub fn total_ram_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// Ejecuta todas las pruebas sobre un modelo y lo descarga de memoria al terminar.
/// La primera petición carga el modelo y mide su velocidad, sola, para que los modelos se comparen
/// en igualdad. Después las pruebas se piden a la vez y cada una se muestra al terminar.
pub async fn evaluate_model(client: &OllamaClient, model: &ModelInfo, config: &AgentsConfig) -> ModelReport {
    // Sin razonamiento previo los modelos "thinking" son mucho más rápidos en CPU
    let think = model.has("thinking").then_some(false);
    let name = model.name.as_str();

    println!("{}", format!("   Cargando {} en memoria...", name).bright_black());
    let started = Instant::now();
    let (load_seconds, tokens_per_second) = match chat(client, name, SPEED_PROMPT, &[], think).await {
        Ok((_, stats)) => (stats.load_duration as f64 / 1e9, tokens_per_second(&stats)),
        Err(_) => (started.elapsed().as_secs_f64(), None),
    };

    let mut results: Vec<TestResult> = futures_util::stream::iter(Skill::ALL)
        .map(|skill| run_test(client, model, think, config, skill))
        .buffer_unordered(PARALLEL_TESTS)
        .inspect(print_result)
        .collect()
        .await;
    results.sort_by_key(|r| Skill::ALL.iter().position(|s| *s == r.skill));

    client.unload_model(name).await;
    ModelReport { model: model.clone(), think, load_seconds, tokens_per_second, results }
}

fn tokens_per_second(stats: &ChatStats) -> Option<f64> {
    (stats.eval_duration > 0 && stats.eval_count > 0).then(|| stats.eval_count as f64 / (stats.eval_duration as f64 / 1e9))
}

async fn run_test(client: &OllamaClient, model: &ModelInfo, think: Option<bool>, config: &AgentsConfig, skill: Skill) -> TestResult {
    let name = model.name.as_str();
    let started = Instant::now();
    let outcome = match skill {
        Skill::Tools => timed(test_tools(client, name, think)).await
            .map(|grade| explain_tools_failure(grade, model)),
        Skill::Code => timed(test_code(client, name, think)).await,
        Skill::Text => timed(test_text(client, name, think)).await,
        Skill::Design => timed(test_design(client, name, think)).await,
        Skill::Planning => timed(test_planning(client, name, think, config)).await,
        Skill::Vision => {
            // Sin la lista de capacidades (Ollama antiguo) se intenta igualmente
            if !model.capabilities.is_empty() && !model.has("vision") {
                Ok((None, "el modelo no admite imágenes".to_string()))
            } else {
                timed(test_vision(client, name, think)).await
            }
        }
    };
    let (passed, detail) = outcome.unwrap_or_else(|e| (Some(false), format!("{:#}", e)));
    TestResult { skill, passed, seconds: started.elapsed().as_secs_f64(), detail }
}

fn print_result(result: &TestResult) {
    let icon = match result.passed {
        Some(true) => "✅",
        Some(false) => "❌",
        None => "➖",
    };
    let line = format!("   {} {:<14} {:>4.0} s  {}", icon, result.skill.label(), result.seconds, result.detail);
    match result.passed {
        Some(true) => println!("{}", line.bright_green()),
        Some(false) => println!("{}", line.bright_red()),
        None => println!("{}", line.bright_black()),
    }
}

async fn timed<T>(future: impl Future<Output = Result<T>>) -> Result<T> {
    tokio::time::timeout(PARALLEL_TEST_TIMEOUT, future)
        .await
        .map_err(|_| anyhow::anyhow!("tiempo agotado ({} s)", PARALLEL_TEST_TIMEOUT.as_secs()))?
}

async fn chat(client: &OllamaClient, model: &str, prompt: &str, tools: &[Value], think: Option<bool>) -> Result<(AgentMessage, ChatStats)> {
    let messages = [AgentMessage::new("user", prompt)];
    client.chat_with_stats(model, &messages, tools, think, None).await
}

type Grade = (Option<bool>, String);

async fn test_tools(client: &OllamaClient, model: &str, think: Option<bool>) -> Result<Grade> {
    let tools = tools::definitions_for(&["write_file".to_string()]);
    let (reply, _) = chat(client, model,
        "Guarda el texto 'hola mundo' en el archivo prueba/saludo.txt usando la herramienta write_file.",
        &tools, think).await?;
    Ok(grade_tool_call(&reply))
}

fn grade_tool_call(reply: &AgentMessage) -> Grade {
    let (calls, format) = if reply.tool_calls.is_empty() {
        (parse_text_tool_calls(&reply.content), "JSON en el texto")
    } else {
        (reply.tool_calls.clone(), "formato nativo")
    };
    let correct = calls.iter().any(|c| {
        let args = &c.function.arguments;
        c.function.name == "write_file"
            && args.get("path").and_then(|p| p.as_str()).is_some_and(|p| p.ends_with("saludo.txt"))
            && args.get("content").and_then(|t| t.as_str()).is_some_and(|t| t.to_lowercase().contains("hola mundo"))
    });
    match (correct, calls.is_empty()) {
        (true, _) => (Some(true), format!("llamada correcta ({})", format)),
        (false, true) => (Some(false), "no llamó a la herramienta".to_string()),
        (false, false) => (Some(false), "llamó a la herramienta con argumentos incorrectos".to_string()),
    }
}

/// Si el modelo no llamó a la herramienta y el servidor no le declara la capacidad "tools",
/// lo más probable es que el servidor no le haya pasado las herramientas: se indica en el detalle.
fn explain_tools_failure(grade: Grade, model: &ModelInfo) -> Grade {
    match grade {
        (Some(false), detail) if !model.capabilities.is_empty() && !model.has("tools") =>
            (Some(false), format!("{} (el servidor no declara la capacidad 'tools' para este modelo)", detail)),
        other => other,
    }
}

const CODE_TESTS: &str = r#"
assert es_palindromo("Anita lava la tina")
assert es_palindromo("oso")
assert not es_palindromo("hola")
assert es_palindromo("Somos o no somos")
print("OK")
"#;

async fn test_code(client: &OllamaClient, model: &str, think: Option<bool>) -> Result<Grade> {
    if tokio::process::Command::new("python3").arg("--version").output().await.is_err() {
        return Ok((None, "python3 no está instalado".to_string()));
    }
    let (reply, _) = chat(client, model,
        "Escribe una función de Python llamada es_palindromo(texto) que devuelva True si el texto es un palíndromo \
         ignorando mayúsculas y espacios, y False si no lo es. Responde SOLO con el código, sin explicaciones.",
        &[], think).await?;

    let file = std::env::temp_dir().join(format!("ollama-cli-bench-{}.py", std::process::id()));
    std::fs::write(&file, format!("{}\n{}", extract_code(&reply.content), CODE_TESTS))?;
    let output = tokio::time::timeout(
        Duration::from_secs(15),
        tokio::process::Command::new("python3").arg(&file).kill_on_drop(true).output(),
    ).await;
    let _ = std::fs::remove_file(&file);
    let output = output.map_err(|_| anyhow::anyhow!("el código no terminó en 15 s"))??;
    if output.status.success() && String::from_utf8_lossy(&output.stdout).contains("OK") {
        Ok((Some(true), "el código pasa los 4 tests".to_string()))
    } else {
        let error = String::from_utf8_lossy(&output.stderr);
        let last = error.lines().last().unwrap_or("falló").to_string();
        Ok((Some(false), format!("el código no pasa los tests: {}", last)))
    }
}

/// Extrae el código de un bloque ```...``` o devuelve el texto completo.
fn extract_code(text: &str) -> String {
    if let Some(start) = text.find("```") {
        let after = &text[start + 3..];
        let body = after.split_once('\n').map_or("", |(_, rest)| rest);
        if let Some(end) = body.find("```") {
            return body[..end].to_string();
        }
    }
    text.to_string()
}

async fn test_text(client: &OllamaClient, model: &str, think: Option<bool>) -> Result<Grade> {
    let (reply, _) = chat(client, model,
        "Escribe exactamente 3 viñetas, cada una en una línea que empiece por '- ', con beneficios de cocinar en casa. \
         Cada viñeta debe tener como máximo 15 palabras. No escribas nada más.",
        &[], think).await?;
    Ok(grade_text(&reply.content))
}

fn grade_text(text: &str) -> Grade {
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let bullets: Vec<&str> = lines.iter().copied()
        .filter(|l| l.starts_with("- ") || l.starts_with("* ") || l.starts_with("• "))
        .collect();
    let spanish = looks_spanish(text);

    if bullets.len() != 3 {
        return (Some(false), format!("escribió {} viñetas en lugar de 3", bullets.len()));
    }
    if lines.len() != bullets.len() {
        return (Some(false), "añadió texto además de las viñetas".to_string());
    }
    if bullets.iter().any(|b| b.split_whitespace().count() > 20) {
        return (Some(false), "alguna viñeta supera el límite de palabras".to_string());
    }
    if !spanish {
        return (Some(false), "no respondió en español".to_string());
    }
    (Some(true), "siguió todas las instrucciones".to_string())
}

/// Compara palabras típicas del español (o con tildes y eñes) con palabras típicas del inglés.
/// Tres viñetas cortas pueden tener muy pocas palabras funcionales ("- Reduce costos alimenticios."),
/// así que no se exige un mínimo fijo: basta con que predomine el español.
fn looks_spanish(text: &str) -> bool {
    const SPANISH: [&str; 24] = ["de", "la", "el", "en", "y", "que", "los", "las", "tu", "tus", "para", "con",
        "más", "sin", "del", "al", "un", "una", "por", "sobre", "a", "se", "es", "lo"];
    const ENGLISH: [&str; 20] = ["the", "and", "of", "to", "your", "you", "for", "with", "in", "is", "a", "on",
        "it", "more", "less", "at", "an", "are", "from", "by"];
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()).collect();
    let spanish = words.iter()
        .filter(|w| SPANISH.contains(w) || w.contains(|c| "áéíóúñ".contains(c)))
        .count();
    let english = words.iter().filter(|w| ENGLISH.contains(w)).count();
    spanish > english
}

async fn test_design(client: &OllamaClient, model: &str, think: Option<bool>) -> Result<Grade> {
    let (reply, _) = chat(client, model,
        // Los mismos requisitos que las instrucciones del agente de diseño (viewBox y colores en hexadecimal):
        // la prueba califica lo que se pide, no requisitos que el modelo no conoce
        "Crea un logotipo SVG de 200x200 con un círculo de color #E67E22 y el texto 'Sazón' centrado. \
         El SVG debe tener viewBox y escribir los colores en hexadecimal, sin variables CSS. \
         Responde SOLO con el código SVG.",
        &[], think).await?;
    Ok(grade_svg(&reply.content))
}

fn grade_svg(text: &str) -> Grade {
    let (Some(start), Some(end)) = (text.find("<svg"), text.rfind("</svg>")) else {
        return (Some(false), "no generó un SVG".to_string());
    };
    let svg = &text[start..end + "</svg>".len()];
    let document = match roxmltree::Document::parse(svg) {
        Ok(d) => d,
        Err(e) => return (Some(false), format!("SVG inválido: {}", e)),
    };
    let root = document.root_element();
    let mut problems = Vec::new();
    if root.attribute("viewBox").is_none() {
        problems.push("sin viewBox");
    }
    if !svg.to_lowercase().contains("#e67e22") {
        problems.push("sin el color pedido");
    }
    if !root.descendants().any(|n| n.text().is_some_and(|t| t.contains("Sazón"))) {
        problems.push("sin el texto 'Sazón'");
    }
    if svg.contains("var(--") {
        problems.push("usa variables CSS");
    }
    if problems.is_empty() {
        (Some(true), "SVG válido con color, texto y viewBox".to_string())
    } else {
        (Some(false), problems.join(", "))
    }
}

async fn test_planning(client: &OllamaClient, model: &str, think: Option<bool>, config: &AgentsConfig) -> Result<Grade> {
    // Análisis fijo: se mide solo la planificación, sin preguntas ni investigación
    let analysis = orchestrator::Analysis::of_kind("web", "HTML");
    let plan = orchestrator::plan(client, config, model, think,
        "Una página web con la carta de un restaurante: un logo, los textos de los platos y el index.html", &analysis, None).await?;
    let agents: HashSet<&str> = plan.tasks.iter().map(|t| t.agent.as_str()).collect();
    if plan.tasks.len() >= 2 && agents.len() >= 2 {
        Ok((Some(true), format!("plan válido: {} tareas para {} agentes", plan.tasks.len(), agents.len())))
    } else {
        Ok((Some(false), format!("plan demasiado simple: {} tareas, {} agentes", plan.tasks.len(), agents.len())))
    }
}

const VISION_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><rect x="20" y="20" width="160" height="160" fill="#E00000"/><text x="100" y="128" font-size="80" text-anchor="middle" fill="#FFFFFF" font-family="sans-serif">42</text></svg>"##;

async fn test_vision(client: &OllamaClient, model: &str, think: Option<bool>) -> Result<Grade> {
    use base64::Engine;
    let svg = std::env::temp_dir().join(format!("ollama-cli-bench-{}.svg", std::process::id()));
    std::fs::write(&svg, VISION_SVG)?;
    let png = vision::render_to_png(&svg).await;
    let _ = std::fs::remove_file(&svg);
    let png = match png {
        Ok(png) => png,
        Err(e) => return Ok((None, format!("no se pudo generar la imagen de prueba: {:#}", e))),
    };
    let image = base64::engine::general_purpose::STANDARD.encode(std::fs::read(png.path())?);
    let messages = [AgentMessage {
        images: vec![image],
        ..AgentMessage::new("user", "¿Qué número aparece en la imagen y de qué color es el cuadrado? Responde en pocas palabras, en español.")
    }];
    let (reply, _) = client.chat_with_stats(model, &messages, &[], think, None).await?;
    Ok(grade_vision(&reply.content))
}

fn grade_vision(answer: &str) -> Grade {
    let answer_lower = answer.to_lowercase();
    match (answer.contains("42"), answer_lower.contains("roj")) {
        (true, true) => (Some(true), "identificó el número y el color".to_string()),
        (false, _) => (Some(false), "no leyó el número 42".to_string()),
        (true, false) => (Some(false), "no identificó el color rojo".to_string()),
    }
}

/// Qué se asigna en agents.toml.
#[derive(Debug, Clone, PartialEq)]
pub enum RoleKey {
    Orchestrator,
    Vision,
    Agent(String),
}

#[derive(Debug, Clone)]
pub struct Role {
    pub key: RoleKey,
    pub label: String,
    pub current_model: Option<String>,
    /// Pruebas que el modelo debe superar para este rol
    pub required: Vec<Skill>,
}

/// Roles a asignar según la configuración actual: el orquestador, cada agente y el revisor visual.
pub fn roles(config: &AgentsConfig) -> Vec<Role> {
    let mut roles = vec![Role {
        key: RoleKey::Orchestrator,
        label: "Orquestador (planifica /project)".to_string(),
        current_model: config.orchestrator.model.clone(),
        required: vec![Skill::Planning],
    }];
    for agent in &config.agents {
        let main_skill = match agent.id.as_str() {
            "codigo" | "datos" => Skill::Code,
            "diseno" => Skill::Design,
            _ => Skill::Text,
        };
        roles.push(Role {
            key: RoleKey::Agent(agent.id.clone()),
            label: format!("{} ({})", agent.name, agent.id),
            current_model: agent.model.clone(),
            required: vec![Skill::Tools, main_skill],
        });
    }
    roles.push(Role {
        key: RoleKey::Vision,
        label: "Revisor visual (review_visual)".to_string(),
        current_model: config.vision.as_ref().and_then(|v| v.model.clone()),
        required: vec![Skill::Vision],
    });
    roles
}

/// Modelos ordenados para un rol: primero los que superan todas sus pruebas, y entre ellos
/// los más rápidos. Devuelve también cuántos de los primeros son aptos.
pub fn rank_for_role<'a>(role: &Role, reports: &'a [ModelReport]) -> (Vec<&'a ModelReport>, usize) {
    let fit = |r: &ModelReport| role.required.iter().all(|s| r.passed(*s) == Some(true));
    let score = |r: &ModelReport| role.required.iter().filter(|s| r.passed(**s) == Some(true)).count();
    let mut ranked: Vec<&ModelReport> = reports.iter().collect();
    ranked.sort_by(|a, b| {
        fit(b).cmp(&fit(a))
            .then(score(b).cmp(&score(a)))
            .then(b.tokens_per_second.unwrap_or(0.0).total_cmp(&a.tokens_per_second.unwrap_or(0.0)))
    });
    let fit_count = ranked.iter().filter(|r| fit(r)).count();
    (ranked, fit_count)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Assignment {
    pub key: RoleKey,
    pub model: String,
    pub think: Option<bool>,
}

/// Actualiza `model` y `think` de cada rol en el contenido de agents.toml, conservando
/// comentarios, instrucciones y el resto del formato.
pub fn apply_assignments(content: &str, assignments: &[Assignment]) -> Result<String> {
    let mut doc: toml_edit::DocumentMut = content.parse().context("agents.toml no es TOML válido")?;
    for assignment in assignments {
        let table: &mut toml_edit::Table = match &assignment.key {
            RoleKey::Orchestrator | RoleKey::Vision => {
                let name = if assignment.key == RoleKey::Orchestrator { "orchestrator" } else { "vision" };
                if doc.get(name).is_none() {
                    doc[name] = toml_edit::table();
                }
                doc[name].as_table_mut().with_context(|| format!("[{}] no es una tabla", name))?
            }
            RoleKey::Agent(id) => {
                let agents = doc.get_mut("agent").and_then(|a| a.as_array_of_tables_mut())
                    .context("no hay [[agent]] en agents.toml")?;
                match agents.iter_mut().find(|t| t.get("id").and_then(|v| v.as_str()) == Some(id.as_str())) {
                    Some(table) => table,
                    None => bail!("no existe el agente '{}'", id),
                }
            }
        };
        table["model"] = toml_edit::value(assignment.model.as_str());
        match assignment.think {
            Some(think) => table["think"] = toml_edit::value(think),
            None => {
                table.remove("think");
            }
        }
    }
    Ok(doc.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ollama::{FunctionCall, ToolCall};
    use serde_json::json;

    fn report(name: &str, tokens_per_second: f64, passed: &[Skill]) -> ModelReport {
        ModelReport {
            model: ModelInfo { name: name.into(), parameter_size: None, size_bytes: 0, is_remote: false, capabilities: vec![] },
            think: None,
            load_seconds: 0.0,
            tokens_per_second: Some(tokens_per_second),
            results: Skill::ALL.iter().map(|s| TestResult {
                skill: *s, passed: Some(passed.contains(s)), seconds: 0.0, detail: String::new(),
            }).collect(),
        }
    }

    #[test]
    fn explains_tool_failures_when_server_lacks_tools_capability() {
        let mut model = report("m", 1.0, &[]).model;
        let failed = (Some(false), "no llamó a la herramienta".to_string());
        // Sin lista de capacidades no se puede saber: el detalle queda igual
        assert_eq!(explain_tools_failure(failed.clone(), &model).1, "no llamó a la herramienta");
        model.capabilities = vec!["completion".into()];
        assert!(explain_tools_failure(failed.clone(), &model).1.contains("no declara la capacidad 'tools'"));
        model.capabilities.push("tools".into());
        assert_eq!(explain_tools_failure(failed, &model).1, "no llamó a la herramienta");
        let passed = (Some(true), "llamada correcta".to_string());
        assert_eq!(explain_tools_failure(passed.clone(), &ModelInfo { capabilities: vec!["completion".into()], ..report("m", 1.0, &[]).model }), passed);
    }

    #[test]
    fn grades_tool_calls() {
        let call = |path: &str| AgentMessage {
            tool_calls: vec![ToolCall { function: FunctionCall {
                name: "write_file".into(),
                arguments: json!({ "path": path, "content": "Hola mundo" }),
            } }],
            ..AgentMessage::new("assistant", "")
        };
        assert_eq!(grade_tool_call(&call("prueba/saludo.txt")).0, Some(true));
        assert_eq!(grade_tool_call(&call("otro.txt")).0, Some(false));
        let text = AgentMessage::new("assistant", r#"{"name": "write_file", "arguments": {"path": "prueba/saludo.txt", "content": "hola mundo"}}"#);
        assert!(grade_tool_call(&text).1.contains("JSON en el texto"));
        assert_eq!(grade_tool_call(&AgentMessage::new("assistant", "Listo")).0, Some(false));
    }

    #[test]
    fn extracts_code_blocks() {
        assert_eq!(extract_code("Aquí está:\n```python\ndef f():\n    pass\n```\nFin"), "def f():\n    pass\n");
        assert_eq!(extract_code("def f(): pass"), "def f(): pass");
    }

    #[test]
    fn grades_text_instructions() {
        assert_eq!(grade_text("- Comes más sano y con menos sal\n- Ahorras dinero cada semana\n- Disfrutas en familia de la cocina").0, Some(true));
        assert_eq!(grade_text("- Uno de la casa\n- Dos en el día").0, Some(false));
        assert_eq!(grade_text("Claro:\n- Comes más sano\n- Ahorras dinero con tu familia\n- Disfrutas de la cocina").0, Some(false));
        assert_eq!(grade_text("- You eat healthier\n- You save money\n- You enjoy cooking").0, Some(false));
        // Respuestas reales de gemma4 y qwen2.5-coder: viñetas cortas en español con pocas palabras funcionales
        assert_eq!(grade_text("- Control total sobre ingredientes y métodos.\n- Ahorras dinero comparado a comer fuera.\n- Promueve hábitos saludables y alimentación fresca.").0, Some(true));
        assert_eq!(grade_text("- Reduce costos alimenticios.\n- Mejora la calidad nutricional.\n- Aprende nuevas recetas.").0, Some(true));
        assert_eq!(grade_text("- Saves money on food.\n- Healthier meals with fresh ingredients.\n- Fun activity for the family.").0, Some(false));
    }

    #[test]
    fn grades_svg() {
        let good = r##"```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><circle cx="100" cy="100" r="80" fill="#E67E22"/><text x="100" y="105">Sazón</text></svg>
```"##;
        assert_eq!(grade_svg(good).0, Some(true));
        assert_eq!(grade_svg("<svg><circle fill='#E67E22'/></svg>").1, "sin viewBox, sin el texto 'Sazón'");
        assert!(grade_svg("<svg viewBox='0 0 1 1'><text>Sazón</svg>").1.starts_with("SVG inválido"));
        assert_eq!(grade_svg("No puedo hacerlo").0, Some(false));
    }

    #[test]
    fn grades_vision_answers() {
        assert_eq!(grade_vision("El número es 42 y el cuadrado es rojo.").0, Some(true));
        assert_eq!(grade_vision("Número 42, cuadrado azul").0, Some(false));
    }

    #[test]
    fn skips_cloud_and_oversized_models() {
        let mut model = ModelInfo { name: "m".into(), parameter_size: None, size_bytes: 24_000_000_000, is_remote: false, capabilities: vec![] };
        assert!(skip_reason(&model, Some(24_000_000_000)).is_some());
        assert!(skip_reason(&model, Some(64_000_000_000)).is_none());
        model.is_remote = true;
        assert_eq!(skip_reason(&model, None).unwrap(), "modelo en la nube");
    }

    #[test]
    fn ranks_fit_models_first_then_fastest() {
        let role = Role { key: RoleKey::Agent("codigo".into()), label: String::new(), current_model: None, required: vec![Skill::Tools, Skill::Code] };
        let reports = vec![
            report("rapido-sin-herramientas", 50.0, &[Skill::Code]),
            report("lento-apto", 5.0, &[Skill::Tools, Skill::Code]),
            report("rapido-apto", 20.0, &[Skill::Tools, Skill::Code]),
        ];
        let (ranked, fit) = rank_for_role(&role, &reports);
        let names: Vec<_> = ranked.iter().map(|r| r.model.name.as_str()).collect();
        assert_eq!(names, vec!["rapido-apto", "lento-apto", "rapido-sin-herramientas"]);
        assert_eq!(fit, 2);
    }

    #[test]
    fn updates_agents_file_preserving_comments() {
        let content = "# Mi comentario\n[orchestrator]\nmodel = \"viejo\"\nthink = false\n\n[[agent]]\nid = \"codigo\"\nname = \"C\"\nmodel = \"viejo\"\ntools = []\nprompt = \"p\"\n";
        let updated = apply_assignments(content, &[
            Assignment { key: RoleKey::Orchestrator, model: "nuevo".into(), think: None },
            Assignment { key: RoleKey::Agent("codigo".into()), model: "nuevo-codigo".into(), think: Some(false) },
            Assignment { key: RoleKey::Vision, model: "vista".into(), think: Some(false) },
        ]).unwrap();
        assert!(updated.starts_with("# Mi comentario"));
        let config = crate::agent::parse_config(&updated).unwrap();
        assert_eq!(config.orchestrator.model.as_deref(), Some("nuevo"));
        assert_eq!(config.orchestrator.think, None);
        assert_eq!(config.agents[0].model.as_deref(), Some("nuevo-codigo"));
        assert_eq!(config.agents[0].think, Some(false));
        assert_eq!(config.vision.unwrap().model.as_deref(), Some("vista"));
        assert!(apply_assignments(content, &[Assignment { key: RoleKey::Agent("nadie".into()), model: "x".into(), think: None }]).is_err());
    }
}

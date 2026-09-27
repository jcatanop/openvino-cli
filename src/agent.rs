use anyhow::Result;
use colored::*;
use serde_json::Value;
use std::io::{self, Write};

use crate::ollama::{AgentMessage, FunctionCall, OllamaClient, ToolCall};
use crate::tools::{self, Approver, Workspace};

const MAX_STEPS: usize = 25;

pub const CODE_AGENT_PROMPT: &str = "Eres un agente de programación que trabaja dentro de un workspace local.
Dispones de herramientas para listar, leer y escribir archivos y para ejecutar comandos de shell.

Reglas:
- Usa SIEMPRE las herramientas para actuar: crea o modifica archivos con write_file en lugar de mostrar el código en tu respuesta.
- Antes de modificar un archivo existente, léelo con read_file. write_file reemplaza el archivo completo.
- Todas las rutas son relativas a la raíz del workspace.
- Cuando sea posible, verifica tu trabajo con run_command (compilar, ejecutar tests o el programa).
- Si una herramienta devuelve un error, corrige el problema y vuelve a intentarlo.
- Si un comando falla con código 127 (comando no encontrado), prueba una alternativa (p. ej. python3 en lugar de python) antes de rendirte.
- Cuando termines, responde sin llamar herramientas con un resumen breve de lo que hiciste, en español.";

pub struct Agent {
    pub name: String,
    pub model: String,
    pub system_prompt: String,
}

impl Agent {
    pub fn code(model: &str) -> Self {
        Self {
            name: "Agente de código".to_string(),
            model: model.to_string(),
            system_prompt: CODE_AGENT_PROMPT.to_string(),
        }
    }

    /// Ejecuta una tarea: el modelo pide herramientas, se ejecutan y se le devuelven los
    /// resultados, hasta que responda sin pedir herramientas. Devuelve su respuesta final.
    pub async fn run(
        &self,
        client: &OllamaClient,
        workspace: &Workspace,
        task: &str,
        approver: &mut dyn Approver,
    ) -> Result<String> {
        let tool_definitions = tools::definitions();
        let mut messages = vec![
            AgentMessage::new("system", &self.system_prompt),
            AgentMessage::new("user", task),
        ];

        for step in 1..=MAX_STEPS {
            println!("{}", format!("⏳ [{}] paso {}: {} está pensando...", self.name, step, self.model).bright_black());
            let mut reply = client.chat_with_tools(&self.model, &messages, &tool_definitions).await?;

            if reply.tool_calls.is_empty() {
                reply.tool_calls = parse_text_tool_calls(&reply.content);
            }
            if reply.tool_calls.is_empty() {
                return Ok(reply.content);
            }
            if !reply.content.trim().is_empty() && !looks_like_json(&reply.content) {
                println!("{}", reply.content.trim().bright_blue());
            }

            let calls = reply.tool_calls.clone();
            messages.push(reply);
            for call in calls {
                let FunctionCall { name, arguments } = call.function;
                println!("{}", format!("🔧 {}({})", name, summarize_args(&arguments)).bright_cyan());
                let output = workspace.execute(&name, &arguments, approver).await;
                let first_line = output.lines().next().unwrap_or("");
                println!("{}", format!("   ↳ {}", first_line.chars().take(120).collect::<String>()).bright_black());
                messages.push(AgentMessage::tool_result(&name, output));
            }
        }

        anyhow::bail!("El agente no terminó tras {} pasos. Prueba a dividir la tarea en partes más pequeñas.", MAX_STEPS)
    }
}

/// Algunos modelos (p. ej. qwen2.5-coder) escriben la llamada a la herramienta como JSON
/// en el texto en lugar de usar `tool_calls`. Reconoce ese formato, con o sin ```json o <tool_call>.
fn parse_text_tool_calls(content: &str) -> Vec<ToolCall> {
    let mut text = content.trim();
    for (start, end) in [("```json", "```"), ("```", "```"), ("<tool_call>", "</tool_call>")] {
        if let Some(inner) = text.strip_prefix(start).and_then(|t| t.strip_suffix(end)) {
            text = inner.trim();
        }
    }
    // Puede haber varios objetos JSON seguidos (uno por línea) o un arreglo de llamadas
    let Ok(values) = serde_json::Deserializer::from_str(text).into_iter::<Value>().collect::<Result<Vec<_>, _>>() else {
        return Vec::new();
    };
    values.into_iter()
        .flat_map(|v| match v {
            Value::Array(items) => items,
            other => vec![other],
        })
        .filter_map(|v| {
            let name = v.get("name")?.as_str()?.to_string();
            if !tools::is_known_tool(&name) {
                return None;
            }
            let arguments = match v.get("arguments").cloned().unwrap_or(Value::Null) {
                Value::String(s) => serde_json::from_str(&s).ok()?,
                other => other,
            };
            Some(ToolCall { function: FunctionCall { name, arguments } })
        })
        .collect()
}

fn looks_like_json(text: &str) -> bool {
    let t = text.trim();
    t.starts_with('{') || t.starts_with('[') || t.starts_with("```")
}

/// Muestra los argumentos de forma compacta: el contenido de archivos se resume en líneas.
fn summarize_args(args: &Value) -> String {
    let Some(obj) = args.as_object() else { return String::new() };
    obj.iter()
        .map(|(key, value)| match (key.as_str(), value.as_str()) {
            ("content", Some(s)) => format!("content: <{} líneas>", s.lines().count()),
            (_, Some(s)) => format!("{}: {}", key, s.chars().take(80).collect::<String>()),
            _ => format!("{}: {}", key, value),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Pide confirmación en la terminal. Con "t" se aprueban todas las acciones restantes de la tarea.
pub struct ConsoleApprover {
    approve_all: bool,
}

impl ConsoleApprover {
    pub fn new() -> Self {
        Self { approve_all: false }
    }
}

impl Approver for ConsoleApprover {
    fn approve(&mut self, description: &str) -> bool {
        println!("{}", format!("⚠️  {}", description).bright_yellow());
        if self.approve_all {
            println!("{}", "   ✓ aprobado automáticamente".bright_black());
            return true;
        }
        loop {
            print!("{}", "   ¿Permitir? [s]í / [n]o / [t]odo lo que queda de esta tarea: ".bright_green());
            let _ = io::stdout().flush();
            let mut answer = String::new();
            if io::stdin().read_line(&mut answer).is_err() {
                return false;
            }
            match answer.trim().to_lowercase().as_str() {
                "s" | "si" | "sí" | "y" => return true,
                "n" | "no" => return false,
                "t" | "todo" => {
                    self.approve_all = true;
                    return true;
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_tool_call_written_as_text() {
        let calls = parse_text_tool_calls("{\n  \"name\": \"list_files\",\n  \"arguments\": {\n    \"path\": \"src\"\n  }\n}");
        assert_eq!(calls, vec![ToolCall { function: FunctionCall { name: "list_files".into(), arguments: json!({ "path": "src" }) } }]);
    }

    #[test]
    fn parses_fenced_and_string_arguments() {
        let calls = parse_text_tool_calls("```json\n{\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"a.rs\\\"}\"}\n```");
        assert_eq!(calls[0].function.arguments, json!({ "path": "a.rs" }));
    }

    #[test]
    fn parses_several_calls_one_per_line() {
        let text = "{\"name\": \"write_file\", \"arguments\": {\"path\": \"suma.py\", \"content\": \"print(5)\"}}  \n{\"name\": \"run_command\", \"arguments\": {\"command\": \"python3 suma.py\"}}";
        let names: Vec<_> = parse_text_tool_calls(text).into_iter().map(|c| c.function.name).collect();
        assert_eq!(names, vec!["write_file", "run_command"]);
    }

    #[test]
    fn ignores_plain_text_and_unknown_tools() {
        assert!(parse_text_tool_calls("He terminado: creé main.rs").is_empty());
        assert!(parse_text_tool_calls("{\"name\": \"borrar_todo\", \"arguments\": {}}").is_empty());
    }
}

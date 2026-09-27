use reqwest::Client;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub stream: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct StreamResponse {
    pub message: Option<Message>,
}

/// Mensaje de una conversación con herramientas (tool calling).
/// Se mantiene separado de `Message` para no alterar el formato de las conversaciones guardadas.
#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct AgentMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// En los mensajes con rol "tool": nombre de la herramienta cuyo resultado se devuelve
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Imágenes en base64 para los modelos con visión
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

impl AgentMessage {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self { role: role.to_string(), content: content.into(), ..Default::default() }
    }

    pub fn tool_result(tool_name: &str, content: impl Into<String>) -> Self {
        Self { tool_name: Some(tool_name.to_string()), ..Self::new("tool", content) }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct ToolCall {
    pub function: FunctionCall,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct ToolChatResponse {
    message: AgentMessage,
    #[serde(flatten)]
    stats: ChatStats,
}

/// Métricas que Ollama devuelve con cada respuesta (duraciones en nanosegundos).
#[derive(Debug, Clone, Copy, Default, Deserialize)]
pub struct ChatStats {
    #[serde(default)]
    pub load_duration: u64,
    #[serde(default)]
    pub eval_count: u64,
    #[serde(default)]
    pub eval_duration: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub name: String,
    pub parameter_size: Option<String>,
    pub size_bytes: u64,
    /// El modelo se ejecuta en un servidor remoto (p. ej. modelos `:cloud` de ollama.com)
    pub is_remote: bool,
    /// Capacidades que informa Ollama: completion, tools, vision, thinking... (vacío en versiones antiguas)
    pub capabilities: Vec<String>,
}

impl ModelInfo {
    pub fn has(&self, capability: &str) -> bool {
        self.capabilities.iter().any(|c| c == capability)
    }
}

/// Extrae los modelos de chat de la respuesta de /api/tags, ordenados por nombre.
/// Las versiones antiguas de Ollama no envían `capabilities`; en ese caso se incluye el modelo.
fn parse_chat_models(json: &serde_json::Value) -> Vec<ModelInfo> {
    let mut models: Vec<ModelInfo> = json.get("models")
        .and_then(|m| m.as_array())
        .map(|models| models.iter()
            .filter(|m| match m.get("capabilities").and_then(|c| c.as_array()) {
                Some(caps) => caps.iter().any(|c| c.as_str() == Some("completion")),
                None => true,
            })
            .filter_map(|m| Some(ModelInfo {
                name: m.get("name")?.as_str()?.to_string(),
                parameter_size: m.pointer("/details/parameter_size").and_then(|p| p.as_str()).map(String::from),
                size_bytes: m.get("size").and_then(|s| s.as_u64()).unwrap_or(0),
                is_remote: m.get("remote_host").is_some(),
                capabilities: m.get("capabilities").and_then(|c| c.as_array())
                    .map(|caps| caps.iter().filter_map(|c| c.as_str().map(String::from)).collect())
                    .unwrap_or_default(),
            }))
            .collect())
        .unwrap_or_default();
    models.sort_by(|a, b| a.name.cmp(&b.name));
    models
}

pub struct OllamaClient {
    client: Client,
    api_url: String,
}

impl OllamaClient {
    pub fn new() -> Self {
        Self {
            client: Client::new(),
            api_url: "http://localhost:11434/api/chat".to_string(),
        }
    }

    pub async fn send_message(&self, request: &ChatRequest) -> Result<reqwest::Response, reqwest::Error> {
        self.client
            .post(&self.api_url)
            .json(request)
            .send()
            .await
    }

    /// Envía una conversación y devuelve la respuesta completa, sin streaming, para poder leer
    /// de una sola vez las llamadas a herramientas.
    /// - `think`: activa o desactiva el razonamiento previo en los modelos que lo soportan
    ///   (desactivarlo acelera mucho los modelos como gemma4). `None` usa el comportamiento del modelo.
    /// - `format`: esquema JSON que la respuesta debe cumplir (salida estructurada).
    pub async fn chat_once(
        &self,
        model: &str,
        messages: &[AgentMessage],
        tools: &[serde_json::Value],
        think: Option<bool>,
        format: Option<&serde_json::Value>,
    ) -> anyhow::Result<AgentMessage> {
        Ok(self.chat_with_stats(model, messages, tools, think, format).await?.0)
    }

    /// Igual que `chat_once`, pero también devuelve las métricas de tiempo de Ollama.
    pub async fn chat_with_stats(
        &self,
        model: &str,
        messages: &[AgentMessage],
        tools: &[serde_json::Value],
        think: Option<bool>,
        format: Option<&serde_json::Value>,
    ) -> anyhow::Result<(AgentMessage, ChatStats)> {
        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "stream": false,
        });
        if !tools.is_empty() {
            body["tools"] = serde_json::json!(tools);
        }
        if let Some(think) = think {
            body["think"] = serde_json::json!(think);
        }
        if let Some(format) = format {
            body["format"] = format.clone();
        }
        let response = self.client.post(&self.api_url).json(&body).send().await?;
        let status = response.status();
        let text = response.text().await?;
        if !status.is_success() {
            // Ollama explica el motivo en {"error": "..."}, p. ej. si el modelo no soporta herramientas
            let reason = serde_json::from_str::<serde_json::Value>(&text).ok()
                .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(String::from))
                .unwrap_or(text);
            anyhow::bail!("Ollama respondió {}: {}", status, reason);
        }
        let response = serde_json::from_str::<ToolChatResponse>(&text)?;
        Ok((response.message, response.stats))
    }

    /// Descarga el modelo de la memoria para liberar RAM antes de cargar otro.
    pub async fn unload_model(&self, model: &str) {
        let _ = self.client
            .post("http://localhost:11434/api/generate")
            .json(&serde_json::json!({ "model": model, "keep_alive": 0 }))
            .send()
            .await;
    }

    /// Modelos instalados en Ollama que sirven para chatear (se excluyen los de solo embeddings).
    pub async fn get_available_models(&self) -> Vec<ModelInfo> {
        match self.client.get("http://localhost:11434/api/tags").send().await {
            Ok(response) => {
                if let Ok(json) = response.json::<serde_json::Value>().await {
                    return parse_chat_models(&json);
                }
            }
            Err(_) => {}
        }
        Vec::new()
    }

    pub async fn verify_model(&self, model_name: &str) -> Result<bool, reqwest::Error> {
        let check_url = "http://localhost:11434/api/show";
        let response = self.client
            .post(check_url)
            .json(&serde_json::json!({ "name": model_name }))
            .send()
            .await?;
        
        Ok(response.status().is_success())
    }

    pub async fn check_connection(&self) -> Result<(), reqwest::Error> {
        self.client.get("http://localhost:11434").send().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excludes_embedding_only_models_and_sorts() {
        let json = serde_json::json!({ "models": [
            { "name": "qwen2.5-coder:7b", "size": 4683087561u64, "details": { "parameter_size": "7.6B" }, "capabilities": ["completion", "tools"] },
            { "name": "nomic-embed-text:latest", "size": 274302450u64, "capabilities": ["embedding"] },
            { "name": "gemma4:12b", "size": 7600000000u64, "capabilities": ["completion", "vision"] },
            { "name": "old-ollama-model", "size": 1u64 }
        ]});
        let names: Vec<String> = parse_chat_models(&json).into_iter().map(|m| m.name).collect();
        assert_eq!(names, vec!["gemma4:12b", "old-ollama-model", "qwen2.5-coder:7b"]);
    }
}

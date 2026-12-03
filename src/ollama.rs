use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

/// Una línea de la respuesta en streaming de Ollama.
#[derive(Debug, Deserialize)]
struct StreamChunk {
    message: Option<AgentMessage>,
    error: Option<String>,
}

/// Reconstruye la respuesta en streaming de Ollama. Guarda los bytes hasta tener líneas
/// completas: un fragmento de red puede cortar una línea JSON o un carácter UTF-8 (á, ñ...).
#[derive(Default)]
pub struct StreamAccumulator {
    buffer: Vec<u8>,
    pub reply: AgentMessage,
}

impl StreamAccumulator {
    /// Añade bytes recibidos y devuelve el texto nuevo que se puede mostrar.
    pub fn push(&mut self, bytes: &[u8]) -> anyhow::Result<String> {
        self.buffer.extend_from_slice(bytes);
        let mut text = String::new();
        while let Some(pos) = self.buffer.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.buffer.drain(..=pos).collect();
            text.push_str(&self.apply_line(&line)?);
        }
        Ok(text)
    }

    /// Procesa lo que quede sin salto de línea final y devuelve el mensaje completo.
    pub fn finish(mut self) -> anyhow::Result<(AgentMessage, String)> {
        let rest = std::mem::take(&mut self.buffer);
        let text = self.apply_line(&rest)?;
        Ok((self.reply, text))
    }

    fn apply_line(&mut self, line: &[u8]) -> anyhow::Result<String> {
        let line = String::from_utf8_lossy(line);
        let line = line.trim();
        if line.is_empty() {
            return Ok(String::new());
        }
        let chunk: StreamChunk = serde_json::from_str(line)?;
        if let Some(error) = chunk.error {
            anyhow::bail!("Ollama: {}", error);
        }
        let Some(message) = chunk.message else { return Ok(String::new()) };
        self.reply.role = message.role;
        self.reply.content.push_str(&message.content);
        self.reply.tool_calls.extend(message.tool_calls);
        Ok(message.content)
    }
}

/// Mensaje de error de Ollama ({"error": "..."}) o el cuerpo completo si no tiene ese formato.
fn error_reason(body: String) -> String {
    serde_json::from_str::<serde_json::Value>(&body).ok()
        .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(String::from))
        .unwrap_or(body)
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

/// Contexto (num_ctx) para agentes y planificación. Sin indicarlo, Ollama carga los modelos con
/// 4096 tokens: el prompt de un agente (reglas, herramientas, archivos leídos) no cabe, Ollama recorta
/// su principio (las instrucciones) y corta la respuesta al llenarse. Es fijo por modelo para que
/// Ollama no recargue el modelo ni pierda la caché del prompt entre pasos.
pub const AGENT_CONTEXT_TOKENS: u64 = 16_384;

/// Servidor con la API de Ollama (Ollama u ov-serve).
pub const SERVER_URL: &str = "http://localhost:11434";

pub struct OllamaClient {
    client: Client,
    api_url: String,
    /// Contexto máximo de cada modelo (de /api/show), para no pedir más del que admite
    context_limits: std::sync::Mutex<std::collections::HashMap<String, u64>>,
}

impl OllamaClient {
    pub fn new() -> Self {
        Self {
            client: Client::new(),
            api_url: "http://localhost:11434/api/chat".to_string(),
            context_limits: Default::default(),
        }
    }

    /// Contexto para las llamadas de agentes: AGENT_CONTEXT_TOKENS, sin superar el máximo del modelo.
    async fn agent_context(&self, model: &str) -> u64 {
        if let Some(limit) = self.context_limits.lock().ok().and_then(|m| m.get(model).copied()) {
            return limit;
        }
        let max = self.model_context_length(model).await.unwrap_or(AGENT_CONTEXT_TOKENS);
        let limit = max.min(AGENT_CONTEXT_TOKENS);
        if let Ok(mut limits) = self.context_limits.lock() {
            limits.insert(model.to_string(), limit);
        }
        limit
    }

    /// Contexto máximo con el que se entrenó el modelo (model_info.<arquitectura>.context_length).
    async fn model_context_length(&self, model: &str) -> Option<u64> {
        let response = self.client.post("http://localhost:11434/api/show")
            .json(&serde_json::json!({ "model": model })).send().await.ok()?;
        let info: serde_json::Value = response.json().await.ok()?;
        info.get("model_info")?.as_object()?.iter()
            .find(|(key, _)| key.ends_with(".context_length"))
            .and_then(|(_, value)| value.as_u64())
    }

    /// Envía una conversación en streaming. `on_text` recibe cada fragmento de texto a medida
    /// que llega; al final se devuelve el mensaje completo, con las llamadas a herramientas.
    pub async fn chat_stream(
        &self,
        model: &str,
        messages: &[AgentMessage],
        tools: &[serde_json::Value],
        think: Option<bool>,
        options: Option<&serde_json::Value>,
        mut on_text: impl FnMut(&str),
    ) -> anyhow::Result<AgentMessage> {
        let mut body = serde_json::json!({ "model": model, "messages": messages, "stream": true });
        if let Some(think) = think {
            body["think"] = serde_json::json!(think);
        }
        if !tools.is_empty() {
            body["tools"] = serde_json::json!(tools);
        }
        // Opciones de generación de Ollama, p. ej. {"temperature": 0}
        if let Some(options) = options {
            body["options"] = options.clone();
        }
        let response = self.client.post(&self.api_url).json(&body).send().await?;
        let status = response.status();
        if !status.is_success() {
            anyhow::bail!("El servidor respondió {}: {}", status, error_reason(response.text().await?));
        }
        let mut stream = response.bytes_stream();
        let mut accumulator = StreamAccumulator::default();
        while let Some(chunk) = stream.next().await {
            let text = accumulator.push(&chunk?)?;
            if !text.is_empty() {
                on_text(&text);
            }
        }
        let (reply, text) = accumulator.finish()?;
        if !text.is_empty() {
            on_text(&text);
        }
        Ok(reply)
    }

    /// Calcula los embeddings (vectores de significado) de varios textos con un modelo de embeddings.
    pub async fn embed(&self, model: &str, inputs: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        #[derive(Deserialize)]
        struct EmbedResponse {
            embeddings: Vec<Vec<f32>>,
        }
        let response = self.client
            .post("http://localhost:11434/api/embed")
            .json(&serde_json::json!({ "model": model, "input": inputs }))
            .send()
            .await?;
        let status = response.status();
        let text = response.text().await?;
        if !status.is_success() {
            anyhow::bail!("El servidor respondió {}: {}", status, error_reason(text));
        }
        let embeddings = serde_json::from_str::<EmbedResponse>(&text)?.embeddings;
        if embeddings.len() != inputs.len() {
            anyhow::bail!("Ollama devolvió {} vectores para {} textos", embeddings.len(), inputs.len());
        }
        Ok(embeddings)
    }

    /// Ollama rechaza las herramientas con este error si el modelo no las admite.
    pub fn is_tools_unsupported(error: &anyhow::Error) -> bool {
        error.to_string().contains("does not support tools")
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
        body["options"] = serde_json::json!({ "num_ctx": self.agent_context(model).await });
        let response = self.client.post(&self.api_url).json(&body).send().await?;
        let status = response.status();
        let text = response.text().await?;
        if !status.is_success() {
            // Ollama explica el motivo en {"error": "..."}, p. ej. si el modelo no soporta herramientas
            anyhow::bail!("El servidor respondió {}: {}", status, error_reason(text));
        }
        let response = serde_json::from_str::<ToolChatResponse>(&text)?;
        Ok((response.message, response.stats))
    }

    /// Descarga el modelo de la memoria para liberar RAM antes de cargar otro.
    /// Empieza a cargar el modelo en memoria sin esperar a que termine (petición vacía: el servidor
    /// solo lo carga, como en Ollama). Así la carga avanza mientras el usuario escribe. Si llega una
    /// pregunta antes de que acabe, el servidor la atiende al terminar esa misma carga, sin repetirla.
    pub fn preload_in_background(&self, model: &str) {
        let client = self.client.clone();
        let body = serde_json::json!({ "model": model });
        tokio::spawn(async move {
            let _ = client.post(format!("{}/api/generate", SERVER_URL)).json(&body).send().await;
        });
    }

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

    /// Modelos cargados en memoria ahora mismo (GET /api/ps, como `ollama ps`). Vacío si no responde.
    pub async fn loaded_models(&self) -> Vec<String> {
        let Ok(response) = self.client.get(format!("{}/api/ps", SERVER_URL)).send().await else { return Vec::new() };
        let Ok(json) = response.json::<serde_json::Value>().await else { return Vec::new() };
        json.get("models").and_then(|m| m.as_array())
            .map(|models| models.iter()
                .filter_map(|m| m.get("name").or_else(|| m.get("model")).and_then(|n| n.as_str()).map(String::from))
                .collect())
            .unwrap_or_default()
    }

    /// Versión que informa el servidor en GET /api/version (Ollama y ov-serve la exponen).
    pub async fn server_version(&self) -> Option<String> {
        let response = self.client.get(format!("{}/api/version", SERVER_URL)).send().await.ok()?;
        let json: serde_json::Value = response.json().await.ok()?;
        json.get("version")?.as_str().map(String::from)
    }

    pub async fn check_connection(&self) -> Result<(), reqwest::Error> {
        self.client.get(SERVER_URL).send().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_accumulator_handles_split_lines_and_characters() {
        let stream = "{\"message\":{\"role\":\"assistant\",\"content\":\"Canción \"}}\n{\"message\":{\"role\":\"assistant\",\"content\":\"española\"}}\n";
        let bytes = stream.as_bytes();
        // Cortar dentro de la "ó" (2 bytes en UTF-8) y en mitad de la segunda línea JSON
        let cut_in_char = stream.find('ó').unwrap() + 1;
        let cut_in_line = stream.rfind("espa").unwrap();
        let mut acc = StreamAccumulator::default();
        let mut shown = String::new();
        for part in [&bytes[..cut_in_char], &bytes[cut_in_char..cut_in_line], &bytes[cut_in_line..]] {
            shown.push_str(&acc.push(part).unwrap());
        }
        let (reply, rest) = acc.finish().unwrap();
        shown.push_str(&rest);
        assert_eq!(shown, "Canción española");
        assert_eq!(reply.content, "Canción española");
        assert_eq!(reply.role, "assistant");
    }

    #[test]
    fn stream_accumulator_collects_tool_calls_and_errors() {
        let mut acc = StreamAccumulator::default();
        acc.push(br#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"web_search","arguments":{"query":"tokio"}}}]}}"#).unwrap();
        let (reply, _) = acc.finish().unwrap();
        assert_eq!(reply.tool_calls[0].function.name, "web_search");

        let mut acc = StreamAccumulator::default();
        assert!(acc.push(b"{\"error\":\"model not found\"}\n").is_err());
    }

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

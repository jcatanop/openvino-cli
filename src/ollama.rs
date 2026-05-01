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

    pub async fn get_available_models(&self) -> Vec<String> {
        match self.client.get("http://localhost:11434/api/tags").send().await {
            Ok(response) => {
                if let Ok(json) = response.json::<serde_json::Value>().await {
                    if let Some(models) = json.get("models").and_then(|m| m.as_array()) {
                        return models.iter()
                            .filter_map(|m| m.get("name").and_then(|n| n.as_str()))
                            .map(|s| s.to_string())
                            .collect();
                    }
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

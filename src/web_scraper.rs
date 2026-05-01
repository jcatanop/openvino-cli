use anyhow::Result;
use reqwest::Client;
use regex::Regex;
use scraper::{Html, Selector};
use colored::*;

pub struct WebScraper {
    client: Client,
}

impl WebScraper {
    pub fn new() -> Self {
        Self {
            client: Client::builder()
                .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
                .build()
                .expect("Error creando cliente HTTP"),
        }
    }

    pub async fn fetch_url_text(&self, url: &str) -> Result<String> {
        println!("{}", format!("🌐 Accediendo a: {}", url).bright_cyan());
        
        let response = self.client.get(url).send().await?;
        
        if !response.status().is_success() {
            return Err(anyhow::anyhow!("Error HTTP: {}", response.status()));
        }
        
        let html_content = response.text().await?;
        let extracted_text = self.extract_clean_text_robust(&html_content);
        
        if extracted_text.is_empty() || extracted_text.len() < 100 {
            println!("{}", "⚠️ Extracción estándar limitada, usando método alternativo...".bright_yellow());
            let cleaned = self.extract_text_simple(&html_content);
            if cleaned.len() > extracted_text.len() {
                println!("{}", format!("✅ Método alternativo: {} caracteres", cleaned.len()).bright_green());
                return Ok(cleaned);
            }
        }
        
        if extracted_text.is_empty() {
            return Err(anyhow::anyhow!("No se pudo extraer texto de la página"));
        }
        
        println!("{}", format!("✅ Texto extraído: {} caracteres", extracted_text.len()).bright_green());
        Ok(extracted_text)
    }

    fn extract_clean_text_robust(&self, html: &str) -> String {
        let document = Html::parse_document(html);
        
        let content_selectors = [
            "article", "main", ".content", ".post-content", ".entry-content",
            ".markdown-body", ".prose", ".description", ".summary", ".body",
            "[role='main']", ".main-content", "#content", "#main",
            "p", "h1", "h2", "h3", "h4", "h5", "h6", "li",
            "div.text", "div.copy", "div[class*='content']",
        ];
        
        let mut extracted_parts = Vec::new();
        
        for selector_str in content_selectors.iter() {
            if let Ok(selector) = Selector::parse(selector_str) {
                for element in document.select(&selector) {
                    let text = element.text().collect::<Vec<_>>().join(" ").trim().to_string();
                    if !text.is_empty() && text.len() > 30 {
                        extracted_parts.push(text);
                    }
                }
            }
        }
        
        let mut seen = std::collections::HashSet::new();
        let mut result = String::new();
        
        for part in extracted_parts {
            let key = part.chars().take(100).collect::<String>();
            if !seen.contains(&key) {
                seen.insert(key);
                result.push_str(&part);
                result.push('\n');
            }
        }
        
        let cleaned = Regex::new(r"\s+")
            .unwrap()
            .replace_all(&result, " ")
            .to_string();
        
        cleaned
    }

    fn extract_text_simple(&self, html: &str) -> String {
        let no_scripts = Regex::new(r"(?s)<script[^>]*>.*?</script>")
            .unwrap()
            .replace_all(html, "");
        
        let no_styles = Regex::new(r"(?s)<style[^>]*>.*?</style>")
            .unwrap()
            .replace_all(&no_scripts, "");
        
        let text = Regex::new(r"<[^>]*>")
            .unwrap()
            .replace_all(&no_styles, " ");
        
        let cleaned = Regex::new(r"\s+")
            .unwrap()
            .replace_all(&text, " ")
            .to_string();
        
        cleaned.trim().to_string()
    }

    pub async fn search_wikipedia(&self, query: &str) -> Result<String> {
        println!("{}", format!("📚 Buscando en Wikipedia: {}", query).bright_cyan());
        
        let search_url = format!(
            "https://es.wikipedia.org/api/rest_v1/page/summary/{}",
            urlencoding::encode(query)
        );
        
        let response = self.client.get(&search_url).send().await?;
        
        if response.status().is_success() {
            let json: serde_json::Value = response.json().await?;
            if let Some(extract) = json.get("extract").and_then(|e| e.as_str()) {
                let title = json.get("title").and_then(|t| t.as_str()).unwrap_or(query);
                return Ok(format!("=== Wikipedia: {} ===\n\n{}", title, extract));
            }
        }
        
        let search_url = format!(
            "https://es.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&format=json&origin=*",
            urlencoding::encode(query)
        );
        
        let response = self.client.get(&search_url).send().await?;
        let json: serde_json::Value = response.json().await?;
        
        if let Some(results) = json.get("query").and_then(|q| q.get("search")).and_then(|s| s.as_array()) {
            if let Some(first_result) = results.first() {
                if let Some(title) = first_result.get("title").and_then(|t| t.as_str()) {
                    let page_url = format!(
                        "https://es.wikipedia.org/api/rest_v1/page/summary/{}",
                        urlencoding::encode(title)
                    );
                    let response = self.client.get(&page_url).send().await?;
                    let json: serde_json::Value = response.json().await?;
                    if let Some(extract) = json.get("extract").and_then(|e| e.as_str()) {
                        return Ok(format!("=== Wikipedia: {} ===\n\n{}", title, extract));
                    }
                }
            }
        }
        
        Err(anyhow::anyhow!("No se encontraron resultados en Wikipedia"))
    }
}

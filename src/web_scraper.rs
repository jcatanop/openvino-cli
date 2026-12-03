use anyhow::Result;
use crate::browser;
use crate::library;
use reqwest::Client;
use regex::Regex;
use scraper::{Html, Selector};
use colored::*;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub struct WebScraper {
    client: Client,
}

impl WebScraper {
    pub fn new() -> Self {
        Self {
            client: Client::builder()
                .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
                // Algunos sitios (p. ej. crates.io) responden 404 si la petición no acepta HTML
                .default_headers(default_headers())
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
        let mut extracted_text = self.extract_clean_text_robust(&html_content);
        
        if extracted_text.is_empty() || extracted_text.len() < 100 {
            println!("{}", "⚠️ Extracción estándar limitada, usando método alternativo...".bright_yellow());
            let cleaned = self.extract_text_simple(&html_content);
            if cleaned.len() > extracted_text.len() {
                println!("{}", format!("✅ Método alternativo: {} caracteres", cleaned.len()).bright_green());
                extracted_text = cleaned;
            }
        }

        // Páginas que generan su contenido con JavaScript: abrirlas con Firefox sin ventana
        if browser::needs_javascript(&html_content, &extracted_text) {
            println!("{}", "🦊 La página parece necesitar JavaScript: abriéndola con Firefox...".bright_cyan());
            let started = std::time::Instant::now();
            match browser::render_page_text(url).await {
                Ok(rendered) if rendered.chars().count() > extracted_text.chars().count() => {
                    println!("{}", format!("✅ Texto con JavaScript: {} caracteres ({} s)", rendered.chars().count(), started.elapsed().as_secs()).bright_green());
                    return Ok(rendered);
                }
                Ok(_) => println!("{}", "   Firefox no obtuvo más texto; se usa el de la descarga directa.".bright_black()),
                Err(e) => println!("{}", format!("⚠️ No se pudo renderizar con Firefox: {:#}", e).bright_yellow()),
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

    /// Busca en internet y devuelve los resultados junto con el buscador usado.
    /// Usa DuckDuckGo; solo si DuckDuckGo bloquea las búsquedas (verificación anti-bots) y hay
    /// una clave en BRAVE_API_KEY, recurre a la API de Brave Search.
    pub async fn search_web(&self, query: &str, max_results: usize) -> Result<(Vec<SearchResult>, &'static str)> {
        let blocked = match self.search_duckduckgo(query, max_results).await {
            Err(e) => match e.downcast::<SearchBlocked>() {
                Ok(blocked) => blocked,
                Err(other) => return Err(other),
            },
            Ok(results) => return Ok((results, "DuckDuckGo")),
        };
        match brave_api_key() {
            Some(key) => {
                println!("{}", "   DuckDuckGo está bloqueando las búsquedas: se usa Brave Search.".bright_black());
                Ok((self.search_brave(query, max_results, &key).await?, "Brave Search"))
            }
            None => Err(blocked.into()),
        }
    }

    /// Busca en DuckDuckGo (versión HTML, sin clave de API). Respeta una pausa mínima entre
    /// búsquedas y, si DuckDuckGo pide la verificación anti-bots, deja de consultarlo durante
    /// un tiempo en lugar de insistir (devuelve el error `SearchBlocked`).
    async fn search_duckduckgo(&self, query: &str, max_results: usize) -> Result<Vec<SearchResult>> {
        let wait = {
            let mut state = search_state().lock().unwrap();
            let now = Instant::now();
            if let Some(until) = state.blocked_until.filter(|until| *until > now) {
                return Err(SearchBlocked { remaining_secs: Some((until - now).as_secs()) }.into());
            }
            // Reservar el turno de esta búsqueda para que las siguientes esperen tras ella
            let slot = state.last_search.map_or(now, |last| (last + MIN_SEARCH_INTERVAL).max(now));
            state.last_search = Some(slot);
            slot - now
        };
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }

        let response = self.client
            .get("https://html.duckduckgo.com/html/")
            .query(&[("q", query)])
            .timeout(SEARCH_TIMEOUT)
            .send()
            .await?;
        let status = response.status();
        let html = response.text().await?;
        if is_duckduckgo_challenge(status.as_u16(), &html) {
            search_state().lock().unwrap().blocked_until = Some(Instant::now() + THROTTLE_PAUSE);
            return Err(SearchBlocked { remaining_secs: None }.into());
        }
        if !status.is_success() {
            return Err(anyhow::anyhow!("DuckDuckGo respondió {}", status));
        }
        let results = parse_duckduckgo_results(&html, max_results);
        if results.is_empty() {
            return Err(anyhow::anyhow!("La búsqueda no encontró resultados; prueba con otros términos"));
        }
        Ok(results)
    }

    /// Busca con la API de Brave Search (requiere clave). Respeta una pausa mínima entre consultas.
    async fn search_brave(&self, query: &str, max_results: usize, api_key: &str) -> Result<Vec<SearchResult>> {
        let wait = {
            let mut state = search_state().lock().unwrap();
            let now = Instant::now();
            let slot = state.last_brave_search.map_or(now, |last| (last + MIN_BRAVE_INTERVAL).max(now));
            state.last_brave_search = Some(slot);
            slot - now
        };
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }

        let response = self.client
            .get("https://api.search.brave.com/res/v1/web/search")
            .query(&[("q", query), ("count", &max_results.to_string())])
            .header(reqwest::header::ACCEPT, "application/json")
            .header("X-Subscription-Token", api_key)
            .timeout(SEARCH_TIMEOUT)
            .send()
            .await?;
        let status = response.status();
        let body = response.text().await?;
        if !status.is_success() {
            return Err(anyhow::anyhow!("{}", brave_error_message(status.as_u16(), &body)));
        }
        let results = parse_brave_results(&body, max_results)?;
        if results.is_empty() {
            return Err(anyhow::anyhow!("La búsqueda no encontró resultados; prueba con otros términos"));
        }
        Ok(results)
    }
}

/// Pausa mínima entre búsquedas, para no provocar el bloqueo anti-bots de DuckDuckGo
const MIN_SEARCH_INTERVAL: Duration = Duration::from_secs(3);
/// Tiempo sin buscar después de que DuckDuckGo pida la verificación anti-bots
const THROTTLE_PAUSE: Duration = Duration::from_secs(120);
/// Pausa mínima entre consultas a Brave Search (su plan gratuito admite pocas por segundo)
const MIN_BRAVE_INTERVAL: Duration = Duration::from_millis(1100);
const SEARCH_TIMEOUT: Duration = Duration::from_secs(20);
/// Variable de entorno con la clave de la API de Brave Search (opcional)
pub const BRAVE_API_KEY_VAR: &str = "BRAVE_API_KEY";

/// DuckDuckGo está bloqueando las búsquedas y no hay alternativa disponible.
#[derive(Debug)]
struct SearchBlocked {
    remaining_secs: Option<u64>,
}

impl std::fmt::Display for SearchBlocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DuckDuckGo está limitando las búsquedas (verificación anti-bots por demasiadas consultas seguidas); \
                   la búsqueda web se pausa unos minutos")?;
        if let Some(secs) = self.remaining_secs {
            write!(f, " (quedan {} s)", secs)?;
        }
        Ok(())
    }
}

impl std::error::Error for SearchBlocked {}

#[derive(Default)]
struct SearchState {
    last_search: Option<Instant>,
    blocked_until: Option<Instant>,
    last_brave_search: Option<Instant>,
}

fn brave_api_key() -> Option<String> {
    std::env::var(BRAVE_API_KEY_VAR).ok().map(|k| k.trim().to_string()).filter(|k| !k.is_empty())
}

/// Extrae los resultados de la respuesta JSON de Brave Search (web.results).
fn parse_brave_results(body: &str, max_results: usize) -> Result<Vec<SearchResult>> {
    let json: serde_json::Value = serde_json::from_str(body)
        .map_err(|_| anyhow::anyhow!("Brave Search devolvió una respuesta no válida"))?;
    let results = json.pointer("/web/results").and_then(|r| r.as_array()).cloned().unwrap_or_default();
    Ok(results.iter()
        .filter_map(|r| Some(SearchResult {
            title: strip_html(r.get("title")?.as_str()?),
            url: r.get("url")?.as_str()?.to_string(),
            snippet: r.get("description").and_then(|d| d.as_str()).map(strip_html).unwrap_or_default(),
        }))
        .take(max_results)
        .collect())
}

/// Mensaje comprensible para los errores de Brave Search ({"error": {"detail": ...}}).
fn brave_error_message(status: u16, body: &str) -> String {
    let detail = serde_json::from_str::<serde_json::Value>(body).ok()
        .and_then(|v| v.pointer("/error/detail").and_then(|d| d.as_str()).map(String::from))
        .unwrap_or_default();
    match status {
        401 | 403 | 422 => format!("Brave Search rechazó la clave de {} ({}). Revisa que sea correcta.", BRAVE_API_KEY_VAR, detail),
        429 => "Brave Search: se alcanzó el límite de consultas de tu plan; espera o revisa tu cuota.".to_string(),
        _ => format!("Brave Search respondió {} {}", status, detail),
    }
}

/// Quita etiquetas HTML (Brave marca los términos con <strong>) y decodifica entidades comunes.
fn strip_html(text: &str) -> String {
    let mut plain = String::new();
    let mut in_tag = false;
    for c in text.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            c if !in_tag => plain.push(c),
            _ => {}
        }
    }
    plain.replace("&amp;", "&").replace("&quot;", "\"").replace("&#x27;", "'").replace("&#39;", "'")
        .replace("&lt;", "<").replace("&gt;", ">")
}

/// Estado compartido por todas las búsquedas del programa (chat y agentes).
fn search_state() -> &'static Mutex<SearchState> {
    static STATE: OnceLock<Mutex<SearchState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(SearchState::default()))
}

/// DuckDuckGo responde 202 con una página "anomaly" cuando pide verificar que no eres un bot.
fn is_duckduckgo_challenge(status: u16, html: &str) -> bool {
    status == 202 || html.contains("anomaly-modal")
}

pub const WEB_SEARCH_TOOL: &str = "web_search";
pub const READ_WEBPAGE_TOOL: &str = "read_webpage";
const MAX_SEARCH_RESULTS: usize = 6;
const MAX_PAGE_CHARS: usize = 12_000;
/// Texto de una página que se guarda en el log de la sesión (el mismo límite que usa /web)
pub const MAX_LOGGED_PAGE_CHARS: usize = 200_000;

fn default_headers() -> reqwest::header::HeaderMap {
    use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, ACCEPT_LANGUAGE};
    let mut headers = HeaderMap::new();
    headers.insert(ACCEPT, HeaderValue::from_static("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"));
    headers.insert(ACCEPT_LANGUAGE, HeaderValue::from_static("es,en;q=0.8"));
    headers
}

pub fn is_web_tool(name: &str) -> bool {
    name == WEB_SEARCH_TOOL || name == READ_WEBPAGE_TOOL
}

/// Ejecuta web_search o read_webpage. Los errores se devuelven como texto para el modelo.
/// Texto de una página, descargado o tomado de la biblioteca.
pub struct PageText {
    /// URL normalizada (sin el fragmento #...), que es la clave en la biblioteca
    pub url: String,
    pub text: String,
    /// Fecha de la copia si viene de la biblioteca; None si se acaba de descargar
    pub saved_on: Option<String>,
}

/// Lee una página: usa la copia de la biblioteca si existe y `refresh` es false; si no, la
/// descarga y la guarda en la biblioteca para las próximas sesiones.
pub async fn read_page(scraper: &WebScraper, url: &str, refresh: bool) -> Result<PageText> {
    let url = normalize_url(url);
    if !refresh {
        let cached = {
            let library = library::global();
            library.get(&url).map(|entry| (library.text(entry), entry.updated.clone()))
        };
        if let Some((Ok(text), date)) = cached {
            println!("{}", format!("📚 Desde la biblioteca: {} (guardada el {})", url, date).bright_cyan());
            return Ok(PageText { url, text, saved_on: Some(date) });
        }
    }
    let text = scraper.fetch_url_text(&url).await?;
    let saved = library::global().upsert(library::EntryKind::Web, &url, &url, &text, "");
    match saved {
        Ok(()) => {
            println!("{}", format!("📚 Guardada en la biblioteca: {}", url).bright_black());
            library::ensure_embeddings(&crate::ollama::OllamaClient::new(), true).await;
        }
        Err(e) => println!("{}", format!("⚠️ No se pudo guardar en la biblioteca: {:#}", e).bright_yellow()),
    }
    Ok(PageText { url, text, saved_on: None })
}

/// La misma página con distinto fragmento (#seccion) es una sola entrada en la biblioteca.
pub fn normalize_url(url: &str) -> String {
    let url = url.trim();
    url.split_once('#').map_or(url, |(base, _)| base).to_string()
}

/// Resultado de una herramienta web: lo que recibe el modelo y lo que se guarda en el log.
/// En el log la página se guarda completa (hasta MAX_LOGGED_PAGE_CHARS), igual que con /web,
/// para poder reutilizar su contenido sin volver a descargarla.
pub struct WebToolOutput {
    pub for_model: String,
    pub log_title: String,
    pub log_content: String,
}

/// Ejecuta web_search o read_webpage. Los errores se devuelven como texto para el modelo.
pub async fn execute_web_tool(scraper: &WebScraper, name: &str, args: &serde_json::Value) -> WebToolOutput {
    let arg = |key: &str| args.get(key).and_then(|v| v.as_str()).map(str::trim).filter(|v| !v.is_empty());
    let target = arg("query").or_else(|| arg("url")).unwrap_or("").to_string();
    let mut log: Option<(String, String)> = None;
    let result = match name {
        WEB_SEARCH_TOOL => match arg("query") {
            Some(query) => {
                println!("{}", format!("🔎 Buscando en internet: {}", query).bright_cyan());
                scraper.search_web(query, MAX_SEARCH_RESULTS).await
                    .map(|(results, engine)| {
                        let text = format_search_results(query, engine, &results);
                        log = Some((format!("Búsqueda web ({})", engine), text.clone()));
                        text
                    })
                    .map_err(|e| if e.is::<SearchBlocked>() {
                        // Indicar al modelo qué hacer en lugar de reintentar la búsqueda
                        anyhow::anyhow!("{}. No vuelvas a llamar a web_search ahora. Si conoces la URL de la documentación \
                            oficial, léela con read_webpage; si no, responde con lo que sabes e indica que no pudiste verificarlo en internet.", e)
                    } else {
                        e
                    })
            }
            None => Err(anyhow::anyhow!("Falta el argumento 'query'")),
        },
        READ_WEBPAGE_TOOL => match arg("url") {
            Some(url) => match check_public_url(url) {
                Ok(()) => {
                    let refresh = args.get("refresh").and_then(|v| v.as_bool()).unwrap_or(false);
                    read_page(scraper, url, refresh).await.map(|page| match &page.saved_on {
                        // Copia de la biblioteca: el texto completo ya está guardado, el log solo lo anota
                        Some(date) => {
                            log = Some(("Página web (desde la biblioteca)".to_string(),
                                format!("URL: {}\nCopia guardada el {} (texto completo en {})", page.url, date, library::LIBRARY_DIR)));
                            format!("{}\n\n[Copia guardada en la biblioteca el {}. Si el usuario pide información \
                                     actualizada, vuelve a leerla con refresh=true.]", truncate_page(&page.url, &page.text), date)
                        }
                        None => {
                            let logged: String = page.text.chars().take(MAX_LOGGED_PAGE_CHARS).collect();
                            log = Some(("Página web (read_webpage)".to_string(), format!("URL: {}\n\n{}", page.url, logged)));
                            truncate_page(&page.url, &page.text)
                        }
                    })
                }
                Err(e) => Err(e),
            },
            None => Err(anyhow::anyhow!("Falta el argumento 'url'")),
        },
        _ => Err(anyhow::anyhow!("Herramienta web desconocida: '{}'", name)),
    };
    match result {
        Ok(for_model) => {
            let (log_title, log_content) = log.unwrap_or_else(|| (format!("Herramienta {}", name), for_model.clone()));
            WebToolOutput { for_model, log_title, log_content }
        }
        Err(e) => {
            let for_model = format!("Error: {:#}", e);
            WebToolOutput { log_title: format!("Herramienta {}", name), log_content: format!("{}\n{}", target, for_model), for_model }
        }
    }
}

fn format_search_results(query: &str, engine: &str, results: &[SearchResult]) -> String {
    let mut text = format!("Resultados de la búsqueda '{}' ({}):\n", query, engine);
    for (i, r) in results.iter().enumerate() {
        text.push_str(&format!("\n{}. {}\n   {}\n", i + 1, r.title, r.url));
        if !r.snippet.is_empty() {
            text.push_str(&format!("   {}\n", r.snippet));
        }
    }
    text.push_str("\nUsa read_webpage con la URL más relevante para leer su contenido.");
    text
}

fn truncate_page(url: &str, text: &str) -> String {
    let body = if text.chars().count() > MAX_PAGE_CHARS {
        format!("{}\n... [página truncada a {} caracteres]", text.chars().take(MAX_PAGE_CHARS).collect::<String>(), MAX_PAGE_CHARS)
    } else {
        text.to_string()
    };
    format!("Contenido de {}:\n{}", url, body)
}

/// Solo se permiten páginas públicas: evita que el modelo consulte servicios del propio
/// equipo o de la red local (localhost, 127.x, 10.x, 192.168.x...).
fn check_public_url(url: &str) -> Result<()> {
    let parsed = reqwest::Url::parse(url).map_err(|_| anyhow::anyhow!("URL no válida: {}", url))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(anyhow::anyhow!("Solo se permiten URLs http o https"));
    }
    let blocked = match parsed.host() {
        None => true,
        Some(url::Host::Domain(domain)) => {
            let domain = domain.to_lowercase();
            domain == "localhost" || domain.ends_with(".localhost") || domain.ends_with(".local")
        }
        Some(url::Host::Ipv4(ip)) => ip.is_loopback() || ip.is_private() || ip.is_link_local() || ip.is_unspecified(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback() || ip.is_unspecified() || (ip.segments()[0] & 0xfe00) == 0xfc00,
    };
    if blocked {
        return Err(anyhow::anyhow!("No se permite leer direcciones locales o privadas: {}", url));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Extrae los resultados de la página HTML de DuckDuckGo, omitiendo los anuncios.
pub fn parse_duckduckgo_results(html: &str, max_results: usize) -> Vec<SearchResult> {
    let document = Html::parse_document(html);
    let result_selector = Selector::parse("div.result").unwrap();
    let link_selector = Selector::parse("a.result__a").unwrap();
    let snippet_selector = Selector::parse(".result__snippet").unwrap();
    let clean = |text: String| text.split_whitespace().collect::<Vec<_>>().join(" ");

    document.select(&result_selector)
        .filter(|r| !r.value().classes().any(|c| c == "result--ad"))
        .filter_map(|r| {
            let link = r.select(&link_selector).next()?;
            let url = decode_duckduckgo_url(link.value().attr("href")?)?;
            Some(SearchResult {
                title: clean(link.text().collect()),
                url,
                snippet: r.select(&snippet_selector).next().map(|s| clean(s.text().collect())).unwrap_or_default(),
            })
        })
        .take(max_results)
        .collect()
}

/// DuckDuckGo enlaza a "//duckduckgo.com/l/?uddg=<url codificada>&rut=..."; devuelve la URL real.
fn decode_duckduckgo_url(href: &str) -> Option<String> {
    if href.starts_with("http://") || href.starts_with("https://") {
        return Some(href.to_string());
    }
    let encoded = href.split_once("uddg=")?.1.split('&').next()?;
    let url = urlencoding::decode(encoded).ok()?.into_owned();
    (url.starts_with("http://") || url.starts_with("https://")).then_some(url)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"<div id="links" class="results">
      <div class="result results_links results_links_deep result--ad">
        <h2 class="result__title"><a class="result__a" href="https://anuncio.example.com">Anuncio</a></h2>
      </div>
      <div class="result results_links results_links_deep web-result ">
        <h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.rs%2Ftokio%2Flatest%2Ftokio%2Fmacro.select.html&amp;rut=abc">select in tokio -
          Rust - Docs.rs</a></h2>
        <a class="result__snippet" href="x">Waits on multiple <b>concurrent</b> branches.</a>
      </div>
      <div class="result results_links results_links_deep web-result ">
        <h2 class="result__title"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ftokio.rs%2Ftokio%2Ftutorial%2Fselect&amp;rut=def">Select | Tokio</a></h2>
      </div>
    </div>"#;

    #[test]
    fn parses_results_skipping_ads() {
        let results = parse_duckduckgo_results(SAMPLE, 5);
        assert_eq!(results, vec![
            SearchResult {
                title: "select in tokio - Rust - Docs.rs".into(),
                url: "https://docs.rs/tokio/latest/tokio/macro.select.html".into(),
                snippet: "Waits on multiple concurrent branches.".into(),
            },
            SearchResult { title: "Select | Tokio".into(), url: "https://tokio.rs/tokio/tutorial/select".into(), snippet: String::new() },
        ]);
        assert_eq!(parse_duckduckgo_results(SAMPLE, 1).len(), 1);
        assert!(parse_duckduckgo_results("<html></html>", 5).is_empty());
    }

    #[test]
    fn detects_duckduckgo_challenge_page() {
        assert!(is_duckduckgo_challenge(202, ""));
        assert!(is_duckduckgo_challenge(200, r#"<div class="anomaly-modal__box">"#));
        assert!(!is_duckduckgo_challenge(200, SAMPLE));
    }

    #[tokio::test]
    async fn stops_searching_while_throttled() {
        if brave_api_key().is_some() {
            // Con clave de Brave, la búsqueda recurriría a Brave en lugar de fallar
            return;
        }
        search_state().lock().unwrap().blocked_until = Some(Instant::now() + Duration::from_secs(60));
        let output = execute_web_tool(&WebScraper::new(), WEB_SEARCH_TOOL, &serde_json::json!({ "query": "tokio" })).await.for_model;
        search_state().lock().unwrap().blocked_until = None;
        assert!(output.starts_with("Error: DuckDuckGo está limitando"), "{}", output);
        assert!(output.contains("No vuelvas a llamar a web_search"));
    }

    #[test]
    fn parses_brave_results() {
        let body = r#"{"type":"search","web":{"results":[
            {"title":"select in <strong>tokio</strong>","url":"https://docs.rs/tokio/latest/tokio/macro.select.html","description":"Waits on multiple concurrent branches &amp; returns"},
            {"title":"Sin URL"},
            {"title":"Tokio tutorial","url":"https://tokio.rs/tokio/tutorial/select"}]}}"#;
        let results = parse_brave_results(body, 5).unwrap();
        assert_eq!(results, vec![
            SearchResult {
                title: "select in tokio".into(),
                url: "https://docs.rs/tokio/latest/tokio/macro.select.html".into(),
                snippet: "Waits on multiple concurrent branches & returns".into(),
            },
            SearchResult { title: "Tokio tutorial".into(), url: "https://tokio.rs/tokio/tutorial/select".into(), snippet: String::new() },
        ]);
        assert!(parse_brave_results(r#"{"type":"search"}"#, 5).unwrap().is_empty());
        assert!(parse_brave_results("no es json", 5).is_err());
    }

    #[test]
    fn explains_brave_errors() {
        let invalid = r#"{"error":{"code":"SUBSCRIPTION_TOKEN_INVALID","detail":"The provided subscription token is invalid.","status":422},"type":"ErrorResponse"}"#;
        let message = brave_error_message(422, invalid);
        assert!(message.contains("BRAVE_API_KEY") && message.contains("token is invalid"), "{}", message);
        assert!(brave_error_message(429, "").contains("límite"));
    }

    #[test]
    fn blocked_error_mentions_remaining_time() {
        assert!(SearchBlocked { remaining_secs: Some(42) }.to_string().ends_with("(quedan 42 s)"));
        assert!(!SearchBlocked { remaining_secs: None }.to_string().contains("quedan"));
    }

    #[tokio::test]
    async fn logs_failed_tool_calls_with_their_target() {
        let out = execute_web_tool(&WebScraper::new(), READ_WEBPAGE_TOOL, &serde_json::json!({ "url": "http://localhost:11434" })).await;
        assert!(out.for_model.starts_with("Error"));
        assert_eq!(out.log_title, "Herramienta read_webpage");
        assert!(out.log_content.starts_with("http://localhost:11434\nError"));
    }

    #[test]
    fn normalizes_urls_without_fragment() {
        assert_eq!(normalize_url(" https://docs.rs/tokio#select "), "https://docs.rs/tokio");
        assert_eq!(normalize_url("https://docs.rs/tokio"), "https://docs.rs/tokio");
    }

    #[test]
    fn blocks_local_and_private_urls() {
        assert!(check_public_url("https://docs.rs/tokio").is_ok());
        assert!(check_public_url("http://localhost:11434/api/tags").is_err());
        assert!(check_public_url("http://127.0.0.1:8080").is_err());
        assert!(check_public_url("http://192.168.1.1/admin").is_err());
        assert!(check_public_url("http://[::1]/").is_err());
        assert!(check_public_url("file:///etc/passwd").is_err());
        assert!(check_public_url("no es una url").is_err());
    }

    #[test]
    fn formats_results_and_truncates_pages() {
        let results = parse_duckduckgo_results(SAMPLE, 5);
        let text = format_search_results("tokio select", "DuckDuckGo", &results);
        assert!(text.contains("1. select in tokio - Rust - Docs.rs\n   https://docs.rs/tokio/latest/tokio/macro.select.html\n   Waits on"));
        assert!(text.contains("2. Select | Tokio"));
        let long = "a".repeat(MAX_PAGE_CHARS + 10);
        assert!(truncate_page("https://x.com", &long).ends_with("[página truncada a 12000 caracteres]"));
    }

    #[test]
    fn decodes_redirect_urls() {
        assert_eq!(decode_duckduckgo_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.com%2Fb%3Fc%3D1&rut=x").as_deref(), Some("https://a.com/b?c=1"));
        assert_eq!(decode_duckduckgo_url("https://directo.com").as_deref(), Some("https://directo.com"));
        assert_eq!(decode_duckduckgo_url("/otra/ruta"), None);
    }
}

//! Renderiza páginas que generan su contenido con JavaScript usando Firefox sin ventana,
//! controlado mediante WebDriver BiDi (incluido en Firefox desde la versión 129).
//!
//! Firefox se arranca la primera vez que hace falta, con un perfil propio, y se reutiliza
//! para las páginas siguientes. Se cierra tras unos minutos sin uso, al salir del programa
//! con `shutdown()` y, si el programa termina de forma abrupta, al morir el proceso padre.

use anyhow::{bail, Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio_tungstenite::{connect_async, tungstenite::Message as WsMessage, MaybeTlsStream, WebSocketStream};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(40);
/// Tras cargar la página, se espera a que el texto deje de cambiar (contenido que llega después)
const SETTLE_POLL: Duration = Duration::from_millis(700);
const SETTLE_MAX_POLLS: usize = 8;
/// Firefox se cierra si no se usa durante este tiempo, para liberar memoria
const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct Browser {
    child: Child,
    socket: Socket,
    context: String,
    next_id: u64,
    profile: PathBuf,
    last_used: Instant,
}

fn browser_slot() -> &'static Mutex<Option<Browser>> {
    static SLOT: OnceLock<Mutex<Option<Browser>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// Abre la URL en Firefox, deja que se ejecute su JavaScript y devuelve el texto visible.
pub async fn render_page_text(url: &str) -> Result<String> {
    let mut slot = browser_slot().lock().await;
    if slot.as_mut().is_some_and(|b| !b.is_alive()) {
        if let Some(dead) = slot.take() {
            dead.close().await;
        }
    }
    if slot.is_none() {
        *slot = Some(Browser::launch().await?);
        tokio::spawn(close_when_idle());
    }
    let browser = slot.as_mut().expect("navegador iniciado");
    browser.last_used = Instant::now();
    let result = browser.page_text(url).await;
    browser.last_used = Instant::now();
    if result.is_err() {
        // Un navegador en mal estado se descarta; la próxima página arrancará otro
        if let Some(browser) = slot.take() {
            browser.close().await;
        }
    }
    result
}

/// Cierra Firefox si está abierto y borra las carpetas temporales de este proceso.
/// Se llama al salir del programa.
pub async fn shutdown() {
    if let Some(browser) = browser_slot().lock().await.take() {
        browser.close().await;
    }
    remove_temp_dirs(|pid| pid == std::process::id());
}

/// Prefijos de las carpetas temporales del programa; tras el prefijo va el PID del proceso.
const TEMP_DIR_PREFIXES: [&str; 2] = ["ollama-cli-browser-", "ollama-cli-render-"];

/// Borra las carpetas temporales que dejaron ejecuciones anteriores que ya no están activas
/// (por ejemplo, si el programa se cerró de forma abrupta). Se llama al arrancar.
pub fn remove_stale_temp_dirs() {
    remove_temp_dirs(|pid| pid != std::process::id() && !process_alive(pid));
}

fn remove_temp_dirs(should_remove: impl Fn(u32) -> bool) {
    let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) else { return };
    for entry in entries.filter_map(|e| e.ok()) {
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(pid) = temp_dir_pid(&name) {
            if should_remove(pid) && entry.path().is_dir() {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
}

fn temp_dir_pid(name: &str) -> Option<u32> {
    let rest = TEMP_DIR_PREFIXES.iter().find_map(|prefix| name.strip_prefix(prefix))?;
    rest.split('-').next()?.parse().ok()
}

fn process_alive(pid: u32) -> bool {
    // En Linux, /proc/<pid> existe mientras el proceso está vivo
    std::path::Path::new(&format!("/proc/{}", pid)).exists()
}

async fn close_when_idle() {
    loop {
        tokio::time::sleep(Duration::from_secs(30)).await;
        let mut slot = browser_slot().lock().await;
        match slot.as_ref() {
            None => return,
            Some(browser) if browser.last_used.elapsed() >= IDLE_TIMEOUT => {
                if let Some(browser) = slot.take() {
                    browser.close().await;
                }
                return;
            }
            Some(_) => {}
        }
    }
}

impl Browser {
    async fn launch() -> Result<Self> {
        let port = free_port()?;
        let profile = std::env::temp_dir().join(format!("ollama-cli-browser-{}-{}", std::process::id(), port));
        std::fs::create_dir_all(&profile)?;
        // Evitar descargas y ventanas de primer arranque en el perfil aislado
        std::fs::write(profile.join("user.js"), USER_PREFS)?;

        let mut command = Command::new("firefox");
        command
            .args(["--headless", "--no-remote", "--profile"])
            .arg(&profile)
            .args(["--remote-debugging-port", &port.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(target_os = "linux")]
        unsafe {
            // Si este programa termina de forma abrupta, Linux cierra también Firefox
            command.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }
        let mut child = command.spawn().context("No se pudo iniciar Firefox (¿está instalado?)")?;

        let stderr = child.stderr.take().context("sin salida de error de Firefox")?;
        let endpoint = tokio::time::timeout(STARTUP_TIMEOUT, wait_for_bidi_endpoint(stderr))
            .await
            .map_err(|_| anyhow::anyhow!("Firefox no inició WebDriver BiDi en {} s", STARTUP_TIMEOUT.as_secs()))??;
        let (socket, _) = connect_async(format!("{}/session", endpoint)).await
            .context("No se pudo conectar con Firefox")?;

        let mut browser = Self { child, socket, context: String::new(), next_id: 0, profile, last_used: Instant::now() };
        browser.send("session.new", json!({ "capabilities": {} })).await?;
        let tree = browser.send("browsingContext.getTree", json!({})).await?;
        browser.context = tree.pointer("/contexts/0/context").and_then(|c| c.as_str())
            .context("Firefox no tiene ninguna pestaña abierta")?
            .to_string();
        Ok(browser)
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    async fn page_text(&mut self, url: &str) -> Result<String> {
        let context = self.context.clone();
        // Si la carga completa tarda demasiado, se intenta leer lo que ya haya
        let _ = self.send("browsingContext.navigate", json!({ "context": context, "url": url, "wait": "complete" })).await;

        let mut text = String::new();
        let mut stable_polls = 0;
        for _ in 0..SETTLE_MAX_POLLS {
            tokio::time::sleep(SETTLE_POLL).await;
            let current = self.evaluate("document.body ? document.body.innerText : ''").await?;
            if current.len() == text.len() && !current.trim().is_empty() {
                stable_polls += 1;
                if stable_polls >= 2 {
                    break;
                }
            } else {
                stable_polls = 0;
            }
            text = current;
        }
        // Dejar la pestaña vacía para que la página no siga ejecutando JavaScript
        let _ = self.send("browsingContext.navigate", json!({ "context": context, "url": "about:blank", "wait": "none" })).await;

        let text = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n");
        if text.is_empty() {
            bail!("La página no mostró texto ni siquiera ejecutando JavaScript");
        }
        Ok(text)
    }

    async fn evaluate(&mut self, expression: &str) -> Result<String> {
        let result = self.send("script.evaluate", json!({
            "expression": expression,
            "target": { "context": self.context },
            "awaitPromise": false,
        })).await?;
        Ok(result.pointer("/result/value").and_then(|v| v.as_str()).unwrap_or("").to_string())
    }

    /// Envía un comando BiDi y espera su respuesta (los eventos sin id se ignoran).
    async fn send(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next_id += 1;
        let id = self.next_id;
        let request = json!({ "id": id, "method": method, "params": params }).to_string();
        self.socket.send(WsMessage::Text(request)).await?;
        let deadline = Instant::now() + COMMAND_TIMEOUT;
        loop {
            let remaining = deadline.checked_duration_since(Instant::now())
                .with_context(|| format!("Firefox no respondió a {} en {} s", method, COMMAND_TIMEOUT.as_secs()))?;
            let message = tokio::time::timeout(remaining, self.socket.next()).await
                .map_err(|_| anyhow::anyhow!("Firefox no respondió a {} en {} s", method, COMMAND_TIMEOUT.as_secs()))?
                .context("Se cerró la conexión con Firefox")??;
            let WsMessage::Text(text) = message else { continue };
            let response: Value = serde_json::from_str(&text)?;
            if response.get("id").and_then(|v| v.as_u64()) != Some(id) {
                continue;
            }
            if response.get("type").and_then(|t| t.as_str()) == Some("error") {
                bail!("Firefox: {} ({})",
                    response.get("message").and_then(|m| m.as_str()).unwrap_or("error"),
                    response.get("error").and_then(|m| m.as_str()).unwrap_or(method));
            }
            return Ok(response.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    async fn close(mut self) {
        let _ = tokio::time::timeout(Duration::from_secs(3), self.send("browser.close", json!({}))).await;
        let _ = self.child.kill().await;
        let _ = std::fs::remove_dir_all(&self.profile);
    }
}

const USER_PREFS: &str = r#"user_pref("browser.download.dir", "/dev/null");
user_pref("browser.download.folderList", 2);
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("toolkit.telemetry.enabled", false);
user_pref("media.autoplay.default", 5);
"#;

fn free_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

/// Firefox anuncia en su salida de error: "WebDriver BiDi listening on ws://127.0.0.1:PUERTO".
async fn wait_for_bidi_endpoint(stderr: tokio::process::ChildStderr) -> Result<String> {
    let mut lines = BufReader::new(stderr).lines();
    while let Some(line) = lines.next_line().await? {
        if let Some(endpoint) = parse_bidi_endpoint(&line) {
            // Seguir leyendo la salida en segundo plano para que Firefox no se bloquee al escribir
            tokio::spawn(async move { while let Ok(Some(_)) = lines.next_line().await {} });
            return Ok(endpoint);
        }
    }
    bail!("Firefox terminó sin iniciar WebDriver BiDi")
}

fn parse_bidi_endpoint(line: &str) -> Option<String> {
    let start = line.find("WebDriver BiDi listening on ")? + "WebDriver BiDi listening on ".len();
    let endpoint = line[start..].split_whitespace().next()?;
    endpoint.starts_with("ws://").then(|| endpoint.to_string())
}

/// Indicios de que la página genera su contenido con JavaScript y hay que renderizarla.
pub fn needs_javascript(html: &str, extracted_text: &str) -> bool {
    const MIN_TEXT_CHARS: usize = 400;
    let lower = html.to_lowercase();
    let asks_for_js = ["enable javascript", "requires javascript", "habilita javascript", "activa javascript", "javascript is required", "javascript to run this app"]
        .iter()
        .any(|marker| lower.contains(marker));
    asks_for_js || extracted_text.trim().chars().count() < MIN_TEXT_CHARS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_temp_dir_names() {
        assert_eq!(temp_dir_pid("ollama-cli-browser-284812-44725"), Some(284812));
        assert_eq!(temp_dir_pid("ollama-cli-render-123325"), Some(123325));
        assert_eq!(temp_dir_pid("otra-carpeta-123"), None);
        assert_eq!(temp_dir_pid("ollama-cli-render-abc"), None);
        assert!(process_alive(std::process::id()));
    }

    #[test]
    fn parses_bidi_endpoint_line() {
        assert_eq!(parse_bidi_endpoint("WebDriver BiDi listening on ws://127.0.0.1:9333").as_deref(), Some("ws://127.0.0.1:9333"));
        assert_eq!(parse_bidi_endpoint("Read port: 0"), None);
    }

    #[test]
    fn detects_pages_that_need_javascript() {
        let long_text = "texto ".repeat(100);
        assert!(needs_javascript("<div id=\"root\"></div>", ""));
        assert!(needs_javascript("<noscript>You need to enable JavaScript to run this app.</noscript>", &long_text));
        assert!(!needs_javascript("<article>...</article>", &long_text));
    }

    #[tokio::test]
    async fn renders_javascript_generated_content() {
        if std::process::Command::new("firefox").arg("--version").output().is_err() {
            eprintln!("firefox no está instalado; se omite la prueba");
            return;
        }
        // Página local generada por JavaScript: no necesita conexión a internet. Va en un archivo y no en
        // una URL data:, porque Firefox 153 ya no carga las data: como página principal
        let dir = std::env::temp_dir().join(format!("browser_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("pagina.html");
        std::fs::write(&file, "<div id=a></div><script>document.getElementById('a').textContent='Contenido generado por JavaScript'</script>").unwrap();
        let text = render_page_text(&format!("file://{}", file.display())).await;
        shutdown().await;
        let _ = std::fs::remove_dir_all(&dir);
        assert!(text.unwrap().contains("Contenido generado por JavaScript"));
    }
}

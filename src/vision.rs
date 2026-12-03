use anyhow::{bail, Context, Result};
use base64::Engine;
use serde::Deserialize;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::ollama::{AgentMessage, OllamaClient};
use crate::tools::Workspace;

const RENDER_TIMEOUT: Duration = Duration::from_secs(90);
const SVG_WIDTH_PX: &str = "512";
const PAGE_SIZE: &str = "1100,1400";
static RENDER_COUNTER: AtomicUsize = AtomicUsize::new(0);

const REVIEWER_PROMPT: &str = "Eres un director de arte que revisa diseños visuales (logotipos, iconos y páginas web).
Describe brevemente lo que ves y señala problemas visuales concretos: textos superpuestos o ilegibles, \
elementos cortados o fuera del área visible, bajo contraste, mala alineación o espaciado, desproporciones.
Para cada problema indica cómo corregirlo de forma concreta. Si el diseño está bien, dilo claramente.
Responde en español, en pocas líneas.";

/// Modelo con visión que revisa el trabajo visual de los agentes.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionConfig {
    pub model: Option<String>,
    pub think: Option<bool>,
}

/// Ejecuta la herramienta review_visual. Los errores se devuelven como texto para el agente.
pub async fn review(client: &OllamaClient, config: Option<&VisionConfig>, workspace: &Workspace, args: &Value) -> String {
    match try_review(client, config, workspace, args).await {
        Ok(feedback) => feedback,
        Err(e) => format!("Error: {:#}", e),
    }
}

async fn try_review(client: &OllamaClient, config: Option<&VisionConfig>, workspace: &Workspace, args: &Value) -> Result<String> {
    let Some(model) = config.and_then(|c| c.model.as_deref()) else {
        bail!("no hay un modelo con visión configurado en [vision] de agents.toml");
    };
    let relative = args.get("path").and_then(|v| v.as_str()).context("Falta el argumento 'path'")?;
    let path = workspace.resolve(relative)?;
    if !path.is_file() {
        bail!("'{}' no existe", relative);
    }

    let png = render_to_png(&path).await?;
    let bytes = std::fs::read(png.path())?;
    let image = base64::engine::general_purpose::STANDARD.encode(bytes);

    let mut request = format!("Revisa el archivo '{}'.", relative);
    if let Some(focus) = args.get("focus").and_then(|v| v.as_str()).filter(|f| !f.trim().is_empty()) {
        request.push_str(&format!(" Presta especial atención a: {}", focus));
    }
    let messages = vec![
        AgentMessage::new("system", REVIEWER_PROMPT),
        AgentMessage { images: vec![image], ..AgentMessage::new("user", request) },
    ];
    let reply = client.chat_once(model, &messages, &[], config.and_then(|c| c.think), None).await?;
    Ok(format!("Revisión visual de '{}':\n{}", relative, reply.content.trim()))
}

/// Archivo PNG temporal que se borra al salir de ámbito.
pub(crate) struct TempPng(PathBuf);

impl TempPng {
    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempPng {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn render_dir() -> PathBuf {
    std::env::temp_dir().join(format!("ollama-cli-render-{}", std::process::id()))
}

/// Las pruebas que lanzan inkscape se ejecutan de una en una: dos instancias a la vez comparten su
/// configuración de usuario y a veces una aborta (SIGABRT), lo que hacía fallar las pruebas al azar.
#[cfg(test)]
pub(crate) static INKSCAPE_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub(crate) async fn render_to_png(path: &Path) -> Result<TempPng> {
    let extension = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let dir = render_dir();
    std::fs::create_dir_all(&dir)?;
    let out = TempPng(dir.join(format!("render-{}.png", RENDER_COUNTER.fetch_add(1, Ordering::Relaxed))));
    let out_str = out.path().to_string_lossy().to_string();
    let input = path.to_string_lossy().to_string();

    match extension.as_str() {
        "png" | "jpg" | "jpeg" => {
            std::fs::copy(path, out.path())?;
        }
        "svg" => {
            // Fondo blanco: con transparencia, el modelo puede ver el fondo como negro
            run("inkscape", &[
                &input, "--export-type=png", &format!("--export-filename={}", out_str),
                "-w", SVG_WIDTH_PX, "--export-background=white", "--export-background-opacity=1",
            ]).await.context("No se pudo convertir el SVG a imagen (¿está instalado inkscape?)")?;
        }
        "html" | "htm" => {
            // Perfil propio para no interferir con un Firefox que el usuario tenga abierto
            let profile = dir.join("firefox-profile");
            std::fs::create_dir_all(&profile)?;
            let url = format!("file://{}", path.canonicalize()?.display());
            run("firefox", &[
                "--headless", "--no-remote", "--profile", &profile.to_string_lossy(),
                &format!("--window-size={}", PAGE_SIZE), "--screenshot", &out_str, &url,
            ]).await.context("No se pudo capturar la página (¿está instalado firefox?)")?;
        }
        _ => bail!("Formato no soportado para revisión visual: .{} (usa svg, html, png o jpg)", extension),
    }
    if !out.path().is_file() {
        bail!("La conversión no generó ninguna imagen");
    }
    Ok(out)
}

async fn run(program: &str, args: &[&str]) -> Result<()> {
    let child = tokio::process::Command::new(program)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .status();
    let status = tokio::time::timeout(RENDER_TIMEOUT, child)
        .await
        .map_err(|_| anyhow::anyhow!("{} superó el límite de {} s", program, RENDER_TIMEOUT.as_secs()))??;
    if !status.success() {
        bail!("{} terminó con error ({})", program, status);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace(name: &str) -> Workspace {
        let dir = std::env::temp_dir().join(format!("vision_test_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Workspace::new(dir).unwrap()
    }

    #[tokio::test]
    async fn renders_svg_with_inkscape() {
        let _inkscape = INKSCAPE_TEST_LOCK.lock().await;
        let ws = workspace("render");
        let svg = ws.root().join("logo.svg");
        std::fs::write(&svg, r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10" fill="#D35400"/></svg>"##).unwrap();
        let png = render_to_png(&svg).await.unwrap();
        let bytes = std::fs::read(png.path()).unwrap();
        assert_eq!(&bytes[..4], b"\x89PNG");
        let path = png.path().to_path_buf();
        drop(png);
        assert!(!path.exists(), "el PNG temporal debe borrarse");
    }

    #[tokio::test]
    async fn reports_missing_config_and_bad_input() {
        let ws = workspace("config");
        let client = OllamaClient::new();
        let args = serde_json::json!({ "path": "logo.svg" });
        assert!(review(&client, None, &ws, &args).await.contains("[vision]"));

        let config = VisionConfig { model: Some("x".into()), think: None };
        assert!(review(&client, Some(&config), &ws, &serde_json::json!({ "path": "../fuera.svg" })).await.starts_with("Error"));
        std::fs::write(ws.root().join("notas.txt"), "hola").unwrap();
        assert!(review(&client, Some(&config), &ws, &serde_json::json!({ "path": "notas.txt" })).await.contains("no soportado"));
    }
}

//! Reconocimiento de texto (OCR) con tesseract para PDF escaneados e imágenes.
//! Los PDF se convierten primero en imágenes, una por página, con pdftoppm.

use anyhow::{bail, Context, Result};
use colored::*;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

const PAGE_TIMEOUT: Duration = Duration::from_secs(120);
/// Resolución para convertir las páginas: 200 ppp es un buen equilibrio entre precisión y tiempo
const PDF_DPI: &str = "200";
/// Idiomas en orden de preferencia; se usan los que estén instalados en tesseract
const PREFERRED_LANGUAGES: [&str; 3] = ["spa", "fra", "eng"];
pub const IMAGE_EXTENSIONS: [&str; 7] = ["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"];

pub fn is_image(path: &Path) -> bool {
    path.extension().is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_string_lossy().to_lowercase().as_str()))
}

/// Idiomas instalados en tesseract (vacío si tesseract no está instalado).
pub async fn installed_languages() -> Vec<String> {
    let Ok(output) = tokio::process::Command::new("tesseract").arg("--list-langs").output().await else {
        return Vec::new();
    };
    // La primera línea es un encabezado ("List of available languages ...")
    String::from_utf8_lossy(&output.stdout).lines().skip(1)
        .map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect()
}

/// Argumento -l de tesseract: los idiomas preferidos que estén instalados, p. ej. "spa+fra+eng".
pub fn language_argument(installed: &[String]) -> Option<String> {
    let chosen: Vec<&str> = PREFERRED_LANGUAGES.iter().copied().filter(|l| installed.iter().any(|i| i == l)).collect();
    if !chosen.is_empty() {
        return Some(chosen.join("+"));
    }
    installed.iter().find(|l| l.as_str() != "osd").cloned()
}

pub async fn ocr_image(path: &Path, languages: &str) -> Result<String> {
    let child = tokio::process::Command::new("tesseract")
        .arg(path).arg("stdout").arg("-l").arg(languages)
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .output();
    let output = tokio::time::timeout(PAGE_TIMEOUT, child).await
        .map_err(|_| anyhow::anyhow!("tesseract tardó más de {} s", PAGE_TIMEOUT.as_secs()))?
        .context("No se pudo ejecutar tesseract (¿está instalado?)")?;
    if !output.status.success() {
        bail!("tesseract no pudo leer {}", path.display());
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// Convierte cada página del PDF en imagen y le aplica OCR.
pub async fn ocr_pdf(path: &Path, languages: &str) -> Result<String> {
    let dir = std::env::temp_dir().join(format!("ollama-cli-ocr-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let result = ocr_pdf_pages(path, languages, &dir).await;
    let _ = std::fs::remove_dir_all(&dir);
    result
}

async fn ocr_pdf_pages(path: &Path, languages: &str, dir: &Path) -> Result<String> {
    let status = tokio::process::Command::new("pdftoppm")
        .args(["-r", PDF_DPI, "-png"]).arg(path).arg(dir.join("pagina"))
        .stderr(Stdio::null())
        .status().await
        .context("No se pudo ejecutar pdftoppm (paquete poppler-utils)")?;
    if !status.success() {
        bail!("pdftoppm no pudo convertir {}", path.display());
    }
    let mut pages: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "png"))
        .collect();
    pages.sort();
    let mut text = String::new();
    for (i, page) in pages.iter().enumerate() {
        println!("{}", format!("   OCR página {}/{}", i + 1, pages.len()).bright_black());
        let page_text = ocr_image(page, languages).await?;
        if !page_text.is_empty() {
            text.push_str(&page_text);
            text.push_str("\n\n");
        }
    }
    Ok(text.trim().to_string())
}

/// Un PDF con menos texto que esto se considera escaneado y se intenta leer con OCR.
pub fn looks_scanned(extracted: &str) -> bool {
    extracted.chars().filter(|c| !c.is_whitespace()).count() < 100
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools_available() -> bool {
        ["tesseract", "pdftoppm", "inkscape"].iter()
            .all(|t| std::process::Command::new(t).arg("--version").output().is_ok())
    }

    #[test]
    fn chooses_installed_languages_in_order() {
        let installed = vec!["eng".to_string(), "fra".to_string(), "osd".to_string()];
        assert_eq!(language_argument(&installed).as_deref(), Some("fra+eng"));
        let with_spanish = vec!["spa".to_string(), "eng".to_string()];
        assert_eq!(language_argument(&with_spanish).as_deref(), Some("spa+eng"));
        assert_eq!(language_argument(&["deu".to_string(), "osd".to_string()]).as_deref(), Some("deu"));
        assert_eq!(language_argument(&[]), None);
    }

    #[test]
    fn detects_pdfs_without_text() {
        assert!(looks_scanned("  \n\x0c "));
        assert!(!looks_scanned(&"texto ".repeat(40)));
    }

    #[tokio::test]
    async fn reads_text_from_a_pdf_without_text_layer() {
        let _inkscape = crate::vision::INKSCAPE_TEST_LOCK.lock().await;
        if !tools_available() {
            eprintln!("faltan tesseract, pdftoppm o inkscape; se omite la prueba");
            return;
        }
        // PDF con el texto convertido en trazos: como un escaneo, no tiene capa de texto
        let dir = std::env::temp_dir().join(format!("ocr_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let svg = dir.join("pagina.svg");
        std::fs::write(&svg, r#"<svg xmlns="http://www.w3.org/2000/svg" width="800" height="200"><rect width="800" height="200" fill="white"/><text x="30" y="120" font-size="64" font-family="sans-serif">Factura 2045 pagada</text></svg>"#).unwrap();
        let pdf = dir.join("escaneado.pdf");
        std::process::Command::new("inkscape").arg(&svg).arg("--export-type=pdf").arg("--export-text-to-path")
            .arg(format!("--export-filename={}", pdf.display())).output().unwrap();
        let languages = language_argument(&installed_languages().await).unwrap();
        let text = ocr_pdf(&pdf, &languages).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(text.contains("Factura") && text.contains("2045"), "OCR leyó: {:?}", text);
    }
}

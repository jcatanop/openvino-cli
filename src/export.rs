//! Exportar textos en Markdown (informes del consejo, respuestas, documentos) a Word, PDF,
//! OpenDocument o HTML con pandoc. El PDF se genera a partir del Word con LibreOffice, que
//! respeta mejor los acentos y símbolos; si no está, se usa pandoc con LaTeX.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

const CONVERT_TIMEOUT: Duration = Duration::from_secs(120);
/// Los modelos escriben listas justo debajo de un título sin línea en blanco; esta extensión
/// hace que pandoc las reconozca como listas en lugar de texto con asteriscos.
const MARKDOWN_FORMAT: &str = "markdown+lists_without_preceding_blankline";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Format {
    Docx,
    Pdf,
    Odt,
    Html,
}

impl Format {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_lowercase().trim_start_matches('.') {
            "" | "docx" | "word" => Some(Format::Docx),
            "pdf" => Some(Format::Pdf),
            "odt" => Some(Format::Odt),
            "html" => Some(Format::Html),
            _ => None,
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Format::Docx => "docx",
            Format::Pdf => "pdf",
            Format::Odt => "odt",
            Format::Html => "html",
        }
    }
}

/// Archivo de salida: el mismo nombre con la nueva extensión, en la misma carpeta.
pub fn output_path(input: &Path, format: Format) -> PathBuf {
    input.with_extension(format.extension())
}

async fn run(program: &str, args: &[&str]) -> Result<()> {
    let child = tokio::process::Command::new(program).args(args)
        .stdout(Stdio::null()).stderr(Stdio::piped()).kill_on_drop(true).output();
    let output = tokio::time::timeout(CONVERT_TIMEOUT, child).await
        .map_err(|_| anyhow::anyhow!("{} tardó más de {} s", program, CONVERT_TIMEOUT.as_secs()))?
        .with_context(|| format!("No se pudo ejecutar {} (¿está instalado?)", program))?;
    if !output.status.success() {
        let error = String::from_utf8_lossy(&output.stderr);
        bail!("{} falló: {}", program, error.lines().last().unwrap_or("error desconocido"));
    }
    Ok(())
}

async fn pandoc(input: &Path, output: &Path, extra: &[&str]) -> Result<()> {
    let (input, output) = (input.to_string_lossy().to_string(), output.to_string_lossy().to_string());
    let mut args = vec!["-f", MARKDOWN_FORMAT, "-s", "--metadata", "lang=es", "-o", output.as_str(), input.as_str()];
    args.extend_from_slice(extra);
    run("pandoc", &args).await
}

/// Convierte un archivo Markdown y devuelve la ruta del archivo generado.
pub async fn convert(input: &Path, format: Format) -> Result<PathBuf> {
    let output = output_path(input, format);
    match format {
        Format::Docx | Format::Odt => pandoc(input, &output, &[]).await?,
        Format::Html => pandoc(input, &output, &["--embed-resources"]).await?,
        Format::Pdf => {
            // Word intermedio en una carpeta temporal y conversión a PDF con LibreOffice
            let temp = std::env::temp_dir().join(format!("ollama-cli-export-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&temp);
            std::fs::create_dir_all(&temp)?;
            let docx = temp.join(output.file_stem().unwrap_or_default()).with_extension("docx");
            let via_office = async {
                pandoc(input, &docx, &[]).await?;
                run("soffice", &["--headless", "--convert-to", "pdf", "--outdir", &temp.to_string_lossy(), &docx.to_string_lossy()]).await?;
                std::fs::copy(docx.with_extension("pdf"), &output)?;
                anyhow::Ok(())
            }.await;
            let _ = std::fs::remove_dir_all(&temp);
            if via_office.is_err() {
                pandoc(input, &output, &["--pdf-engine=lualatex"]).await
                    .context("No se pudo generar el PDF ni con LibreOffice ni con LaTeX")?;
            }
        }
    }
    anyhow::ensure!(output.is_file(), "no se generó {}", output.display());
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_formats_and_builds_output_paths() {
        assert_eq!(Format::parse(""), Some(Format::Docx));
        assert_eq!(Format::parse("Word"), Some(Format::Docx));
        assert_eq!(Format::parse(".PDF"), Some(Format::Pdf));
        assert_eq!(Format::parse("rtf"), None);
        assert_eq!(output_path(Path::new("informes/plan.md"), Format::Pdf), PathBuf::from("informes/plan.pdf"));
    }

    #[tokio::test]
    async fn converts_markdown_lists_under_headings() {
        if std::process::Command::new("pandoc").arg("--version").output().is_err() {
            eprintln!("pandoc no está instalado; se omite la prueba");
            return;
        }
        let dir = std::env::temp_dir().join(format!("export_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let md = dir.join("informe.md");
        std::fs::write(&md, "# Informe\n**Fortalezas:**\n* Rápido\n* Barato\n").unwrap();
        let html = convert(&md, Format::Html).await.unwrap();
        let content = std::fs::read_to_string(&html).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(content.contains("<li>Rápido</li>") && content.contains("<li>Barato</li>"), "la lista debe ser una lista: {}", content);
    }
}

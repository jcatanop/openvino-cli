//! Transcripción de audio con whisper.cpp (funciona en CPU). /audio setup descarga y compila
//! whisper.cpp en ./.whisper y descarga el modelo; el audio se convierte antes con ffmpeg al
//! formato que espera Whisper (WAV, 16 kHz, mono).

use anyhow::{bail, Context, Result};
use colored::*;
use futures_util::StreamExt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;

pub const WHISPER_DIR: &str = "./.whisper";
const REPOSITORY: &str = "https://github.com/ggml-org/whisper.cpp";
/// Modelo multilingüe "small": buena calidad en español con un tamaño razonable (466 MB)
pub const MODEL_NAME: &str = "small";
const MODEL_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin";

fn source_dir() -> PathBuf {
    Path::new(WHISPER_DIR).join("whisper.cpp")
}

pub fn binary() -> PathBuf {
    source_dir().join("build/bin/whisper-cli")
}

pub fn model_path() -> PathBuf {
    Path::new(WHISPER_DIR).join(format!("models/ggml-{}.bin", MODEL_NAME))
}

pub fn is_installed() -> bool {
    binary().is_file() && model_path().is_file()
}

fn threads() -> String {
    std::thread::available_parallelism().map_or(4, |n| n.get()).to_string()
}

async fn run(program: &str, args: &[&str], dir: Option<&Path>) -> Result<()> {
    let mut command = tokio::process::Command::new(program);
    command.args(args);
    if let Some(dir) = dir {
        command.current_dir(dir);
    }
    let status = command.status().await.with_context(|| format!("No se pudo ejecutar {} (¿está instalado?)", program))?;
    if !status.success() {
        bail!("{} terminó con error", program);
    }
    Ok(())
}

/// Descarga y compila whisper.cpp y descarga el modelo (lo que falte).
pub async fn setup() -> Result<()> {
    std::fs::create_dir_all(WHISPER_DIR)?;
    if !source_dir().join("CMakeLists.txt").exists() {
        println!("{}", format!("⬇️  Descargando whisper.cpp desde {}...", REPOSITORY).bright_yellow());
        run("git", &["clone", "--depth", "1", REPOSITORY, &source_dir().to_string_lossy()], None).await?;
    }
    if !binary().exists() {
        println!("{}", "🔨 Compilando whisper.cpp (unos minutos)...".bright_yellow());
        let dir = source_dir();
        run("cmake", &["-B", "build", "-DCMAKE_BUILD_TYPE=Release"], Some(&dir)).await?;
        run("cmake", &["--build", "build", "--config", "Release", "-j", &threads(), "--target", "whisper-cli"], Some(&dir)).await?;
        anyhow::ensure!(binary().exists(), "La compilación terminó pero no se encontró {}", binary().display());
    }
    if !model_path().exists() {
        println!("{}", format!("⬇️  Descargando el modelo '{}' (466 MB)...", MODEL_NAME).bright_yellow());
        download(MODEL_URL, &model_path()).await?;
    }
    Ok(())
}

/// Descarga un archivo mostrando el progreso; se escribe en un temporal y se renombra al terminar.
async fn download(url: &str, destination: &Path) -> Result<()> {
    std::fs::create_dir_all(destination.parent().context("ruta sin carpeta")?)?;
    let response = reqwest::get(url).await?.error_for_status()?;
    let total = response.content_length().unwrap_or(0);
    let partial = destination.with_extension("part");
    let mut file = std::fs::File::create(&partial)?;
    let mut stream = response.bytes_stream();
    let (mut received, mut last_shown) = (0u64, 0u64);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk)?;
        received += chunk.len() as u64;
        if total > 0 && received * 10 / total > last_shown {
            last_shown = received * 10 / total;
            println!("{}", format!("   {}% ({} de {} MB)", last_shown * 10, received / 1_000_000, total / 1_000_000).bright_black());
        }
    }
    file.flush()?;
    anyhow::ensure!(total == 0 || received == total, "La descarga quedó incompleta ({} de {} bytes)", received, total);
    std::fs::rename(partial, destination)?;
    Ok(())
}

/// Transcribe un archivo de audio o vídeo. `language`: código ("es", "en"...) o "auto".
pub async fn transcribe(path: &Path, language: &str) -> Result<String> {
    if !is_installed() {
        bail!("whisper.cpp no está instalado. Instálalo con /audio setup");
    }
    let temp = std::env::temp_dir().join(format!("ollama-cli-audio-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp)?;
    let result = transcribe_in(path, language, &temp).await;
    let _ = std::fs::remove_dir_all(&temp);
    result
}

async fn transcribe_in(path: &Path, language: &str, temp: &Path) -> Result<String> {
    let wav = temp.join("audio.wav");
    let status = tokio::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-i"]).arg(path)
        .args(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"]).arg(&wav)
        .status().await.context("No se pudo ejecutar ffmpeg (¿está instalado?)")?;
    anyhow::ensure!(status.success(), "ffmpeg no pudo leer el audio de {}", path.display());

    let output_base = temp.join("transcripcion");
    let status = tokio::process::Command::new(binary())
        .arg("-m").arg(model_path())
        .arg("-f").arg(&wav)
        .args(["-l", language, "-t", &threads(), "-otxt", "-np", "-of"]).arg(&output_base)
        .stdout(Stdio::null()).stderr(Stdio::null())
        .status().await.context("No se pudo ejecutar whisper-cli")?;
    anyhow::ensure!(status.success(), "whisper-cli no pudo transcribir el audio");
    let text = std::fs::read_to_string(output_base.with_extension("txt")).context("whisper-cli no generó la transcripción")?;
    Ok(clean_transcript(&text))
}

/// Une las líneas de Whisper en párrafos y quita marcas como [Música] o (aplausos).
pub fn clean_transcript(text: &str) -> String {
    let marker = regex::Regex::new(r"^\s*[\[\(][^\]\)]{1,40}[\]\)]\s*$").unwrap();
    text.lines().map(str::trim).filter(|l| !l.is_empty() && !marker.is_match(l)).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_whisper_output() {
        let raw = " Buenos días a todos.\n[Música]\n\n Empezamos la reunión.\n (aplausos) \n";
        assert_eq!(clean_transcript(raw), "Buenos días a todos.\nEmpezamos la reunión.");
    }

    #[test]
    fn paths_live_under_the_whisper_dir() {
        assert!(binary().starts_with(WHISPER_DIR));
        assert!(model_path().ends_with("models/ggml-small.bin"));
    }
}

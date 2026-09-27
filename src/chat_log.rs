//! Log de la sesión (chat_logs/): cada entrada lleva la hora, un título y su contenido.

use anyhow::Result;
use chrono::Local;
use std::io::Write;
use std::path::Path;

pub fn append(path: &Path, role: &str, content: &str) -> Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;

    let timestamp = Local::now().format("%H:%M:%S");
    writeln!(file, "[{}] {}:", timestamp, role)?;
    writeln!(file, "{}", content)?;
    writeln!(file, "---")?;
    Ok(())
}

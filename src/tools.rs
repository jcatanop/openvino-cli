use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;
use walkdir::WalkDir;

pub use crate::library::SEARCH_LIBRARY_TOOL;
pub use crate::skills::{ACTIVATE_SKILL_TOOL, READ_SKILL_FILE_TOOL, RUN_SKILL_SCRIPT_TOOL};
pub use crate::web_scraper::{READ_WEBPAGE_TOOL, WEB_SEARCH_TOOL};

const MAX_READ_CHARS: usize = 100_000;
const MAX_OUTPUT_CHARS: usize = 8_000;
const MAX_LISTED_FILES: usize = 300;
const COMMAND_TIMEOUT: Duration = Duration::from_secs(300);
const IGNORED_DIRS: [&str; 4] = [".git", "target", "node_modules", ".venv"];

/// Decide si una acción con efectos (escribir archivos, ejecutar comandos) puede realizarse.
pub trait Approver {
    fn approve(&mut self, description: &str) -> bool;
}

/// Carpeta de trabajo de los agentes. Ninguna herramienta puede leer ni escribir fuera de ella.
pub struct Workspace {
    root: PathBuf,
    /// Si está definido, solo se pueden escribir las rutas que acepta (con el mensaje de rechazo)
    write_guard: Option<(fn(&str) -> bool, &'static str)>,
}

impl Workspace {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root)
            .with_context(|| format!("No se pudo crear el workspace {}", root.display()))?;
        Ok(Self { root: root.canonicalize()?, write_guard: None })
    }

    /// Restringe qué archivos se pueden escribir (p. ej. el agente de pruebas solo escribe tests).
    pub fn with_write_guard(mut self, allowed: fn(&str) -> bool, message: &'static str) -> Self {
        self.write_guard = Some((allowed, message));
        self
    }

        pub fn root(&self) -> &Path {
        &self.root
    }

    /// Convierte una ruta relativa del modelo en una ruta dentro del workspace,
    /// rechazando rutas absolutas, `..` y enlaces simbólicos que apunten afuera.
    pub fn resolve(&self, relative: &str) -> Result<PathBuf> {
        let relative = relative.trim();
        let mut path = self.root.clone();
        for component in Path::new(relative).components() {
            match component {
                Component::Normal(part) => path.push(part),
                Component::CurDir => {}
                _ => bail!("Ruta no permitida: '{}'. Usa rutas relativas dentro del workspace.", relative),
            }
        }
        // Si la ruta (o su directorio más cercano existente) ya existe, verificar su destino real
        let existing = path.ancestors().find(|p| p.exists()).unwrap_or(&self.root);
        if !existing.canonicalize()?.starts_with(&self.root) {
            bail!("Ruta no permitida: '{}' apunta fuera del workspace.", relative);
        }
        Ok(path)
    }

    /// Archivos del workspace (rutas relativas, ordenadas), como máximo MAX_LISTED_FILES.
    /// El booleano indica si la lista se truncó.
    pub fn files(&self, relative: &str) -> Result<(Vec<String>, bool)> {
        let dir = self.resolve(relative)?;
        if !dir.is_dir() {
            bail!("'{}' no es un directorio", relative);
        }
        let mut files = Vec::new();
        let mut truncated = false;
        let walker = WalkDir::new(&dir).into_iter().filter_entry(|e| {
            !IGNORED_DIRS.contains(&e.file_name().to_string_lossy().as_ref())
        });
        for entry in walker.filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()) {
            if files.len() == MAX_LISTED_FILES {
                truncated = true;
                break;
            }
            files.push(entry.path().strip_prefix(&self.root)?.display().to_string());
        }
        files.sort();
        Ok((files, truncated))
    }

    fn list_files(&self, relative: &str) -> Result<String> {
        let (mut files, truncated) = self.files(relative)?;
        if files.is_empty() {
            return Ok("(directorio vacío)".to_string());
        }
        if truncated {
            files.push(format!("... (lista truncada a {} archivos)", MAX_LISTED_FILES));
        }
        Ok(files.join("\n"))
    }

    fn read_file(&self, relative: &str) -> Result<String> {
        let content = fs::read_to_string(self.resolve(relative)?)
            .with_context(|| format!("No se pudo leer '{}'", relative))?;
        Ok(truncate(&content, MAX_READ_CHARS))
    }

    fn write_file(&self, relative: &str, content: &str) -> Result<String> {
        let path = self.resolve(relative)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, content).with_context(|| format!("No se pudo escribir '{}'", relative))?;
        Ok(format!("Archivo '{}' guardado ({} bytes)", relative, content.len()))
    }

    async fn run_command(&self, command: &str) -> Result<String> {
        let mut child = tokio::process::Command::new("sh");
        child.arg("-c").arg(command).current_dir(&self.root).kill_on_drop(true);
        crate::data::apply_python_environment(&mut child);
        let child = child.output();
        let output = tokio::time::timeout(COMMAND_TIMEOUT, child)
            .await
            .map_err(|_| anyhow::anyhow!("El comando superó el límite de {} s", COMMAND_TIMEOUT.as_secs()))??;
        let text = format!(
            "Código de salida: {}\n--- stdout ---\n{}\n--- stderr ---\n{}",
            output.status.code().map_or("desconocido".to_string(), |c| c.to_string()),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        Ok(truncate(&text, MAX_OUTPUT_CHARS))
    }

    /// Ejecuta un comando de verificación (sin pedir confirmación: el llamante ya la pidió) y
    /// devuelve su código de salida y la salida combinada. Se conserva el FINAL de la salida,
    /// que es donde los compiladores y los tests muestran el error.
    pub async fn run_check(&self, command: &str, timeout: Duration, max_chars: usize) -> Result<(Option<i32>, String)> {
        let mut child = tokio::process::Command::new("sh");
        child.arg("-c").arg(command).current_dir(&self.root).kill_on_drop(true);
        crate::data::apply_python_environment(&mut child);
        let output = tokio::time::timeout(timeout, child.output())
            .await
            .map_err(|_| anyhow::anyhow!("'{}' superó el límite de {} s", command, timeout.as_secs()))??;
        let text = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        let total = text.chars().count();
        let tail = if total > max_chars {
            format!("[... {} caracteres anteriores omitidos]\n{}", total - max_chars, text.chars().skip(total - max_chars).collect::<String>())
        } else {
            text
        };
        Ok((output.status.code(), tail))
    }

    /// Ejecuta una herramienta pedida por el modelo. Los errores se devuelven como texto
    /// para que el modelo pueda corregirse en el siguiente paso.
    pub async fn execute(&self, name: &str, args: &Value, approver: &mut dyn Approver) -> String {
        match self.try_execute(name, args, approver).await {
            Ok(output) => output,
            Err(e) => format!("Error: {}", e),
        }
    }

    async fn try_execute(&self, name: &str, args: &Value, approver: &mut dyn Approver) -> Result<String> {
        let arg = |key: &str| -> Result<&str> {
            args.get(key)
                .and_then(|v| v.as_str())
                .with_context(|| format!("Falta el argumento '{}' para {}", key, name))
        };
        match name {
            "list_files" => self.list_files(args.get("path").and_then(|v| v.as_str()).unwrap_or(".")),
            "read_file" => self.read_file(arg("path")?),
            "write_file" => {
                let (path, content) = (arg("path")?, arg("content")?);
                if let Some((allowed, message)) = self.write_guard {
                    if !allowed(path) {
                        bail!("{} ('{}')", message, path);
                    }
                }
                let exists = self.resolve(path)?.exists();
                let description = format!(
                    "{} '{}' ({} líneas):\n{}",
                    if exists { "Sobrescribir" } else { "Crear" },
                    path,
                    content.lines().count(),
                    preview(content, 15),
                );
                if !approver.approve(&description) {
                    bail!("El usuario rechazó escribir '{}'", path);
                }
                self.write_file(path, content)
            }
            "run_command" => {
                let command = arg("command")?;
                if !approver.approve(&format!("Ejecutar en el workspace: {}", command)) {
                    bail!("El usuario rechazó ejecutar '{}'", command);
                }
                self.run_command(command).await
            }
            _ => bail!("Herramienta desconocida: '{}'", name),
        }
    }
}

/// Definiciones de las herramientas en el formato que espera Ollama.
pub fn definitions() -> Vec<Value> {
    let tool = |name: &str, description: &str, properties: Value, required: &[&str]| json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": { "type": "object", "properties": properties, "required": required },
        }
    });
    let mut all = vec![
        tool(
            "list_files",
            "Lista recursivamente los archivos de un directorio del workspace.",
            json!({ "path": { "type": "string", "description": "Directorio relativo al workspace, '.' para la raíz" } }),
            &[],
        ),
        tool(
            "read_file",
            "Lee el contenido de un archivo de texto del workspace.",
            json!({ "path": { "type": "string", "description": "Ruta relativa al workspace" } }),
            &["path"],
        ),
        tool(
            "write_file",
            "Crea o sobrescribe un archivo del workspace con el contenido completo indicado. Crea los directorios que falten.",
            json!({
                "path": { "type": "string", "description": "Ruta relativa al workspace" },
                "content": { "type": "string", "description": "Contenido completo del archivo" },
            }),
            &["path", "content"],
        ),
        tool(
            "run_command",
            "Ejecuta un comando de shell en la raíz del workspace (p. ej. compilar o ejecutar tests) y devuelve su salida.",
            json!({ "command": { "type": "string", "description": "Comando a ejecutar con sh -c" } }),
            &["command"],
        ),
        tool(
            REVIEW_TOOL,
            "Muestra cómo se ve un archivo (.svg, .html, .png o .jpg) a un revisor con visión y devuelve sus observaciones: textos superpuestos, elementos cortados, contraste, alineación. Úsalo para comprobar tu trabajo visual y luego corrige lo que indique.",
            json!({
                "path": { "type": "string", "description": "Ruta relativa al workspace del archivo a revisar" },
                "focus": { "type": "string", "description": "Opcional: qué debe revisar con especial atención" },
            }),
            &["path"],
        ),
        tool(
            WEB_SEARCH_TOOL,
            "Busca en internet (DuckDuckGo) y devuelve los primeros resultados con título, URL y resumen. Úsalo cuando necesites información que no conoces con seguridad o que puede haber cambiado: versiones recientes, APIs de librerías o frameworks, errores concretos.",
            json!({ "query": { "type": "string", "description": "Términos de búsqueda; en inglés suelen dar mejores resultados técnicos" } }),
            &["query"],
        ),
        tool(
            READ_WEBPAGE_TOOL,
            "Lee el texto de una página web pública (por ejemplo, un resultado de web_search o la documentación oficial de una librería). \
             Las páginas leídas se guardan en la biblioteca y las siguientes lecturas usan esa copia sin conectarse a internet.",
            json!({
                "url": { "type": "string", "description": "URL completa, empezando por http:// o https://" },
                "refresh": { "type": "boolean", "description": "true solo si el usuario pide explícitamente actualizar la página: la descarga de nuevo aunque esté en la biblioteca" },
            }),
            &["url"],
        ),
        tool(
            SEARCH_LIBRARY_TOOL,
            "Busca en la biblioteca local (documentos del usuario y páginas web guardadas en sesiones anteriores) y devuelve los fragmentos más relevantes con su origen. No usa internet.",
            json!({ "query": { "type": "string", "description": "Palabras clave; la búsqueda es por palabras exactas, usa los términos que aparecerían en el documento" } }),
            &["query"],
        ),
    ];
    all.extend(crate::skills::definitions());
    all
}

/// Herramienta de revisión visual; la ejecuta el agente porque necesita un modelo con visión.
pub const REVIEW_TOOL: &str = "review_visual";
pub const TOOL_NAMES: [&str; 11] = [
    "list_files", "read_file", "write_file", "run_command", REVIEW_TOOL, WEB_SEARCH_TOOL, READ_WEBPAGE_TOOL, SEARCH_LIBRARY_TOOL,
    ACTIVATE_SKILL_TOOL, READ_SKILL_FILE_TOOL, RUN_SKILL_SCRIPT_TOOL,
];

pub fn is_known_tool(name: &str) -> bool {
    TOOL_NAMES.contains(&name)
}

/// Definiciones de solo las herramientas indicadas.
pub fn definitions_for(allowed: &[String]) -> Vec<Value> {
    definitions()
        .into_iter()
        .filter(|d| d.pointer("/function/name").and_then(|n| n.as_str()).is_some_and(|n| allowed.iter().any(|a| a == n)))
        .collect()
}

fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        format!("{}\n... [truncado a {} caracteres]", text.chars().take(max_chars).collect::<String>(), max_chars)
    }
}

fn preview(text: &str, max_lines: usize) -> String {
    let mut lines: Vec<&str> = text.lines().take(max_lines).collect();
    if text.lines().count() > max_lines {
        lines.push("...");
    }
    lines.iter().map(|l| format!("    │ {}", l)).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Always(bool);
    impl Approver for Always {
        fn approve(&mut self, _: &str) -> bool { self.0 }
    }

    fn workspace(name: &str) -> Workspace {
        let dir = std::env::temp_dir().join(format!("ws_test_{}_{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        Workspace::new(dir).unwrap()
    }

    #[test]
    fn rejects_paths_outside_workspace() {
        let ws = workspace("paths");
        assert!(ws.resolve("../fuera.txt").is_err());
        assert!(ws.resolve("sub/../../fuera.txt").is_err());
        assert!(ws.resolve("/etc/passwd").is_err());
        assert!(ws.resolve("./src/main.rs").is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_pointing_outside() {
        let ws = workspace("symlink");
        std::os::unix::fs::symlink("/etc", ws.root().join("etc")).unwrap();
        assert!(ws.resolve("etc/passwd").is_err());
    }

    #[tokio::test]
    async fn writes_reads_and_lists_files() {
        let ws = workspace("rw");
        let out = ws.execute("write_file", &json!({ "path": "src/a.txt", "content": "hola" }), &mut Always(true)).await;
        assert!(out.contains("guardado"), "{}", out);
        assert_eq!(ws.execute("read_file", &json!({ "path": "src/a.txt" }), &mut Always(true)).await, "hola");
        assert_eq!(ws.execute("list_files", &json!({}), &mut Always(true)).await, "src/a.txt");
    }

    #[tokio::test]
    async fn respects_rejected_approval() {
        let ws = workspace("deny");
        let out = ws.execute("write_file", &json!({ "path": "a.txt", "content": "x" }), &mut Always(false)).await;
        assert!(out.starts_with("Error"), "{}", out);
        assert!(!ws.root().join("a.txt").exists());
        let out = ws.execute("run_command", &json!({ "command": "touch b.txt" }), &mut Always(false)).await;
        assert!(out.starts_with("Error"), "{}", out);
        assert!(!ws.root().join("b.txt").exists());
    }

    #[tokio::test]
    async fn runs_commands_inside_workspace() {
        let ws = workspace("cmd");
        let out = ws.execute("run_command", &json!({ "command": "pwd" }), &mut Always(true)).await;
        assert!(out.contains(ws.root().to_str().unwrap()), "{}", out);
        assert!(out.contains("Código de salida: 0"));
    }
}

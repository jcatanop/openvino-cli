//! Verificación de proyectos de /project: bucle pruebas → corrección → pruebas.
//!
//! La decisión de si el proyecto funciona la toma el PROGRAMA con el código de salida de las
//! comprobaciones estándar del tipo de proyecto (build, tests...), no el texto de un agente: un
//! modelo pequeño puede escribir "todo OK" sin haber compilado nada. El agente de pruebas escribe
//! y ejecuta tests, y su reporte también cuenta si declara fallos.

use anyhow::Result;
use colored::*;
use regex::Regex;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use walkdir::WalkDir;

use crate::agent::AgentsConfig;
use crate::ollama::OllamaClient;
use crate::tools::{Approver, Workspace};

/// npm install o una compilación pueden tardar bastante más que un comando normal
const CHECK_TIMEOUT: Duration = Duration::from_secs(900);
/// Final de la salida de cada comprobación que se conserva (donde aparecen los errores)
const CHECK_OUTPUT_CHARS: usize = 6_000;
const SKIPPED_DIRS: [&str; 9] = ["node_modules", "target", ".venv", "venv", "dist", "build", ".git", "__pycache__", crate::project_state::STATE_DIR];

#[derive(Debug, Clone, PartialEq)]
pub enum CheckKind {
    /// Comando de shell; pasa si termina con código 0
    Command(String),
    /// Falta el archivo que define el proyecto (siempre falla, con una explicación para el corrector)
    MissingManifest(String),
    /// Web estática: todos los archivos locales referenciados con src/href deben existir
    StaticLinks,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub name: String,
    pub kind: CheckKind,
}

#[derive(Debug, Clone)]
pub struct CheckResult {
    pub name: String,
    pub passed: bool,
    pub output: String,
}

fn skipped(entry: &walkdir::DirEntry) -> bool {
    entry.depth() > 0 && entry.file_type().is_dir()
        && SKIPPED_DIRS.contains(&entry.file_name().to_string_lossy().as_ref())
}

/// Carpeta (relativa a la raíz) del manifiesto más cercano a la raíz, hasta 2 niveles de profundidad.
fn find_manifest(root: &Path, name: &str) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = WalkDir::new(root).max_depth(3).into_iter().filter_entry(|e| !skipped(e))
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file() && e.file_name() == name)
        .filter_map(|e| e.path().parent().and_then(|p| p.strip_prefix(root).ok()).map(Path::to_path_buf))
        .collect();
    found.sort_by_key(|p| p.components().count());
    found.into_iter().next()
}

/// "cd <carpeta> && <comando>" si el manifiesto no está en la raíz.
fn in_dir(dir: &Path, command: &str) -> String {
    if dir.as_os_str().is_empty() { command.to_string() } else { format!("cd '{}' && {}", dir.display(), command) }
}

fn has_files(root: &Path, predicate: impl Fn(&Path) -> bool) -> bool {
    WalkDir::new(root).max_depth(4).into_iter().filter_entry(|e| !skipped(e)).filter_map(|e| e.ok())
        .any(|e| e.file_type().is_file() && predicate(e.path()))
}

/// Aserciones que siempre pasan (assert_eq!(1, 1), assert!(true), expect(true).toBe(true)...): son
/// plantillas que no prueban nada. Devuelve "archivo: aserción" de cada una.
pub fn trivial_assertions(root: &Path) -> Vec<String> {
    let always_true = Regex::new(r"assert!\(\s*true\s*\)|assertTrue\(\s*True\s*\)|\bassert\s+True\b|expect\(\s*true\s*\)\.toBe(Truthy)?\(\s*(true)?\s*\)").unwrap();
    let equal_pair = Regex::new(r"(?:assert_eq!|assertEqual|assert\.(?:strictEqual|equal|deepEqual)|assert_equal)\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)|expect\(\s*([^()]+?)\s*\)\.to(?:Be|Equal)\(\s*([^()]+?)\s*\)|\bassert\s+(\S+)\s*==\s*(\S+)\s*$").unwrap();
    let literal = Regex::new(r#"^(-?\d+(\.\d+)?|true|false|True|False|"[^"]*"|'[^']*')$"#).unwrap();
    let code_extensions = ["rs", "js", "jsx", "ts", "tsx", "mjs", "cjs", "py", "go"];
    let mut found = Vec::new();
    for entry in WalkDir::new(root).max_depth(5).into_iter().filter_entry(|e| !skipped(e)).filter_map(|e| e.ok()) {
        let path = entry.path();
        if !entry.file_type().is_file() || !path.extension().is_some_and(|e| code_extensions.contains(&e.to_string_lossy().as_ref())) {
            continue;
        }
        let relative = path.strip_prefix(root).unwrap_or(path).to_string_lossy().to_string();
        let Ok(text) = std::fs::read_to_string(path) else { continue };
        if !is_test_path(&relative) && !text.contains("#[test]") {
            continue;
        }
        for line in text.lines() {
            let trimmed = line.trim();
            let trivial = always_true.is_match(trimmed) || equal_pair.captures(trimmed).is_some_and(|c| {
                let pair = [(1, 2), (3, 4), (5, 6)].iter().find_map(|&(a, b)| Some((c.get(a)?.as_str(), c.get(b)?.as_str())));
                pair.is_some_and(|(a, b)| a == b && literal.is_match(a))
            });
            if trivial {
                found.push(format!("{}: {}", relative, trimmed));
            }
        }
    }
    found
}

const TRIVIAL_TESTS_MESSAGE: &str = "\nHay tests que no comprueban nada: son plantillas que pasan siempre. Cada test debe llamar al \
código del proyecto y comprobar su resultado (p. ej. sincronizar dos carpetas temporales y comprobar los archivos que quedan).";

/// Código fuente sin el archivo que define el proyecto: no se puede instalar, compilar ni probar.
fn missing_manifests(root: &Path) -> Vec<Check> {
    let with_extension = |extensions: &'static [&'static str]| move |p: &Path| {
        let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        p.extension().is_some_and(|e| extensions.contains(&e.to_string_lossy().as_ref())) && !name.ends_with(".d.ts")
    };
    let mut checks = Vec::new();
    let rules: [(&[&str], &str, &str); 3] = [
        (&["jsx", "tsx", "ts"], "package.json",
         "Hay archivos .jsx/.tsx/.ts pero no package.json: no se puede instalar ni compilar. Crea package.json con las \
          dependencias y los scripts \"build\" (y \"test\" si hay tests); en una app web, también index.html y el punto de \
          entrada (p. ej. src/main.jsx) y la configuración del empaquetador (p. ej. vite.config.js)."),
        (&["rs"], "Cargo.toml", "Hay archivos .rs pero no Cargo.toml: crea Cargo.toml con [package] (name, version, edition) y src/main.rs o src/lib.rs."),
        (&["go"], "go.mod", "Hay archivos .go pero no go.mod: créalo con 'module <nombre>' y la versión de Go."),
    ];
    for (extensions, manifest, explanation) in rules {
        if has_files(root, with_extension(extensions)) && find_manifest(root, manifest).is_none() {
            checks.push(Check { name: format!("Estructura del proyecto: falta {}", manifest), kind: CheckKind::MissingManifest(explanation.to_string()) });
        }
    }
    checks
}

/// Descripción de una comprobación para mostrarla o pedir confirmación.
pub fn describe_check(check: &Check) -> String {
    match &check.kind {
        CheckKind::Command(command) => format!("    $ {}", command),
        CheckKind::MissingManifest(_) | CheckKind::StaticLinks => format!("    {}", check.name),
    }
}

/// Resultado de run_checks para el modelo: qué pasa, qué falla y la salida literal de los fallos.
pub fn format_results_for_model(results: &[CheckResult]) -> String {
    let mut text = String::new();
    for r in results {
        text.push_str(&format!("{} {}\n", if r.passed { "PASA" } else { "FALLA" }, r.name));
    }
    let failures = failure_digest(results);
    if failures.is_empty() {
        text.push_str("\nTodas las comprobaciones pasan.");
    } else {
        let tail: String = failures.chars().rev().take(5_000).collect::<Vec<_>>().into_iter().rev().collect();
        text.push_str(&format!("\nSalida de lo que falla:\n{}", tail));
    }
    text
}

/// Comprobaciones estándar según el tipo de proyecto.
pub fn detect_checks(root: &Path) -> Vec<Check> {
    let mut checks = missing_manifests(root);
    let command = |name: &str, cmd: String| Check { name: name.to_string(), kind: CheckKind::Command(cmd) };

    if let Some(dir) = find_manifest(root, "package.json") {
        let scripts = std::fs::read_to_string(root.join(&dir).join("package.json")).ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|v| v.get("scripts").cloned())
            .unwrap_or_default();
        let script = |name: &str| scripts.get(name).and_then(|s| s.as_str()).map(String::from);
        let manifest = std::fs::read_to_string(root.join(&dir).join("package.json")).ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).unwrap_or_default();
        let has_dependencies = ["dependencies", "devDependencies"].iter()
            .any(|k| manifest.get(k).and_then(|d| d.as_object()).is_some_and(|d| !d.is_empty()));
        if has_dependencies && !root.join(&dir).join("node_modules").exists() {
            checks.push(command("Instalar dependencias (npm)", in_dir(&dir, "npm install --no-audit --no-fund")));
        }
        if script("build").is_some() {
            checks.push(command("Compilar (npm run build)", in_dir(&dir, "npm run build")));
        }
        if script("test").is_some_and(|t| !t.contains("no test specified")) {
            // CI=true: jest y vitest ejecutan una vez en lugar de quedarse vigilando cambios
            checks.push(command("Tests (npm test)", in_dir(&dir, "CI=true npm test")));
        }
    }
    if let Some(dir) = find_manifest(root, "Cargo.toml") {
        checks.push(command("Compilar (cargo build)", in_dir(&dir, "cargo build --quiet")));
        checks.push(command("Tests (cargo test)", in_dir(&dir, "cargo test --quiet")));
    }
    if let Some(dir) = find_manifest(root, "go.mod") {
        checks.push(command("Compilar (go build)", in_dir(&dir, "go build ./...")));
        checks.push(command("Tests (go test)", in_dir(&dir, "go test ./...")));
    }
    let is_python = |p: &Path| p.extension().is_some_and(|e| e == "py");
    if has_files(root, is_python) {
        checks.push(command("Sintaxis de Python", "python3 -m compileall -q -x '(node_modules|\\.venv|venv)' .".to_string()));
        let has_tests = has_files(root, |p| {
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            is_python(p) && (name.starts_with("test_") || name.ends_with("_test.py"))
        });
        if has_tests {
            checks.push(command("Tests de Python", "python3 -m pytest -q".to_string()));
        }
    }
    let is_html = |p: &Path| p.extension().is_some_and(|e| e == "html" || e == "htm");
    if has_files(root, is_html) && find_manifest(root, "package.json").is_none() {
        checks.push(Check { name: "Archivos enlazados en el HTML".into(), kind: CheckKind::StaticLinks });
    }
    checks
}

/// Referencias locales (src/href) de los HTML que apuntan a archivos que no existen.
pub fn missing_static_references(root: &Path) -> Vec<String> {
    let attribute = Regex::new(r#"(?i)\b(?:src|href)\s*=\s*["']([^"'#?]+)"#).unwrap();
    let mut problems = Vec::new();
    for entry in WalkDir::new(root).max_depth(4).into_iter().filter_entry(|e| !skipped(e)).filter_map(|e| e.ok()) {
        let path = entry.path();
        if !entry.file_type().is_file() || !path.extension().is_some_and(|e| e == "html" || e == "htm") {
            continue;
        }
        let Ok(html) = std::fs::read_to_string(path) else { continue };
        let base = path.parent().unwrap_or(root);
        for capture in attribute.captures_iter(&html) {
            let reference = capture[1].trim();
            let external = ["http:", "https:", "//", "mailto:", "tel:", "data:", "javascript:"].iter()
                .any(|p| reference.to_lowercase().starts_with(p));
            if reference.is_empty() || external {
                continue;
            }
            let target = match reference.strip_prefix('/') {
                Some(from_root) => root.join(from_root),
                None => base.join(reference),
            };
            if !target.exists() {
                let page = path.strip_prefix(root).unwrap_or(path).display();
                problems.push(format!("{} referencia '{}', que no existe", page, reference));
            }
        }
    }
    problems
}

/// Ejecuta las comprobaciones en la carpeta del proyecto.
const NO_TESTS_MESSAGE: &str = "\nNo se ejecutó ningún test. Escribe tests que comprueben el comportamiento pedido \
(en Rust: un módulo #[cfg(test)] en src/lib.rs o archivos en tests/ que usen las funciones públicas de src/lib.rs).";

/// La salida de un runner de tests indica que no había ningún test (cargo test, go test, unittest).
fn ran_no_tests(output: &str) -> bool {
    let counted = Regex::new(r"test result: \w+\. (\d+) passed; (\d+) failed").unwrap();
    let totals: Vec<u64> = counted.captures_iter(output).map(|c| c[1].parse::<u64>().unwrap_or(0) + c[2].parse::<u64>().unwrap_or(0)).collect();
    if !totals.is_empty() {
        return totals.iter().sum::<u64>() == 0;
    }
    let go_without_tests = output.contains("[no test files]") && !output.lines().any(|l| l.starts_with("ok "));
    go_without_tests || output.contains("Ran 0 tests")
}

/// Extracto de las hojas de referencia que recibe el corrector
const REFERENCE_NOTES_CHARS: usize = 4_000;

pub async fn run_checks(workspace: &Workspace, checks: &[Check]) -> Vec<CheckResult> {
    let mut results = Vec::new();
    for check in checks {
        let started = Instant::now();
        let result = match &check.kind {
            CheckKind::StaticLinks => {
                let problems = missing_static_references(workspace.root());
                CheckResult { name: check.name.clone(), passed: problems.is_empty(), output: problems.join("\n") }
            }
            CheckKind::MissingManifest(explanation) => CheckResult { name: check.name.clone(), passed: false, output: explanation.clone() },
            CheckKind::Command(command) => {
                let mut command = command.clone();
                // Sin pytest instalado, los tests se ejecutan con unittest (biblioteca estándar)
                if command.starts_with("python3 -m pytest")
                    && !workspace.run_check("python3 -c 'import pytest'", CHECK_TIMEOUT, 100).await.is_ok_and(|(code, _)| code == Some(0)) {
                    command = "python3 -m unittest discover -q".to_string();
                }
                println!("{}", format!("   $ {}", command).bright_black());
                match workspace.run_check(&command, CHECK_TIMEOUT, CHECK_OUTPUT_CHARS).await {
                    Ok((code, output)) => {
                        // Un runner sin ningún test termina bien, pero no demuestra que el programa funcione
                        let no_tests = code == Some(0) && ran_no_tests(&output);
                        // Tests que pasan porque no prueban nada tampoco demuestran que el programa funcione
                        let trivial = if code == Some(0) && !no_tests && check.name.starts_with("Tests") {
                            trivial_assertions(workspace.root())
                        } else {
                            Vec::new()
                        };
                        let note = if no_tests {
                            NO_TESTS_MESSAGE.to_string()
                        } else if !trivial.is_empty() {
                            format!("{}\n{}", TRIVIAL_TESTS_MESSAGE, trivial.join("\n"))
                        } else {
                            String::new()
                        };
                        CheckResult {
                            name: check.name.clone(),
                            passed: code == Some(0) && !no_tests && trivial.is_empty(),
                            output: format!("$ {}\n(código de salida: {})\n{}{}", command, code.map_or("desconocido".into(), |c| c.to_string()),
                                            output, note),
                        }
                    }
                    Err(e) => CheckResult { name: check.name.clone(), passed: false, output: format!("$ {}\n{:#}", command, e) },
                }
            }
        };
        let icon = if result.passed { "✅" } else { "❌" };
        println!("{}", format!("   {} {} ({} s)", icon, result.name, started.elapsed().as_secs()).bright_white());
        let failed_install = !result.passed && result.name.starts_with("Instalar");
        results.push(result);
        // Sin dependencias no tiene sentido compilar ni probar
        if failed_install {
            break;
        }
    }
    results
}

/// Comandos que crean proyectos nuevos: los agentes de verificación trabajan sobre el proyecto
/// existente (en una prueba real, el agente de pruebas intentó crear una app React desde cero).
pub fn project_generator(command: &str) -> Option<&'static str> {
    let pattern = Regex::new(r"(?i)\b(create-react-app|create-next-app|(npm|yarn|pnpm|bun)\s+(create|init)|npx\s+create-|cargo\s+(new|init)|django-admin\s+startproject|rails\s+new|go\s+mod\s+init)\b").unwrap();
    pattern.is_match(command).then_some(
        "Los agentes de verificación no crean proyectos nuevos: trabajan sobre el proyecto existente. \
         Si falta la estructura del proyecto (package.json, Cargo.toml...), repórtalo o créala escribiendo sus archivos con write_file")
}

/// Rutas que el agente de pruebas puede escribir: solo archivos de tests. Así no "arregla" el
/// código de producción (en una prueba real lo hizo y lo rompió); eso es trabajo del corrector.
/// Lenguaje de un archivo de código o de un manifiesto. None para lo que no es código
/// (HTML, CSS, SVG, Markdown, datos...).
fn language_of(path: &Path) -> Option<&'static str> {
    let name = path.file_name()?.to_string_lossy().to_lowercase();
    let by_name = match name.as_str() {
        "cargo.toml" | "cargo.lock" => Some("Rust"),
        "go.mod" | "go.sum" => Some("Go"),
        "package.json" | "package-lock.json" | "tsconfig.json" => Some("JavaScript/TypeScript"),
        "pyproject.toml" | "setup.py" | "requirements.txt" => Some("Python"),
        "pom.xml" | "build.gradle" | "build.gradle.kts" => Some("Java/Kotlin"),
        _ => None,
    };
    by_name.or_else(|| match path.extension()?.to_string_lossy().to_lowercase().as_str() {
        "rs" => Some("Rust"),
        "go" => Some("Go"),
        "py" => Some("Python"),
        "js" | "mjs" | "cjs" | "jsx" | "ts" | "tsx" => Some("JavaScript/TypeScript"),
        "java" | "kt" | "kts" => Some("Java/Kotlin"),
        "c" | "h" | "cpp" | "hpp" | "cc" => Some("C/C++"),
        "rb" => Some("Ruby"),
        "php" => Some("PHP"),
        "cs" => Some("C#"),
        "swift" => Some("Swift"),
        _ => None,
    })
}

/// Lenguajes que usa el proyecto, según sus archivos de código y manifiestos.
pub fn project_languages(root: &Path) -> HashSet<&'static str> {
    WalkDir::new(root).max_depth(6).into_iter().filter_entry(|e| !skipped(e)).filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .filter_map(|e| language_of(e.path()))
        .collect()
}

/// Regla de escritura para la verificación: no se pueden crear archivos de lenguajes que el
/// proyecto no usa (ni sus manifiestos).
pub fn same_languages(languages: HashSet<&'static str>) -> impl Fn(&str) -> Option<String> + Send + Sync + 'static {
    move |path| {
        let language = language_of(Path::new(path.trim()))?;
        if languages.contains(language) {
            return None;
        }
        let used = if languages.is_empty() {
            "ningún lenguaje de programación".to_string()
        } else {
            let mut list: Vec<&str> = languages.iter().copied().collect();
            list.sort();
            list.join(", ")
        };
        Some(format!("El proyecto usa {} y la verificación no puede añadir {}: comprueba el proyecto con lo que ya tiene, \
                      o informa de que no hay nada que comprobar", used, language))
    }
}

pub fn is_test_path(path: &str) -> bool {
    let path = path.trim().trim_start_matches("./").to_lowercase();
    let in_test_dir = path.split('/').any(|part| matches!(part, "test" | "tests" | "__tests__" | "spec" | "specs"));
    let file = path.rsplit('/').next().unwrap_or("");
    let test_name = file.starts_with("test_") || file.contains(".test.") || file.contains(".spec.")
        || file.contains("_test.") || file.starts_with("test.");
    in_test_dir || test_name
}

pub const TESTS_ONLY_MESSAGE: &str = "El agente de pruebas solo puede escribir archivos de tests (test/, tests/, __tests__/, \
*.test.*, *.spec.*, test_*.py, *_test.*). No modifiques el código de producción: reporta el fallo y el corrector lo arreglará";

/// Estado declarado por el agente de pruebas ("ESTADO: OK" o "ESTADO: FALLOS").
pub fn reported_status(report: &str) -> Option<bool> {
    // Los modelos no siempre copian la palabra exacta: "FALLO", "FALLA", "FALLAS"
    let line = Regex::new(r"(?im)^\W*ESTADO\W*:\W*(OK|FALL[OA]S?)\b").unwrap();
    line.captures(report).map(|c| c[1].eq_ignore_ascii_case("OK"))
}

/// Resumen de las comprobaciones que fallaron, con su salida literal, para el agente corrector.
pub fn failure_digest(results: &[CheckResult]) -> String {
    results.iter().filter(|r| !r.passed)
        .map(|r| format!("### {}\n{}", r.name, r.output.trim()))
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[derive(Debug, Clone, PartialEq)]
pub enum VerificationStatus {
    /// Pasó todas las comprobaciones
    Passed,
    /// Sigue fallando tras agotar los ciclos
    Failed,
    /// No se encontró nada que comprobar (ni comprobaciones ni reporte del agente de pruebas)
    Unverifiable,
    /// El usuario no permitió ejecutar las comprobaciones
    Skipped,
}

pub struct VerificationOutcome {
    pub status: VerificationStatus,
    pub cycles: usize,
    pub checks: Vec<String>,
    pub last_failure: Option<String>,
}

fn verification_briefing(description: &str, files: &str, team: &str, checks: &[Check], cycle: usize, last_fix: Option<&str>) -> String {
    let planned: Vec<String> = checks.iter().map(|c| match &c.kind {
        CheckKind::Command(cmd) => format!("- {}: {}", c.name, cmd),
        CheckKind::StaticLinks | CheckKind::MissingManifest(_) => format!("- {}", c.name),
    }).collect();
    let checks_text = if planned.is_empty() { "(no se detectó ningún tipo de proyecto conocido)".to_string() } else { planned.join("\n") };
    let focus = match last_fix {
        None => "Comprueba si el proyecto funciona. Si no tiene tests, escribe una suite mínima con el framework que el \
                 propio proyecto ya usa (o con la biblioteca estándar de su lenguaje) y ejecútala. No añadas otro lenguaje: \
                 si el proyecto no tiene código que se pueda probar (por ejemplo, una web solo con HTML y CSS), dilo en tu \
                 reporte en lugar de crear un programa para probarlo.".to_string(),
        Some(fix) => format!("El corrector acaba de aplicar estos cambios:\n{}\n\nVuelve a ejecutar las pruebas y reporta el \
                              resultado; escribe tests nuevos solo si faltan.", fix),
    };
    format!(
        "Proyecto que se acaba de desarrollar (verificación, ciclo {}):\n{}\n\nArchivos del proyecto:\n{}\n\n{}\
         El programa ejecutará además estas comprobaciones y decidirá con su código de salida:\n{}\n\n{}",
        cycle, description, files, team_section(team), checks_text, focus
    )
}

/// Sección con el handoff del equipo (vacía si no lo hay, p. ej. fuera de /project).
fn team_section(team: &str) -> String {
    if team.trim().is_empty() {
        String::new()
    } else {
        format!("Trabajo del equipo (archivos que tocó cada agente, sus decisiones y lo que dejó pendiente):\n{}\n", team)
    }
}

fn fixer_briefing(description: &str, files: &str, team: &str, digest: &str, tests_report: &str, cycle: usize, max: usize) -> String {
    format!(
        "Proyecto:\n{}\n\nArchivos del proyecto:\n{}\n\n{}El proyecto NO pasa la verificación (ciclo {} de {}).\n\n\
         SALIDA LITERAL DE LAS COMPROBACIONES QUE FALLAN:\n{}\n\nREPORTE DEL AGENTE DE PRUEBAS:\n{}\n\n\
         Encuentra la causa raíz y corrígela con el cambio mínimo. Lee los archivos antes de modificarlos. \
         Después ejecuta el comando que fallaba para comprobar que ahora funciona.",
        description, files, team_section(team), cycle, max,
        if digest.is_empty() { "(ninguna: fallan los tests escritos por el agente de pruebas)" } else { digest },
        tests_report.chars().take(4_000).collect::<String>()
    )
}

/// Bucle de verificación: pruebas → (si fallan) corrección → pruebas, hasta max_cycles ciclos.
pub async fn verify_project(
    client: &OllamaClient,
    config: &AgentsConfig,
    default_model: &str,
    workspace: &Workspace,
    description: &str,
    team: &[crate::handoff::Handoff],
    approver: &mut dyn Approver,
    log_file: Option<&Path>,
) -> Result<VerificationOutcome> {
    let team = crate::handoff::render_all(team);
    let settings = &config.verification;
    let tests_agent = config.agents.iter().find(|a| a.id == settings.tests_agent);
    let fixer_agent = config.agents.iter().find(|a| a.id == settings.fixer_agent);
    let mut approved_checks = false;
    // La verificación no puede cambiar el lenguaje del proyecto: con una web sin nada que comprobar,
    // los modelos llegaron a crear Cargo.toml y tests en Rust para "verificarla"
    let languages = project_languages(workspace.root());
    let mut last_fix: Option<String> = None;
    let mut outcome = VerificationOutcome { status: VerificationStatus::Unverifiable, cycles: 0, checks: Vec::new(), last_failure: None };

    for cycle in 1..=settings.max_cycles {
        outcome.cycles = cycle;
        println!("\n{}", format!("━━━ VERIFICACIÓN · CICLO {}/{} ━━━", cycle, settings.max_cycles).bright_yellow().bold());
        let files = workspace.execute("list_files", &serde_json::json!({}), approver).await;
        let checks = detect_checks(workspace.root());

        // 1. El agente de pruebas escribe o ejecuta los tests
        let mut tests_report = String::new();
        if let Some(agent) = tests_agent {
            let model = agent.model.as_deref().unwrap_or(default_model);
            println!("{}", format!("🧪 {} ({})", agent.name, model).bright_green());
            let mut briefing = verification_briefing(description, &files, &team, &checks, cycle, last_fix.as_deref());
            let references = crate::orchestrator::reference_files(workspace.root());
            if !references.is_empty() {
                briefing.push_str(&format!("\n\nDocumentación de referencia de las tecnologías del proyecto (léela si los tests \
                    usan esas APIs): {}", references.join(", ")));
            }
            let tests_workspace = Workspace::new(workspace.root())?
                .with_write_guard(is_test_path, TESTS_ONLY_MESSAGE)
                .with_write_check(same_languages(languages.clone()))
                .with_command_guard(project_generator);
            match agent.run(client, model, &tests_workspace, &briefing, config.vision.as_ref(), approver, log_file).await {
                Ok(report) => {
                    println!("{}", report.trim().bright_white());
                    tests_report = report;
                }
                Err(e) => println!("{}", format!("⚠️  El agente de pruebas no terminó: {:#}", e).bright_yellow()),
            }
        }
        // El agente pudo añadir tests o scripts: se vuelven a detectar las comprobaciones
        let checks = detect_checks(workspace.root());
        outcome.checks = checks.iter().map(|c| c.name.clone()).collect();

        // 2. El programa ejecuta las comprobaciones y decide con el código de salida
        let mut results = Vec::new();
        if !checks.is_empty() {
            if !approved_checks {
                let list: Vec<String> = checks.iter().map(describe_check).collect();
                approved_checks = approver.approve(&format!("Verificación: ejecutar las comprobaciones del proyecto\n{}", list.join("\n")));
                if !approved_checks {
                    outcome.status = VerificationStatus::Skipped;
                    return Ok(outcome);
                }
            }
            println!("{}", "🔎 Comprobaciones del programa:".bright_green());
            results = run_checks(workspace, &checks).await;
        }
        let reported = reported_status(&tests_report);
        if results.is_empty() && reported.is_none() {
            outcome.status = VerificationStatus::Unverifiable;
            return Ok(outcome);
        }
        let checks_pass = results.iter().all(|r| r.passed);
        if checks_pass && reported != Some(false) {
            outcome.status = VerificationStatus::Passed;
            outcome.last_failure = None;
            return Ok(outcome);
        }
        let digest = failure_digest(&results);
        outcome.status = VerificationStatus::Failed;
        outcome.last_failure = Some(if digest.is_empty() { tests_report.clone() } else { digest.clone() });
        if let Some(path) = log_file {
            let _ = crate::chat_log::append(path, &format!("Verificación · ciclo {} · fallos", cycle), outcome.last_failure.as_deref().unwrap_or(""));
        }

        // 3. Si quedan ciclos, el corrector arregla los fallos
        if cycle == settings.max_cycles {
            break;
        }
        let Some(fixer) = fixer_agent else {
            println!("{}", format!("⚠️  No hay agente '{}' para corregir los fallos.", settings.fixer_agent).bright_yellow());
            break;
        };
        let model = fixer.model.as_deref().unwrap_or(default_model);
        println!("\n{}", format!("🛠️  {} ({})", fixer.name, model).bright_green());
        let mut briefing = fixer_briefing(description, &files, &team, &digest, &tests_report, cycle, settings.max_cycles);
        // Si el fallo viene de usar mal una API, el corrector necesita la API real, no la que recuerda
        if let Some(notes) = crate::orchestrator::reference_notes(workspace.root(), REFERENCE_NOTES_CHARS) {
            briefing.push_str(&format!("\n\nDOCUMENTACIÓN DE REFERENCIA (escrita al investigar las tecnologías del proyecto; \
                síguela si el fallo tiene que ver con estas APIs):\n{}", notes));
        }
        let fixer_workspace = Workspace::new(workspace.root())?
            .with_command_guard(project_generator)
            .with_write_check(same_languages(languages.clone()));
        let mut fixed_files = Vec::new();
        let result = fixer.run_tracked(client, model, &fixer_workspace, &briefing, config.vision.as_ref(), approver, log_file, crate::agent::RunOptions { require_files: false, handoff_report: true, require_tool_use: false }, &mut fixed_files).await;
        match &result {
            Ok(summary) => println!("{}", summary.trim().bright_white()),
            Err(e) => println!("{}", format!("⚠️  El corrector no terminó: {:#}", e).bright_yellow()),
        }
        // El agente de pruebas recibe el handoff del corrector: qué archivos tocó y qué dejó pendiente
        let handoff = crate::handoff::Handoff::new(&fixer.name, &format!("Corregir los fallos del ciclo {}", cycle), &result, fixed_files);
        if let Some(path) = log_file {
            let _ = crate::chat_log::append(path, &format!("Handoff · {}", fixer.name), &handoff.render());
        }
        last_fix = Some(handoff.render());
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_cannot_add_another_language() {
        // Caso real: web estática sin index.html; la verificación creó Cargo.toml y tests en Rust
        let dir = project("lenguajes_web", &[("design/logo.svg", "<svg/>"), ("styles.css", "body{}"), ("src/carta.txt", "Pizza")]);
        let languages = project_languages(&dir);
        assert!(languages.is_empty(), "{:?}", languages);
        let check = same_languages(languages);
        assert!(check("Cargo.toml").unwrap().contains("no puede añadir Rust"));
        assert!(check("tests/carta_test.rs").is_some());
        assert!(check("test_carta.py").is_some());
        assert!(check("index.html").is_none() && check("styles.css").is_none(), "lo que no es código se puede escribir");

        let dir = project("lenguajes_js", &[("index.html", "<p>"), ("script.js", "let x = 1;")]);
        let check = same_languages(project_languages(&dir));
        assert!(check("tests/script.test.js").is_none() && check("package.json").is_none());
        assert!(check("tests/test_script.py").unwrap().contains("JavaScript/TypeScript"));
    }

    fn project(name: &str, files: &[(&str, &str)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("verify_test_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (path, content) in files {
            let full = dir.join(path);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(full, content).unwrap();
        }
        dir
    }

    fn commands(checks: &[Check]) -> Vec<String> {
        checks.iter().map(|c| match &c.kind { CheckKind::Command(cmd) => cmd.clone(), CheckKind::StaticLinks => "enlaces".into(), CheckKind::MissingManifest(_) => "falta manifiesto".into() }).collect()
    }

    #[test]
    fn test_agent_may_only_write_test_files() {
        for ok in ["test/total.test.js", "tests/test_calc.py", "src/__tests__/App.jsx", "src/App.spec.ts", "pkg/calc_test.go", "./test_x.py"] {
            assert!(is_test_path(ok), "{} debería permitirse", ok);
        }
        for no in ["src/total.js", "package.json", "src/App.jsx", "latest/index.js", "contest.py"] {
            assert!(!is_test_path(no), "{} no debería permitirse", no);
        }
    }

    #[tokio::test]
    async fn guarded_workspace_rejects_production_writes() {
        let dir = project("guard", &[("src/total.js", "x")]);
        let workspace = Workspace::new(&dir).unwrap().with_write_guard(is_test_path, TESTS_ONLY_MESSAGE);
        struct Yes;
        impl Approver for Yes { fn approve(&mut self, _: &str) -> bool { true } }
        let denied = workspace.execute("write_file", &serde_json::json!({"path": "src/total.js", "content": "y"}), &mut Yes).await;
        assert!(denied.starts_with("Error: El agente de pruebas solo puede escribir"), "{}", denied);
        assert_eq!(std::fs::read_to_string(dir.join("src/total.js")).unwrap(), "x");
        let allowed = workspace.execute("write_file", &serde_json::json!({"path": "test/a.test.js", "content": "ok"}), &mut Yes).await;
        assert!(allowed.contains("guardado"), "{}", allowed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_node_project_in_a_subfolder() {
        let dir = project("node", &[("app/package.json", r#"{"scripts":{"dev":"vite","build":"vite build","test":"vitest"},"dependencies":{"react":"^19.0.0"}}"#), ("app/src/main.jsx", "")]);
        assert_eq!(commands(&detect_checks(&dir)), vec![
            "cd 'app' && npm install --no-audit --no-fund",
            "cd 'app' && npm run build",
            "cd 'app' && CI=true npm test",
        ]);
        std::fs::create_dir_all(dir.join("app/node_modules/react")).unwrap();
        std::fs::write(dir.join("app/package.json"), r#"{"scripts":{"build":"vite build","test":"echo \"Error: no test specified\" && exit 1"},"dependencies":{"react":"^19.0.0"}}"#).unwrap();
        assert_eq!(commands(&detect_checks(&dir)), vec!["cd 'app' && npm run build"], "sin reinstalar ni el test por defecto de npm");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_rust_python_and_static_sites() {
        let rust = project("rust", &[("Cargo.toml", "[package]"), ("src/main.rs", "fn main(){}")]);
        assert_eq!(commands(&detect_checks(&rust)), vec!["cargo build --quiet", "cargo test --quiet"]);
        let python = project("py", &[("calc.py", "x=1"), ("tests/test_calc.py", "")]);
        let found = commands(&detect_checks(&python));
        assert!(found[0].starts_with("python3 -m compileall") && found[1] == "python3 -m pytest -q");
        let web = project("web", &[("index.html", "<link href='css/estilos.css'>")]);
        assert_eq!(commands(&detect_checks(&web)), vec!["enlaces"]);
        assert!(detect_checks(&project("vacio", &[("notas.md", "hola")])).is_empty());
        for d in [rust, python, web] { let _ = std::fs::remove_dir_all(d); }
    }

    #[test]
    fn source_without_manifest_fails_with_an_explanation() {
        let react = project("no_manifest", &[("src/App.jsx", "export default 1"), ("src/types.d.ts", "")]);
        let checks = detect_checks(&react);
        assert!(matches!(&checks[0].kind, CheckKind::MissingManifest(text) if text.contains("package.json")), "{:?}", checks);
        let rust = project("no_cargo", &[("src/main.rs", "fn main(){}")]);
        assert!(detect_checks(&rust).iter().any(|c| c.name.contains("Cargo.toml")));
        let only_types = project("only_types", &[("types.d.ts", ""), ("index.html", "<html></html>")]);
        assert!(!detect_checks(&only_types).iter().any(|c| matches!(c.kind, CheckKind::MissingManifest(_))));
        let complete = project("with_cargo", &[("Cargo.toml", "[package]"), ("src/main.rs", "fn main(){}")]);
        assert!(!detect_checks(&complete).iter().any(|c| matches!(c.kind, CheckKind::MissingManifest(_))));
    }

    #[test]
    fn a_run_without_tests_is_not_a_pass() {
        assert!(ran_no_tests("running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored\n\nrunning 0 tests\ntest result: ok. 0 passed; 0 failed;"));
        assert!(!ran_no_tests("running 0 tests\ntest result: ok. 0 passed; 0 failed;\nrunning 3 tests\ntest result: ok. 3 passed; 0 failed;"));
        assert!(ran_no_tests("?   \tsync\t[no test files]"));
        assert!(!ran_no_tests("?   \tsync/cmd\t[no test files]\nok  \tsync\t0.01s"));
        assert!(ran_no_tests("----\nRan 0 tests in 0.000s\n\nOK"));
        assert!(!ran_no_tests("Ran 4 tests in 0.01s\n\nOK"));
    }

    #[tokio::test]
    async fn empty_test_suites_fail_the_check() {
        let dir = project("empty_suite", &[]);
        let ws = Workspace::new(&dir).unwrap();
        let checks = [Check { name: "Tests".into(), kind: CheckKind::Command("echo 'test result: ok. 0 passed; 0 failed; 0 ignored'".into()) }];
        let results = run_checks(&ws, &checks).await;
        assert!(!results[0].passed && results[0].output.contains("ningún test"));
    }

    #[test]
    fn finds_placeholder_assertions() {
        let dir = project("trivial", &[
            ("tests/sync_tests.rs", "#[test]\nfn t() {\n    assert_eq!(1, 1); // siempre pasa\n    assert!(true);\n}"),
            ("src/lib.rs", "pub fn f() -> i32 { 1 }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn ok() { assert_eq!(super::f(), 1); assert_eq!(x, x); }\n}"),
            ("test/app.test.js", "expect(true).toBe(true);\nexpect(total([1])).toBe(1);\nassert.strictEqual('a', 'a');"),
            ("test_app.py", "def test_a():\n    assert True\n    assert suma(1, 1) == 2\n    self.assertEqual(3, 3)"),
            ("src/main.rs", "fn main() { assert_eq!(1, 1); }"),
        ]);
        let mut found = trivial_assertions(&dir);
        found.sort();
        assert_eq!(found, vec![
            "test/app.test.js: assert.strictEqual('a', 'a');",
            "test/app.test.js: expect(true).toBe(true);",
            "test_app.py: assert True",
            "test_app.py: self.assertEqual(3, 3)",
            "tests/sync_tests.rs: assert!(true);",
            "tests/sync_tests.rs: assert_eq!(1, 1); // siempre pasa",
        ]);
    }

    #[test]
    fn verification_agents_may_not_generate_projects() {
        for command in ["npx create-react-app@latest .", "npm create vite@latest app", "npm init -y", "cargo new sync", "yarn create next-app"] {
            assert!(project_generator(command).is_some(), "{}", command);
        }
        for command in ["npm install", "cargo test", "npm run build", "cargo run -- --help"] {
            assert!(project_generator(command).is_none(), "{}", command);
        }
    }

    #[test]
    fn finds_missing_local_references() {
        let dir = project("links", &[
            ("index.html", r##"<link href="css/estilos.css"><img src="assets/logo.svg"><a href="https://ejemplo.com">x</a><a href="#arriba">y</a><script src="/js/app.js"></script>"##),
            ("css/estilos.css", "body{}"),
        ]);
        assert_eq!(missing_static_references(&dir), vec![
            "index.html referencia 'assets/logo.svg', que no existe",
            "index.html referencia '/js/app.js', que no existe",
        ]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_the_status_reported_by_the_tests_agent() {
        assert_eq!(reported_status("Resumen\nESTADO: OK\nTESTS: 3/3"), Some(true));
        assert_eq!(reported_status("**ESTADO:** FALLOS\nTESTS: 1/3"), Some(false));
        // Respuesta real de qwen2.5-coder:7b
        assert_eq!(reported_status("ESTADO: FALLO\nTESTS: 0/0"), Some(false));
        assert_eq!(reported_status("ESTADO: Falla"), Some(false));
        assert_eq!(reported_status("ESTADO: OKAY"), None);
        assert_eq!(reported_status("Todo parece bien"), None);
    }

    #[tokio::test]
    async fn runs_checks_and_keeps_the_end_of_the_output() {
        let dir = project("run", &[("index.html", "<img src='falta.png'>")]);
        let workspace = Workspace::new(&dir).unwrap();
        let checks = vec![
            Check { name: "falla".into(), kind: CheckKind::Command("for i in $(seq 1 3000); do echo linea$i; done; echo ERROR FINAL >&2; exit 2".into()) },
            Check { name: "pasa".into(), kind: CheckKind::Command("true".into()) },
            Check { name: "enlaces".into(), kind: CheckKind::StaticLinks },
        ];
        let results = run_checks(&workspace, &checks).await;
        assert!(!results[0].passed && results[1].passed && !results[2].passed);
        assert!(results[0].output.contains("código de salida: 2") && results[0].output.trim_end().ends_with("ERROR FINAL"));
        assert!(failure_digest(&results).contains("### enlaces\nindex.html referencia 'falta.png'"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Preparación de datos para /data: lee CSV, hojas de cálculo (xlsx, xls, ods) y extractos
//! bancarios OFX/QFX, los convierte en CSV limpios y calcula un perfil de cada tabla (columnas,
//! tipos, totales y filas de ejemplo) para que el agente analista sepa qué datos tiene.

use anyhow::{bail, Context, Result};
use regex::Regex;
use std::path::{Path, PathBuf};

pub const DATA_DIR: &str = "data";
/// Entorno de Python del programa para el análisis (pandas y matplotlib), creado con /data setup
pub const VENV_DIR: &str = "./.venv-data";
const PROFILE_SAMPLE_ROWS: usize = 5;

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub name: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
    /// Información adicional (p. ej. cuenta, moneda y saldo de un extracto OFX)
    pub notes: Vec<String>,
}

/// Lee un archivo de datos y devuelve sus tablas (una por hoja en las hojas de cálculo).
pub fn load(path: &Path) -> Result<Vec<Table>> {
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "datos".into());
    let extension = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    match extension.as_str() {
        "csv" | "tsv" | "txt" => Ok(vec![load_csv(path, &stem)?]),
        "xlsx" | "xlsm" | "xls" | "ods" => load_spreadsheet(path, &stem),
        "ofx" | "qfx" => Ok(vec![parse_ofx(&read_text_any_encoding(path)?, &stem)?]),
        _ => bail!("Formato no admitido: .{} (admitidos: csv, tsv, xlsx, xls, ods, ofx, qfx)", extension),
    }
}

/// OFX antiguos suelen venir en Windows-1252/Latin-1; si no es UTF-8, se decodifica como Latin-1.
fn read_text_any_encoding(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(String::from_utf8(bytes.clone()).unwrap_or_else(|_| bytes.iter().map(|&b| b as char).collect()))
}

/// Separador más probable según la primera línea: coma, punto y coma o tabulador.
fn detect_delimiter(first_line: &str) -> u8 {
    [b';', b'\t', b','].into_iter()
        .max_by_key(|d| first_line.bytes().filter(|b| b == d).count())
        .filter(|d| first_line.bytes().any(|b| b == *d))
        .unwrap_or(b',')
}

fn load_csv(path: &Path, name: &str) -> Result<Table> {
    let text = read_text_any_encoding(path)?;
    let delimiter = detect_delimiter(text.lines().next().unwrap_or(""));
    let mut reader = csv::ReaderBuilder::new().delimiter(delimiter).flexible(true).from_reader(text.as_bytes());
    let columns: Vec<String> = reader.headers()?.iter().map(|h| h.trim().to_string()).collect();
    let mut rows = Vec::new();
    for record in reader.records() {
        rows.push(record?.iter().map(|c| c.trim().to_string()).collect());
    }
    Ok(Table { name: name.to_string(), columns, rows, notes: Vec::new() })
}

fn load_spreadsheet(path: &Path, stem: &str) -> Result<Vec<Table>> {
    use calamine::{open_workbook_auto, Data, Reader};
    let mut workbook = open_workbook_auto(path).with_context(|| format!("No se pudo abrir {}", path.display()))?;
    let sheets = workbook.sheet_names().to_vec();
    let mut tables = Vec::new();
    for sheet in &sheets {
        let range = workbook.worksheet_range(sheet)?;
        let mut rows_iter = range.rows().map(|row| row.iter().map(|cell| match cell {
            Data::Empty => String::new(),
            Data::Float(f) if f.fract() == 0.0 && f.abs() < 1e15 => format!("{}", *f as i64),
            Data::DateTime(dt) => dt.as_datetime().map_or_else(|| cell.to_string(), |d| {
                if d.time() == chrono::NaiveTime::MIN { d.date().to_string() } else { d.to_string() }
            }),
            other => other.to_string().trim().to_string(),
        }).collect::<Vec<String>>())
            // Las filas totalmente vacías no aportan nada
            .filter(|row| row.iter().any(|c| !c.is_empty()));
        let Some(columns) = rows_iter.next() else { continue };
        let rows: Vec<Vec<String>> = rows_iter.collect();
        let name = if sheets.len() == 1 { stem.to_string() } else { format!("{}_{}", stem, crate::orchestrator::slugify(sheet)) };
        tables.push(Table { name, columns, rows, notes: vec![format!("Hoja: {}", sheet)] });
    }
    if tables.is_empty() {
        bail!("La hoja de cálculo no tiene datos");
    }
    Ok(tables)
}

/// Extracto bancario OFX (1.x en SGML o 2.x en XML): una fila por movimiento.
pub fn parse_ofx(text: &str, name: &str) -> Result<Table> {
    let transaction = Regex::new(r"(?is)<STMTTRN>(.*?)</STMTTRN>").unwrap();
    let field = |block: &str, tag: &str| -> String {
        Regex::new(&format!(r"(?i)<{}>([^<\r\n]*)", tag)).unwrap()
            .captures(block).map(|c| c[1].trim().to_string()).unwrap_or_default()
    };
    let date = |raw: &str| -> String {
        let digits: String = raw.chars().take_while(|c| c.is_ascii_digit()).take(8).collect();
        if digits.len() == 8 { format!("{}-{}-{}", &digits[..4], &digits[4..6], &digits[6..8]) } else { raw.to_string() }
    };
    // Algunos bancos usan coma decimal
    let amount = |raw: &str| raw.replace(',', ".");

    let rows: Vec<Vec<String>> = transaction.captures_iter(text).map(|c| {
        let block = &c[1];
        vec![
            date(&field(block, "DTPOSTED")),
            amount(&field(block, "TRNAMT")),
            field(block, "TRNTYPE"),
            field(block, "NAME"),
            field(block, "MEMO"),
            field(block, "FITID"),
        ]
    }).collect();
    if rows.is_empty() {
        bail!("No se encontraron movimientos (<STMTTRN>) en el archivo OFX");
    }
    let mut notes = Vec::new();
    for (label, tag) in [("Cuenta", "ACCTID"), ("Banco", "BANKID"), ("Moneda", "CURDEF")] {
        let value = field(text, tag);
        if !value.is_empty() {
            notes.push(format!("{}: {}", label, value));
        }
    }
    if let Some(balance) = Regex::new(r"(?is)<LEDGERBAL>(.*?)(</LEDGERBAL>|<AVAILBAL>|$)").unwrap().captures(text) {
        let block = &balance[1];
        let (value, as_of) = (field(block, "BALAMT"), field(block, "DTASOF"));
        if !value.is_empty() {
            notes.push(format!("Saldo contable: {} a fecha {}", amount(&value), date(&as_of)));
        }
    }
    Ok(Table {
        name: name.to_string(),
        columns: ["fecha", "importe", "tipo", "descripcion", "concepto", "id"].map(String::from).to_vec(),
        rows,
        notes,
    })
}

/// Guarda la tabla como CSV (coma como separador, punto decimal) y devuelve su ruta.
pub fn write_csv(table: &Table, dir: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.csv", table.name));
    let mut writer = csv::Writer::from_path(&path)?;
    writer.write_record(&table.columns)?;
    for row in &table.rows {
        let mut row = row.clone();
        row.resize(table.columns.len(), String::new());
        writer.write_record(&row)?;
    }
    writer.flush()?;
    Ok(path)
}

fn parse_number(text: &str) -> Option<f64> {
    let cleaned: String = text.trim().trim_start_matches(['$', '€']).trim_end_matches(['$', '€', '%']).replace(' ', "");
    if cleaned.is_empty() {
        return None;
    }
    cleaned.parse::<f64>().ok()
        // 1.234,56 (formato europeo)
        .or_else(|| if cleaned.contains(',') { cleaned.replace('.', "").replace(',', ".").parse().ok() } else { None })
}

fn looks_like_date(text: &str) -> bool {
    Regex::new(r"^\d{4}-\d{2}-\d{2}|^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$").unwrap().is_match(text.trim())
}

/// Perfil de la tabla para el analista: tipo de cada columna, valores, totales y ejemplos.
pub fn profile(table: &Table, csv_path: &Path) -> String {
    let mut text = format!("Tabla '{}' ({}): {} filas, {} columnas.\n", table.name, csv_path.display(), table.rows.len(), table.columns.len());
    for note in &table.notes {
        text.push_str(&format!("{}\n", note));
    }
    text.push_str("Columnas:\n");
    for (i, column) in table.columns.iter().enumerate() {
        let values: Vec<&str> = table.rows.iter().filter_map(|r| r.get(i)).map(String::as_str).filter(|v| !v.is_empty()).collect();
        let numbers: Vec<f64> = values.iter().filter_map(|v| parse_number(v)).collect();
        let description = if !values.is_empty() && numbers.len() == values.len() {
            let sum: f64 = numbers.iter().sum();
            let min = numbers.iter().cloned().fold(f64::INFINITY, f64::min);
            let max = numbers.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            format!("número · suma {:.2} · mínimo {:.2} · máximo {:.2} · media {:.2}", sum, min, max, sum / numbers.len() as f64)
        } else if !values.is_empty() && values.iter().all(|v| looks_like_date(v)) {
            let mut sorted = values.clone();
            sorted.sort();
            format!("fecha · de {} a {}", sorted[0], sorted[sorted.len() - 1])
        } else {
            let mut distinct: Vec<&str> = values.clone();
            distinct.sort();
            distinct.dedup();
            format!("texto · {} valores distintos", distinct.len())
        };
        let empty = table.rows.len() - values.len();
        let empty = if empty > 0 { format!(" · {} vacíos", empty) } else { String::new() };
        text.push_str(&format!("- {}: {}{}\n", column, description, empty));
    }
    text.push_str(&format!("Primeras {} filas:\n{}\n", PROFILE_SAMPLE_ROWS.min(table.rows.len()), table.columns.join(" | ")));
    for row in table.rows.iter().take(PROFILE_SAMPLE_ROWS) {
        text.push_str(&format!("{}\n", row.join(" | ")));
    }
    text
}

/// Python con el que se ejecutan los análisis: el del entorno de /data setup si existe.
pub fn python_command() -> String {
    let venv_python = Path::new(VENV_DIR).join("bin/python");
    // Ruta absoluta SIN resolver el enlace simbólico: bin/python apunta al Python del sistema y,
    // si se resolviera, se ejecutaría ese Python fuera del entorno (sin sus paquetes)
    match std::path::absolute(&venv_python) {
        Ok(path) if path.exists() => path.display().to_string(),
        _ => "python3".to_string(),
    }
}

/// Aplica el entorno de /data setup (si existe) a un comando: su carpeta bin/ va primero en el
/// PATH, así `python` y `python3` usan el entorno aunque el modelo no escriba la ruta completa.
pub fn apply_python_environment(command: &mut tokio::process::Command) {
    let Ok(venv) = std::path::absolute(VENV_DIR) else { return };
    if !venv.join("bin/python").exists() {
        return;
    }
    let path = std::env::var("PATH").unwrap_or_default();
    command.env("PATH", format!("{}:{}", venv.join("bin").display(), path));
    command.env("VIRTUAL_ENV", &venv);
}

/// ¿Hay pandas y matplotlib en el Python que se usará?
pub async fn has_analysis_libraries() -> bool {
    tokio::process::Command::new(python_command()).args(["-c", "import pandas, matplotlib"])
        .output().await.map(|o| o.status.success()).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFX_SGML: &str = "OFXHEADER:100\nDATA:OFXSGML\nCHARSET:1252\n\n<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS><CURDEF>EUR\n\
        <BANKACCTFROM><BANKID>0049<ACCTID>ES12345678</BANKACCTFROM><BANKTRANLIST>\n\
        <STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20260105120000[-5:EST]<TRNAMT>-45,20<FITID>A1<NAME>SUPERMERCADO<MEMO>Compra semanal</STMTTRN>\n\
        <STMTTRN><TRNTYPE>CREDIT<DTPOSTED>20260110<TRNAMT>1500.00<FITID>A2<NAME>NOMINA</STMTTRN>\n\
        </BANKTRANLIST><LEDGERBAL><BALAMT>2350.75<DTASOF>20260131</LEDGERBAL></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>";

    #[test]
    fn parses_sgml_ofx_statements() {
        let table = parse_ofx(OFX_SGML, "banco").unwrap();
        assert_eq!(table.rows, vec![
            vec!["2026-01-05", "-45.20", "DEBIT", "SUPERMERCADO", "Compra semanal", "A1"],
            vec!["2026-01-10", "1500.00", "CREDIT", "NOMINA", "", "A2"],
        ].into_iter().map(|r| r.into_iter().map(String::from).collect::<Vec<_>>()).collect::<Vec<_>>());
        assert!(table.notes.contains(&"Cuenta: ES12345678".to_string()));
        assert!(table.notes.contains(&"Moneda: EUR".to_string()));
        assert!(table.notes.contains(&"Saldo contable: 2350.75 a fecha 2026-01-31".to_string()));
    }

    #[test]
    fn parses_xml_ofx_with_closing_tags() {
        let xml = r#"<?xml version="1.0"?><OFX><CREDITCARDMSGSRSV1><CCSTMTTRNRS><CCSTMTRS><CURDEF>USD</CURDEF>
            <BANKTRANLIST><STMTTRN><TRNTYPE>DEBIT</TRNTYPE><DTPOSTED>20260201</DTPOSTED><TRNAMT>-12.50</TRNAMT>
            <FITID>X9</FITID><NAME>Cafetería</NAME></STMTTRN></BANKTRANLIST></CCSTMTRS></CCSTMTTRNRS></CREDITCARDMSGSRSV1></OFX>"#;
        let table = parse_ofx(xml, "tarjeta").unwrap();
        assert_eq!(table.rows[0][..4], ["2026-02-01", "-12.50", "DEBIT", "Cafetería"].map(String::from));
        assert!(parse_ofx("<OFX></OFX>", "vacio").is_err());
    }

    #[test]
    fn loads_real_xlsx_with_dates() {
        if std::process::Command::new("soffice").arg("--version").output().is_err() {
            eprintln!("LibreOffice no está instalado; se omite la prueba");
            return;
        }
        let dir = std::env::temp_dir().join(format!("data_xlsx_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = dir.join("gastos.csv");
        std::fs::write(&csv, "fecha,concepto,importe\n2026-01-03,Luz,120.4\n2026-01-15,Agua,35\n").unwrap();
        std::process::Command::new("soffice").args(["--headless", "--convert-to", "xlsx", "--outdir"]).arg(&dir).arg(&csv).output().unwrap();
        let tables = load(&dir.join("gastos.xlsx")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(tables[0].columns, vec!["fecha", "concepto", "importe"]);
        assert_eq!(tables[0].rows[0], vec!["2026-01-03", "Luz", "120.4"]);
        assert_eq!(tables[0].rows[1], vec!["2026-01-15", "Agua", "35"]);
    }

    #[test]
    fn detects_csv_delimiters_and_numbers() {
        assert_eq!(detect_delimiter("fecha;importe;concepto"), b';');
        assert_eq!(detect_delimiter("a\tb\tc"), b'\t');
        assert_eq!(detect_delimiter("a,b,c"), b',');
        assert_eq!(parse_number("1.234,56"), Some(1234.56));
        assert_eq!(parse_number("-45.20 €"), Some(-45.2));
        assert_eq!(parse_number("hola"), None);
    }

    #[test]
    fn loads_csv_and_profiles_columns() {
        let dir = std::env::temp_dir().join(format!("data_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("ventas.csv");
        std::fs::write(&file, "fecha;producto;importe\n2026-01-03;Café;3,50\n2026-01-04;Té;2,00\n2026-02-01;Café;3,50\n").unwrap();
        let tables = load(&file).unwrap();
        assert_eq!(tables[0].columns, vec!["fecha", "producto", "importe"]);
        let csv = write_csv(&tables[0], &dir.join("salida")).unwrap();
        let written = std::fs::read_to_string(&csv).unwrap();
        assert!(written.starts_with("fecha,producto,importe\n2026-01-03,Café,\"3,50\""), "{}", written);
        let profile = profile(&tables[0], &csv);
        assert!(profile.contains("- importe: número · suma 9.00"), "{}", profile);
        assert!(profile.contains("- fecha: fecha · de 2026-01-03 a 2026-02-01"));
        assert!(profile.contains("- producto: texto · 2 valores distintos"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

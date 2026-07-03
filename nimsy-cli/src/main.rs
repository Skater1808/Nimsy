use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use miette::{IntoDiagnostic, Result};

#[derive(Parser)]
#[command(name = "nimsy", about = "Nimsy — AI-native programming language")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compile and execute a Nimsy program
    Run {
        /// Path to the .nim source file
        file: PathBuf,
    },
    /// Static analysis only (no execution)
    Check {
        /// Path to the .nim source file
        file: PathBuf,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err:?}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Run { file } => {
            let (source, filename) = read_source(&file)?;
            match nimsy_core::run(&source, &filename) {
                Ok(output) => {
                    println!("Execution successful.");
                    for (name, value) in &output.bindings {
                        println!("  {name} = {value}");
                    }
                    Ok(())
                }
                Err(err) => Err(err),
            }
        }
        Command::Check { file } => {
            let (source, filename) = read_source(&file)?;
            nimsy_core::check(&source, &filename)?;
            println!("Check passed: {filename}");
            Ok(())
        }
    }
}

fn read_source(path: &PathBuf) -> Result<(String, String)> {
    let source = fs::read_to_string(path).into_diagnostic()?;
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("input.nim")
        .to_string();
    Ok((source, filename))
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn run_matmul_ok_example() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../examples/matmul_ok.nim");
        let (source, filename) = read_source(&path).unwrap();
        let output = nimsy_core::run(&source, &filename).unwrap();
        assert_eq!(output.bindings.get("c").unwrap().tensor_shape(), Some(vec![3, 2]));
    }

    #[test]
    fn check_matmul_shape_error_example() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../examples/matmul_shape_error.nim");
        let (source, filename) = read_source(&path).unwrap();
        assert!(nimsy_core::check(&source, &filename).is_err());
    }
}

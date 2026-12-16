//! Sequential encode requests on stdin. The two output pipes are drained
//! independently. A terminator on each keeps late diagnostics with their job.
use super::{Cli, Command, encode, execute};
use clap::Parser;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const MAX_LINE: u64 = 1024 * 1024;

fn job(
    line: &[u8],
    config: Option<&Path>,
    session: &mut encode::Session,
) -> Result<ExitCode, String> {
    let args: Vec<String> = serde_json::from_slice(line).map_err(|e| e.to_string())?;
    if args.iter().any(|arg| arg.contains('\0')) {
        return Err("NUL in argument".into());
    }
    let mut cli =
        Cli::try_parse_from(std::iter::once("harlettizer").chain(args.iter().map(String::as_str)))
            .map_err(|e| e.to_string())?;
    if !matches!(cli.command, Command::Encode { .. }) {
        return Err("each request must be an encode command".into());
    }
    if cli.config.is_none() {
        cli.config = config.map(Path::to_owned);
    }
    Ok(execute(cli, session))
}

fn requests(config: Option<&Path>, no_reuse: bool) -> io::Result<ExitCode> {
    let mut input = io::stdin().lock();
    let mut session = encode::Session::default();
    let mut status = ExitCode::SUCCESS;
    let mut line = Vec::new();
    loop {
        line.clear();
        let size = input
            .by_ref()
            .take(MAX_LINE + 1)
            .read_until(b'\n', &mut line)?;
        if size == 0 {
            return Ok(status);
        }
        if size as u64 > MAX_LINE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "batch request exceeds 1 MiB",
            ));
        }
        let code = job(&line, config, &mut session).unwrap_or_else(|e| {
            eprintln!("harlettizer: {e}");
            ExitCode::FAILURE
        });
        let result = if code == ExitCode::SUCCESS {
            "OK"
        } else {
            status = ExitCode::FAILURE;
            "ERROR"
        };
        if no_reuse || code != ExitCode::SUCCESS {
            session = encode::Session::default();
        }
        writeln!(io::stdout(), "\0HZB1 {result}")?;
        io::stdout().flush()?;
        writeln!(io::stderr(), "\0HZB1 {result}")?;
        io::stderr().flush()?;
    }
}

pub(super) fn serve(config: Option<PathBuf>, no_reuse: bool) -> ExitCode {
    requests(config.as_deref(), no_reuse).unwrap_or_else(|e| {
        eprintln!("harlettizer: {e}");
        ExitCode::FAILURE
    })
}

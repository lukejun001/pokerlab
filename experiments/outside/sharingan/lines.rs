//! SHARINGAN over standard input and output: one JSON request per line, one answer per line, so that it needs no network at all.
//! Goes into their `sharingan-serve` crate as another program (prepare.py puts it there). It asks the same `Core::decide` as their web server.
use serde_json::{json, Value};
use sharingan_serve::{api::ActRequest, config::Config, decide::Core, log};
use std::io::{BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let core = Config::parse(&|_| None, &args).and_then(|cfg| Core::new(&cfg)).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    log::set_enabled(false);
    let (input, mut output) = (std::io::stdin().lock(), std::io::stdout().lock());
    for line in input.lines() {
        let Ok(line) = line else { break };
        let answer: Value = if line.trim() == "{\"op\": \"info\"}" {
            core.info()
        } else {
            match serde_json::from_str::<ActRequest>(&line) {
                Err(e) => json!({"error": format!("not a request: {e}")}),
                Ok(q) => match catch_unwind(AssertUnwindSafe(|| core.decide(&q, core.next_request_id()))) {
                    Ok(Ok(a)) => serde_json::to_value(a).unwrap_or_else(|e| json!({"error": e.to_string()})),
                    Ok(Err(e)) => json!({"error": e.to_string()}),
                    Err(_) => json!({"error": "it panicked"}),
                },
            }
        };
        if writeln!(output, "{answer}").and_then(|_| output.flush()).is_err() {
            break;
        }
    }
}

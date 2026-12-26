//! The program itself, started as a user does.

use std::process::Command;

/// The main thread of a Windows program gets 1 MB of stack, unless the program asks for more. That is less than
/// a build without optimizations needs.
#[test]
fn the_program_starts() {
    for command in ["--version", "--help"] {
        let program = Command::new(env!("CARGO_BIN_EXE_cria"))
            .arg(command)
            .output()
            .unwrap();
        let errors = String::from_utf8_lossy(&program.stderr);
        assert!(
            program.status.success(),
            "{command} ended with {}: {errors}",
            program.status
        );
    }
}

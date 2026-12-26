//! Gives the program as much stack on Windows as it gets elsewhere.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_CFG_WINDOWS").is_none() {
        return;
    }
    // Without optimizations, the options of all commands lie on the stack at once. That takes a little more than
    // the 1 MB that the main thread gets on Windows. Linux and macOS give it 8 MB.
    const STACK: usize = 8 << 20;
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|env| env == "msvc");
    match msvc {
        true => println!("cargo::rustc-link-arg-bins=/STACK:{STACK}"),
        false => println!("cargo::rustc-link-arg-bins=-Wl,--stack,{STACK}"),
    }
}

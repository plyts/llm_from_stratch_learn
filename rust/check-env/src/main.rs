use std::process::Command;

fn main() {
    let rustc = Command::new("rustc")
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "rustc introuvable".to_string());
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!("=== check-env (Rust) ===");
    println!("rustc        : {rustc}");
    println!("version lue  : {:?}", check_env::parse_version(&rustc));
    println!(
        "os / arch    : {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("threads      : {threads}");
    println!(
        "profil       : {}",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
}

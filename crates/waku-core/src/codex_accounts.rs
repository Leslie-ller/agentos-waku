//! The existing Codex home is the primary account. The secondary home shares
//! native thread storage with it, but owns its credentials and login caches.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail, ensure};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};

use crate::agent_profiles::resolve_isolated_profile;
use crate::model::ProviderKind;

fn primary_home() -> anyhow::Result<PathBuf> {
    resolve_isolated_profile(ProviderKind::Codex)?
        .map(|profile| profile.directory)
        .ok_or_else(|| anyhow!("Codex profile is unavailable"))
}

fn secondary_home(primary: &Path) -> PathBuf {
    primary.join("secondary-account")
}

pub(crate) fn secondary_ready() -> anyhow::Result<bool> {
    if !cfg!(unix) {
        return Ok(false);
    }
    let home = secondary_home(&primary_home()?);
    has_chatgpt_login(&home)
}

fn read_login(home: &Path) -> anyhow::Result<Option<serde_json::Value>> {
    let path = home.join("auth.json");
    let contents = match fs::read(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).context("could not read Codex login"),
    };
    Ok(Some(
        serde_json::from_slice(&contents).context("the Codex login file is invalid")?,
    ))
}

fn has_chatgpt_login(home: &Path) -> anyhow::Result<bool> {
    Ok(read_login(home)?.is_some_and(|data| {
        data.pointer("/tokens/refresh_token")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|token| !token.is_empty())
    }))
}

/// The claims only identify an already saved login for duplicate detection.
fn login_subject(home: &Path) -> Option<String> {
    let auth = read_login(home).ok()??;
    let payload = auth
        .pointer("/tokens/id_token")?
        .as_str()?
        .split('.')
        .nth(1)?;
    let decoded = URL_SAFE_NO_PAD.decode(payload).ok()?;
    let claims = serde_json::from_slice::<serde_json::Value>(&decoded).ok()?;
    claims
        .get("sub")?
        .as_str()
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

#[cfg(unix)]
fn prepare_secondary(primary: &Path) -> anyhow::Result<PathBuf> {
    use std::os::unix::fs::{DirBuilderExt, symlink};

    let secondary = secondary_home(primary);
    match fs::DirBuilder::new().mode(0o700).create(&secondary) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            ensure!(
                fs::symlink_metadata(&secondary)?.is_dir(),
                "the second Codex profile must be a real directory"
            );
        }
        Err(error) => return Err(error).context("could not create the second Codex profile"),
    }

    for directory in ["sessions", "archived_sessions", "skills", "rules"] {
        fs::create_dir_all(primary.join(directory))?;
    }
    for name in [
        "sessions",
        "archived_sessions",
        "config.toml",
        "skills",
        "rules",
        "AGENTS.md",
    ] {
        let target = primary.join(name);
        let link = secondary.join(name);
        match symlink(&target, &link) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                ensure!(
                    fs::read_link(&link).is_ok_and(|existing| existing == target),
                    "the second Codex profile contains an unexpected {name}"
                );
            }
            Err(error) => return Err(error).context("could not link shared Codex state"),
        }
    }
    Ok(secondary)
}

#[cfg(not(unix))]
fn prepare_secondary(_primary: &Path) -> anyhow::Result<PathBuf> {
    bail!("a second Codex login is unavailable on this platform")
}

fn configure_secondary(command: &mut Command) -> anyhow::Result<PathBuf> {
    let primary = primary_home()?;
    let secondary = prepare_secondary(&primary)?;
    // Honor a preexisting SQLite override so both accounts see the same
    // thread index. Codex's explicit sqlite_home config also stays shared.
    if !command
        .get_envs()
        .any(|(key, value)| key == "CODEX_SQLITE_HOME" && value.is_some())
        && std::env::var_os("CODEX_SQLITE_HOME").is_none()
    {
        command.env("CODEX_SQLITE_HOME", &primary);
    }
    for key in crate::agent_profiles::AMBIENT_CREDENTIAL_KEYS {
        command.env_remove(key);
    }
    command.env("CODEX_HOME", &secondary);
    Ok(secondary)
}

pub(crate) fn use_secondary(command: &mut Command) -> anyhow::Result<()> {
    let secondary = configure_secondary(command)?;
    ensure!(
        has_chatgpt_login(&secondary)?,
        "sign in to the second Codex account before using it"
    );
    Ok(())
}

pub(crate) fn sign_in_secondary(binary: &Path) -> anyhow::Result<()> {
    static LOGIN: parking_lot::Mutex<()> = parking_lot::const_mutex(());
    let _login = LOGIN
        .try_lock()
        .ok_or_else(|| anyhow!("a Codex sign-in is already open"))?;
    let mut command = crate::command_env::command_for_provider(ProviderKind::Codex, binary)?;
    let secondary = configure_secondary(&mut command)?;
    // A repeat click must not run 'codex login' on a profile that already
    // has working refresh credentials. Some CLI versions revoke them first.
    if has_chatgpt_login(&secondary)? {
        return Ok(());
    }
    let primary_subject = login_subject(&primary_home()?);
    command
        .arg("login")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = crate::command_env::spawn(&mut command)?;
    let deadline = Instant::now() + Duration::from_secs(105);
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(
                status.success() && has_chatgpt_login(&secondary)?,
                "Codex sign-in did not complete"
            );
            if primary_subject.is_some() && primary_subject == login_subject(&secondary) {
                fs::remove_file(secondary.join("auth.json"))?;
                bail!("the browser signed in to account A again; select the other ChatGPT account");
            }
            return Ok(());
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            bail!("Codex sign-in timed out");
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn the_second_login_shares_threads_without_sharing_auth() {
        let primary =
            std::env::temp_dir().join(format!("waku-codex-accounts-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&primary).unwrap();
        fs::write(
            primary.join("config.toml"),
            "cli_auth_credentials_store = \"file\"",
        )
        .unwrap();
        fs::write(
            primary.join("auth.json"),
            r#"{"tokens":{"refresh_token":"a"}}"#,
        )
        .unwrap();
        let secondary = prepare_secondary(&primary).unwrap();

        assert!(has_chatgpt_login(&primary).unwrap());
        assert!(!has_chatgpt_login(&secondary).unwrap());
        fs::write(
            secondary.join("auth.json"),
            r#"{"tokens":{"refresh_token":"b"}}"#,
        )
        .unwrap();
        assert!(has_chatgpt_login(&secondary).unwrap());
        assert_ne!(
            fs::read(primary.join("auth.json")).unwrap(),
            fs::read(secondary.join("auth.json")).unwrap()
        );

        fs::write(primary.join("sessions/rollout.jsonl"), "existing thread").unwrap();
        assert_eq!(
            fs::read_to_string(secondary.join("sessions/rollout.jsonl")).unwrap(),
            "existing thread"
        );
        assert_eq!(prepare_secondary(&primary).unwrap(), secondary);
        fs::remove_dir_all(primary).unwrap();
    }
}

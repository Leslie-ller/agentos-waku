//! Agent Client Protocol transport backed by the official Rust SDK.
//!
//! The SDK owns JSON-RPC framing, request IDs, response routing, cancellation,
//! unknown-method errors, stdio lifetime, and protocol type validation. Waku
//! only adapts typed ACP messages to its provider-neutral [`DriverEvent`]s.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::schema::v1::{
    CancelNotification, ClientCapabilities, CloseSessionRequest, ContentBlock, EnvVariable,
    Implementation, InitializeRequest, InitializeResponse, LoadSessionRequest, McpServer,
    McpServerStdio, NewSessionRequest, PermissionOptionKind, PromptRequest, PromptResponse,
    RequestId, RequestPermissionOutcome, RequestPermissionRequest, RequestPermissionResponse,
    ResumeSessionRequest, SelectedPermissionOutcome, SessionConfigKind, SessionConfigOption,
    SessionConfigOptionCategory, SessionConfigOptionValue, SessionConfigSelectOptions, SessionId,
    SessionModeId, SessionModeState, SessionNotification, SetSessionConfigOptionRequest,
    SetSessionModeRequest, StopReason, TextContent,
};
use agent_client_protocol::{
    AcpAgent, AcpAgentConfig, Agent, Client, ConnectionTo, Handled, LineDirection, Responder,
    UntypedMessage,
};
use anyhow::{Context as _, anyhow};
use parking_lot::Mutex;
use serde_json::{Map, Value, json};

use super::activity;
use crate::driver::{
    DriverControl, DriverEventSender, DriverEventSink, DriverStartOptions, SessionOptions,
};
use crate::model::{
    ActivityKind, DriverEvent, PermissionOption, ProviderKind, ProviderResumeCursor, RuntimeMode,
    UserInputAnswer, UserInputOption, UserInputQuestion,
};
use waku_protocol::model_catalog::{
    CursorModelSelection, cursor_suffix_has, normalize_cursor_reasoning_effort,
    resolve_cursor_model,
};

enum CommandMessage {
    Prompt(String),
    Steer(String),
    Cancel,
    Respond {
        request_id: String,
        option_id: String,
    },
    RespondUserInput {
        request_id: String,
        answers: Vec<UserInputAnswer>,
    },
    Options(SessionOptions),
    RefreshBackgroundWork,
    RecoverCorruptMedia {
        after_idx: Option<i64>,
    },
    RespawnForModelCache(ModelCacheRespawnPlan),
    Shutdown,
}

pub struct AcpDriver {
    commands: smol::channel::Sender<CommandMessage>,
    shutdown: smol::channel::Sender<()>,
    supports_steer: bool,
    mode: RuntimeMode,
    computer_use: Option<super::support::HeadlessComputerUseRuntime>,
}

/// Per-provider launch details. Everything after process launch is ACP.
struct AcpLaunch {
    args: Vec<String>,
    env: Vec<(String, String)>,
}

struct DeepSeekPermissionPatch(std::path::PathBuf);

impl DeepSeekPermissionPatch {
    fn new() -> anyhow::Result<Self> {
        let root = crate::agent_profiles::profiles_root().join("deepseek-launch");
        std::fs::create_dir_all(&root)?;
        let directory = root.canonicalize()?.join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir(&directory)?;
        let patch = Self(directory);
        let module = patch.0.join("permission.mjs");
        std::fs::write(&module, include_str!("deepseek_permission.mjs"))?;
        let module = serde_json::to_string(
            module
                .to_str()
                .context("DSH permission plugin path is not UTF-8")?,
        )?;
        std::fs::write(
            patch.0.join("permission.patch.yml"),
            format!("- insert:\n    - id: waku-acp-permission\n      name: {module}\n"),
        )?;
        Ok(patch)
    }

    fn configure(&self, launch: &mut AcpLaunch, mode: RuntimeMode) {
        let preset = if mode == RuntimeMode::FullAccess {
            "danger-full-access"
        } else {
            "workspace-write"
        };
        launch.args.extend([
            "--patch".to_owned(),
            self.0
                .join("permission.patch.yml")
                .to_string_lossy()
                .into_owned(),
        ]);
        launch
            .env
            .push(("WAKU_DSH_PERMISSION_PRESET".into(), preset.into()));
    }
}

impl Drop for DeepSeekPermissionPatch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn launch_for(
    provider: ProviderKind,
    binary: &Path,
    mode: RuntimeMode,
    reasoning_effort: Option<&str>,
) -> anyhow::Result<AcpLaunch> {
    match provider {
        ProviderKind::Antigravity => {
            let args = crate::agent_profiles::antigravity_acp_launch_args(
                binary,
                mode == RuntimeMode::FullAccess,
            )?;
            Ok(AcpLaunch {
                args,
                env: Vec::new(),
            })
        }
        ProviderKind::Cursor => Ok(AcpLaunch {
            args: vec!["acp".into()],
            env: Vec::new(),
        }),
        ProviderKind::Grok => {
            let mut args = vec!["agent".into()];
            if let Some(effort) = reasoning_effort.filter(|effort| !effort.is_empty()) {
                args.push("--reasoning-effort".into());
                args.push(effort.to_owned());
            }
            args.push("stdio".into());
            Ok(AcpLaunch {
                args,
                env: vec![("GROK_OAUTH2_REFERRER".into(), "waku".into())],
            })
        }
        ProviderKind::Fx => Ok(AcpLaunch {
            args: vec!["acp".into()],
            env: Vec::new(),
        }),
        ProviderKind::Kimi => Ok(AcpLaunch {
            args: vec!["acp".into()],
            env: Vec::new(),
        }),
        ProviderKind::DeepSeek => Ok(AcpLaunch {
            args: vec!["acp".into()],
            env: Vec::new(),
        }),
        _ => Err(anyhow!(
            "{} does not speak the Agent Client Protocol",
            provider.display_name()
        )),
    }
}

impl AcpDriver {
    #[cfg(test)]
    pub fn start(
        provider: ProviderKind,
        options: DriverStartOptions,
        events: DriverEventSender,
    ) -> anyhow::Result<Self> {
        Self::start_with_mcp(provider, options, None, events)
    }

    pub fn start_with_mcp(
        provider: ProviderKind,
        options: DriverStartOptions,
        mcp_companion: Option<crate::mcp_companion::McpCompanionLaunch>,
        events: DriverEventSender,
    ) -> anyhow::Result<Self> {
        let DriverStartOptions {
            binary,
            cwd,
            mode,
            model,
            reasoning_effort,
            service_tier,
            context_window,
            agent_preset: _,
            computer_use_enabled,
            provider_cursor,
        } = options;
        let fork_context = match &provider_cursor {
            Some(ProviderResumeCursor::Cursor { fork_context, .. }) => fork_context.clone(),
            _ => None,
        };
        let resume_session_id = match provider_cursor {
            Some(cursor) if cursor.provider() == provider => {
                let id = cursor.native_id();
                (!id.is_empty()).then(|| id.to_owned())
            }
            Some(cursor) => {
                return Err(anyhow!(
                    "cannot resume {} from a {} cursor",
                    provider.display_name(),
                    cursor.provider().display_name()
                ));
            }
            None => None,
        };

        let agy_native_acp_streams_wakeups = provider == ProviderKind::Antigravity
            && crate::agent_profiles::is_antigravity_cli_binary(&binary);
        let mut launch = launch_for(provider, &binary, mode, reasoning_effort.as_deref())?;
        let permission_patch = (provider == ProviderKind::DeepSeek)
            .then(DeepSeekPermissionPatch::new)
            .transpose()
            .context("could not prepare the DeepSeek Harness permissions")?;
        if let Some(patch) = &permission_patch {
            patch.configure(&mut launch, mode);
        }
        let computer_use = if !computer_use_enabled {
            None
        } else {
            match provider {
                ProviderKind::Grok => Some(super::support::HeadlessComputerUseRuntime::start(
                    provider,
                    events.clone(),
                )?),
                ProviderKind::Antigravity => {
                    match super::support::HeadlessComputerUseRuntime::start(
                        provider,
                        events.clone(),
                    ) {
                        Ok(runtime) => Some(runtime),
                        Err(error) => {
                            eprintln!(
                                "Antigravity: Waku Computer Use unavailable, continuing without it: {error}"
                            );
                            None
                        }
                    }
                }
                _ => None,
            }
        };
        let computer_use_config = computer_use.as_ref().map(|runtime| runtime.config.clone());
        let antigravity_computer_use = computer_use
            .as_ref()
            .and_then(super::support::HeadlessComputerUseRuntime::antigravity_config)
            .cloned();
        let grok_title_home = computer_use
            .as_ref()
            .and_then(super::support::HeadlessComputerUseRuntime::grok_home)
            .map(ToOwned::to_owned);
        let stderr_lines = Arc::new(Mutex::new(Vec::<String>::new()));
        let initial_agent = sdk_agent(
            provider,
            &binary,
            &cwd,
            launch,
            computer_use_config.as_ref(),
            stderr_lines.clone(),
        )?;
        let (commands, command_rx) = smol::channel::unbounded();
        let command_tx = commands.clone();
        let (shutdown, shutdown_rx) = smol::channel::bounded(1);
        let provider_name = provider.display_name();
        let thread_events = events.clone();

        thread::Builder::new()
            .name(format!("waku-{}-acp", provider.id()))
            .spawn(move || {
                if let Err(error) = crate::command_env::unblock_sigchld_for_current_thread() {
                    let _ = thread_events.send(DriverEvent::Error(format!(
                        "{provider_name}: failed to normalize the provider signal mask: {error}"
                    )));
                    let _ = thread_events.send(DriverEvent::ProcessExited);
                    return;
                }
                let stderr_lines_loop = stderr_lines.clone();
                let events_loop = thread_events.clone();
                let result = smol::block_on(smol::future::race(
                    async move {
                        let mut next_agent = Some(initial_agent);
                        let mut cur_model = model;
                        let mut cur_effort = reasoning_effort;
                        let mut cur_tier = service_tier;
                        let mut cur_window = context_window;
                        let mut cur_resume_id = resume_session_id;
                        let mut cur_fork_context = fork_context;
                        let mut cur_respawn: Option<ModelCacheRespawnPlan> = None;

                        loop {
                            let agent = match next_agent.take() {
                                Some(agent) => agent,
                                None => {
                                    stderr_lines_loop.lock().clear();
                                    let mut launch =
                                        launch_for(provider, &binary, mode, cur_effort.as_deref())
                                            .map_err(|err| {
                                                agent_client_protocol::Error::internal_error()
                                                    .data(err.to_string())
                                            })?;
                                    if let Some(patch) = &permission_patch {
                                        patch.configure(&mut launch, mode);
                                    }
                                    sdk_agent(
                                        provider,
                                        &binary,
                                        &cwd,
                                        launch,
                                        computer_use_config.as_ref(),
                                        stderr_lines_loop.clone(),
                                    )
                                    .map_err(|err| {
                                        agent_client_protocol::Error::internal_error()
                                            .data(err.to_string())
                                    })?
                                }
                            };
                            let respawn_failure_fallback = cur_respawn.as_ref().map(|plan| {
                                (
                                    plan.activity_id.clone(),
                                    plan.activity_title.clone(),
                                    plan.failure_reason.clone(),
                                )
                            });
                            match run_sdk_connection(
                                agent,
                                provider,
                                cwd.clone(),
                                mode,
                                cur_model.clone(),
                                cur_effort.clone(),
                                cur_tier.clone(),
                                cur_window.clone(),
                                cur_resume_id.clone(),
                                cur_fork_context.take(),
                                mcp_companion.clone(),
                                antigravity_computer_use.clone(),
                                grok_title_home.clone(),
                                agy_native_acp_streams_wakeups,
                                cur_respawn.take(),
                                command_tx.clone(),
                                command_rx.clone(),
                                events_loop.clone(),
                            )
                            .await
                            {
                                Ok(Some(cont)) => {
                                    cur_resume_id = Some(cont.resume_session_id);
                                    cur_model = cont.model;
                                    cur_effort = cont.reasoning_effort;
                                    cur_tier = cont.service_tier;
                                    cur_window = cont.context_window;
                                    cur_respawn = Some(cont.plan);
                                }
                                Ok(None) => return Ok(()),
                                Err(error) => {
                                    if let Some((activity_id, activity_title, failure_reason)) =
                                        respawn_failure_fallback
                                    {
                                        let _ = events_loop.send(DriverEvent::Activity {
                                            id: Some(activity_id),
                                            kind: ActivityKind::Tool,
                                            title: activity_title,
                                            detail: None,
                                            complete: true,
                                        });
                                        let _ = events_loop
                                            .send(DriverEvent::Error(failure_reason.clone()));
                                        let _ = events_loop.send(DriverEvent::TurnFinished {
                                            success: false,
                                            summary: Some(failure_reason),
                                        });
                                    }
                                    return Err(error);
                                }
                            }
                        }
                    },
                    async move {
                        let _ = shutdown_rx.recv().await;
                        Ok(())
                    },
                ));
                if let Err(error) = result {
                    let stderr = super::support::provider_stderr_error(stderr_lines.lock().clone());
                    let detail = stderr.unwrap_or_else(|| error.to_string());
                    let _ = thread_events
                        .send(DriverEvent::Error(format!("{provider_name}: {detail}")));
                }
                let _ = thread_events.send(DriverEvent::ProcessExited);
            })
            .with_context(|| format!("failed to start {provider_name} ACP runtime"))?;

        Ok(Self {
            commands,
            shutdown,
            supports_steer: provider != ProviderKind::Fx,
            mode,
            computer_use,
        })
    }
}

fn sdk_agent(
    provider: ProviderKind,
    binary: &Path,
    cwd: &Path,
    mut launch: AcpLaunch,
    computer_use: Option<&super::support::HeadlessComputerUseConfig>,
    stderr_lines: Arc<Mutex<Vec<String>>>,
) -> anyhow::Result<AcpAgent> {
    let binary = binary
        .to_str()
        .ok_or_else(|| anyhow!("the ACP executable path is not valid UTF-8"))?;
    let cwd = cwd
        .to_str()
        .ok_or_else(|| anyhow!("the ACP working directory is not valid UTF-8"))?;
    let (computer_args, computer_env) =
        super::support::grok_computer_use_launch_configuration(computer_use);
    launch.args.extend(computer_args);
    let mut environment = crate::command_env::shell_environment()
        .into_iter()
        .map(|(name, value)| {
            (
                name.to_string_lossy().into_owned(),
                value.to_string_lossy().into_owned(),
            )
        })
        .collect::<Vec<_>>();
    crate::agent_profiles::apply_to_env_vec(provider, &mut environment)?;
    #[cfg(target_os = "macos")]
    if provider == ProviderKind::DeepSeek {
        let path = environment
            .iter()
            .find(|(name, _)| name == "PATH")
            .map(|(_, value)| std::ffi::OsString::from(value.as_str()))
            .or_else(|| std::env::var_os("PATH"));
        if let Some(path) = crate::command_env::deepseek_node_path(path.as_deref()) {
            environment.retain(|(name, _)| name != "PATH");
            environment.push(("PATH".into(), path.to_string_lossy().into_owned()));
        }
    }
    environment.append(&mut launch.env);
    environment.extend(computer_env);

    #[cfg(unix)]
    let config = {
        // `AcpAgentConfig` deliberately contains only argv and environment.
        // Unix `env -C` supplies the session cwd without a shell, preserving
        // exact argument boundaries and the SDK's process-group management.
        let mut args = vec!["-C".to_owned(), cwd.to_owned(), binary.to_owned()];
        args.extend(launch.args);
        AcpAgentConfig::new("/usr/bin/env")
            .args(args)
            .envs(environment)
    };
    #[cfg(windows)]
    let config = AcpAgentConfig::new(binary)
        .args(launch.args)
        .envs(environment);

    Ok(AcpAgent::new(config).with_debug(move |line, direction| {
        if direction != LineDirection::Stderr || line.trim().is_empty() {
            return;
        }
        let mut lines = stderr_lines.lock();
        if lines.len() == 128 {
            lines.remove(0);
        }
        lines.push(line.to_owned());
    }))
}

/// Builds a short-lived ACP process for session discovery or history replay.
///
/// Catalog work runs on the daemon request thread, never a render path. It
/// intentionally shares the production launch contract so provider argv and
/// environment quirks cannot drift between a resumed task and the picker that
/// discovered it.
pub(crate) fn catalog_agent(
    provider: ProviderKind,
    binary: &Path,
    cwd: &Path,
) -> anyhow::Result<AcpAgent> {
    catalog_agent_with_env(provider, binary, cwd, Vec::new())
}

pub(crate) fn catalog_agent_with_env(
    provider: ProviderKind,
    binary: &Path,
    cwd: &Path,
    extra_env: Vec<(String, String)>,
) -> anyhow::Result<AcpAgent> {
    let launch = launch_for(provider, binary, RuntimeMode::Ask, None)?;
    let mut launch = launch;
    launch.env.extend(extra_env);
    sdk_agent(
        provider,
        binary,
        cwd,
        launch,
        None,
        Arc::new(Mutex::new(Vec::new())),
    )
}

type PermissionResponder = Responder<RequestPermissionResponse>;
type PendingPermissions = Arc<Mutex<HashMap<String, PermissionResponder>>>;

#[derive(Clone, Copy)]
enum AcpUserInputKind {
    Cursor,
    Xai,
}

struct PendingAcpUserInput {
    kind: AcpUserInputKind,
    params: Value,
    responder: Responder<Value>,
}

type PendingAcpUserInputs = Arc<Mutex<HashMap<String, PendingAcpUserInput>>>;

#[derive(Default)]
struct PendingPrompts(Vec<PendingPrompt>);

struct PendingPrompt {
    request_id: RequestId,
    extension_id: Option<String>,
    session_id: String,
}

impl PendingPrompts {
    fn insert(&mut self, request_id: RequestId, extension_id: Option<String>, session_id: String) {
        self.0.push(PendingPrompt {
            request_id,
            extension_id,
            session_id,
        });
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn settle_request(&mut self, request_id: &RequestId) -> bool {
        let Some(index) = self
            .0
            .iter()
            .position(|prompt| &prompt.request_id == request_id)
        else {
            return false;
        };
        self.0.remove(index);
        self.0.is_empty()
    }

    fn settle_extension(&mut self, session_id: &str, extension_id: Option<&str>) -> bool {
        let Some(index) = self.0.iter().position(|prompt| {
            prompt.session_id == session_id
                && extension_id
                    .is_none_or(|extension_id| prompt.extension_id.as_deref() == Some(extension_id))
        }) else {
            return false;
        };
        self.0.remove(index);
        self.0.is_empty()
    }

    fn drain_all(&mut self) -> bool {
        if self.0.is_empty() {
            return false;
        }
        self.0.clear();
        true
    }
}

/// Default Antigravity SSE mid-stream idle timeout (seconds) after visible
/// answer text has started arriving. `agy acp` hardcodes a 10m0s SSE idle
/// timeout, so silently half-open proxy/upstream connections otherwise freeze
/// the UI for 10 full minutes.
const DEFAULT_AGY_STREAM_STALL_SECS: u64 = 90;
/// Default Antigravity idle timeout (seconds) while waiting for the model to
/// emit its first visible answer chunk (covers high-effort thinking, silent
/// backoff retries, and safety checks).
const DEFAULT_AGY_WAIT_STALL_SECS: u64 = 180;
/// Seconds to wait for `agy` to settle after sending `session/cancel` before
/// locally failing the turn and retiring the wedged connection.
const DEFAULT_AGY_STALL_CANCEL_GRACE_SECS: u64 = 15;
/// Default number of automatic retries per user turn when an Antigravity turn
/// stalls before producing any output or running any tools and cancels cleanly.
/// Set `WAKU_AGY_STALL_AUTO_RETRIES=0` to disable automatic retry.
const DEFAULT_AGY_STALL_AUTO_RETRIES: u8 = 1;
/// Default backoff (seconds) between a clean stall cancel and dispatching the
/// automatic continuation prompt.
const DEFAULT_AGY_STALL_RETRY_BACKOFF_SECS: u64 = 2;
/// Synthetic continuation sent to Antigravity when SQLite confirms the user's
/// original message is already persisted in the cascade trajectory.
const AGY_STALL_RETRY_CONTINUATION_PROMPT: &str =
    "(The previous response stream stalled before any output was produced and was cancelled. \
     Please respond to the user's preceding message without repeating any completed actions.)";
/// Synthetic continuation sent to Antigravity when a turn stalls mid-turn after
/// producing text or completed tool calls (with zero unfinished/cancelled tool steps).
const AGY_MIDTURN_STALL_CONTINUATION_PROMPT: &str =
    "(The previous response stream stalled after partial progress and was cancelled. \
     All prior completed tool results remain in context. Please continue from where you left off \
     without repeating any completed tool calls or side-effecting actions.)";
/// Default number of automatic worker-respawn retries per user turn when an
/// Antigravity worker's in-memory `fetchAvailableModels` cache transiently drops
/// the active `MODEL_PLACEHOLDER_*` key (`unknown model key ...: model not found`).
/// Set `WAKU_AGY_MODEL_CACHE_RETRIES=0` to disable automatic respawn retry.
const DEFAULT_AGY_MODEL_CACHE_RETRIES: u8 = 1;
/// Synthetic continuation sent to a freshly respawned Antigravity worker after
/// recovering from a stale in-memory model catalog cache error.
const AGY_MODEL_CACHE_RESPAWN_CONTINUATION_PROMPT: &str =
    "(The previous Antigravity worker hit a stale model cache error and was restarted. \
     Please continue from where you left off without repeating any completed actions.)";
const AGY_STALL_POLL_INTERVAL: Duration = Duration::from_secs(2);
/// Maximum consecutive SQLite read errors allowed to defer a stall cancellation
/// before proceeding anyway.
const MAX_CONSECUTIVE_DB_ERROR_VETOES: u8 = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AntigravityStallConfig {
    streaming_timeout: Option<Duration>,
    waiting_timeout: Option<Duration>,
    cancel_grace: Duration,
    poll_interval: Duration,
    max_auto_retries: u8,
    retry_backoff: Duration,
    max_model_cache_retries: u8,
}

impl AntigravityStallConfig {
    fn from_env() -> Self {
        Self {
            streaming_timeout: parse_optional_secs_env(
                "WAKU_AGY_STREAM_STALL_SECS",
                DEFAULT_AGY_STREAM_STALL_SECS,
            ),
            waiting_timeout: parse_optional_secs_env(
                "WAKU_AGY_WAIT_STALL_SECS",
                DEFAULT_AGY_WAIT_STALL_SECS,
            ),
            cancel_grace: Duration::from_secs(
                std::env::var("WAKU_AGY_STALL_CANCEL_GRACE_SECS")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .filter(|secs| *secs > 0)
                    .unwrap_or(DEFAULT_AGY_STALL_CANCEL_GRACE_SECS),
            ),
            poll_interval: AGY_STALL_POLL_INTERVAL,
            max_auto_retries: std::env::var("WAKU_AGY_STALL_AUTO_RETRIES")
                .ok()
                .and_then(|v| v.trim().parse::<u8>().ok())
                .unwrap_or(DEFAULT_AGY_STALL_AUTO_RETRIES),
            retry_backoff: Duration::from_secs(
                std::env::var("WAKU_AGY_STALL_RETRY_BACKOFF_SECS")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(DEFAULT_AGY_STALL_RETRY_BACKOFF_SECS),
            ),
            max_model_cache_retries: std::env::var("WAKU_AGY_MODEL_CACHE_RETRIES")
                .ok()
                .and_then(|v| v.trim().parse::<u8>().ok())
                .unwrap_or(DEFAULT_AGY_MODEL_CACHE_RETRIES),
        }
    }

    fn is_enabled(&self) -> bool {
        self.streaming_timeout.is_some() || self.waiting_timeout.is_some()
    }

    fn timeout_for(&self, phase: AcpTurnPhase) -> Option<Duration> {
        match phase {
            AcpTurnPhase::Idle => None,
            AcpTurnPhase::StreamingText => self.streaming_timeout,
            AcpTurnPhase::WaitingForModel => self.waiting_timeout,
        }
    }
}

fn parse_optional_secs_env(name: &str, default_secs: u64) -> Option<Duration> {
    match std::env::var(name) {
        Ok(raw) => match raw.trim().parse::<u64>() {
            Ok(0) => None,
            Ok(secs) => Some(Duration::from_secs(secs)),
            Err(_) => Some(Duration::from_secs(default_secs)),
        },
        Err(_) => Some(Duration::from_secs(default_secs)),
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum AcpTurnPhase {
    #[default]
    Idle,
    /// Prompt/steer/tool-completion sent; waiting for visible answer chunks
    /// (also holds during thought-only output before visible answer text).
    WaitingForModel,
    /// At least one non-empty `agent_message_chunk` arrived in the current
    /// model step with no tool call in flight.
    StreamingText,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct StallCancelState {
    reason: String,
    elapsed_secs: u64,
    single_pending_request: bool,
    cancel_update_seq: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StallRetryKind {
    ZeroOutput,
    MidTurnContinuation,
}

#[derive(Clone, Debug)]
struct PendingStallRetry {
    turn_id: u64,
    kind: StallRetryKind,
    expected_update_seq: u64,
    due_at: Instant,
    prompt_text: String,
    failure_reason: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PromptDispatchMode {
    UserTurn,
    Steer,
    StallAutoRetry,
    ModelCacheRespawnRetry,
}

#[derive(Clone, Debug)]
struct ModelCacheRespawnPlan {
    turn_id: u64,
    next_attempt: u8,
    turn_stall_retries_used: u8,
    retry_prompt: String,
    activity_id: String,
    activity_title: String,
    failure_reason: String,
    user_input_persisted: bool,
    turn_tools_seen: bool,
    turn_produced_content: bool,
    original_prompt: Option<String>,
}

struct RespawnContinuation {
    resume_session_id: String,
    model: Option<String>,
    reasoning_effort: Option<String>,
    service_tier: Option<String>,
    context_window: Option<String>,
    plan: ModelCacheRespawnPlan,
}

const UNKNOWN_MODEL_NOTICE_TAIL_MAX_BYTES: usize = 512;

fn is_antigravity_unknown_model_key_error(text: &str) -> bool {
    text.contains("unknown model key MODEL_PLACEHOLDER_") && text.contains("model not found")
}

fn is_antigravity_unknown_model_key_notice(text: &str) -> bool {
    text.contains('⚠') && is_antigravity_unknown_model_key_error(text)
}

/// Appends an ACP `agent_message_chunk` into a bounded rolling tail buffer so
/// `⚠` and `unknown model key MODEL_PLACEHOLDER_*: model not found` are still
/// detected when split across multiple chunks.
fn push_unknown_model_notice_chunk(tail: &mut String, chunk: &str) -> bool {
    tail.push_str(chunk);
    if tail.len() > UNKNOWN_MODEL_NOTICE_TAIL_MAX_BYTES {
        let mut cut = tail.len() - UNKNOWN_MODEL_NOTICE_TAIL_MAX_BYTES;
        while cut < tail.len() && !tail.is_char_boundary(cut) {
            cut += 1;
        }
        tail.drain(..cut);
    }
    is_antigravity_unknown_model_key_notice(tail)
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ModelCacheRespawnInput<'a> {
    provider: ProviderKind,
    confirmed_error: Option<&'a str>,
    user_cancel: bool,
    retries_used: u8,
    max_model_cache_retries: u8,
    has_live_detached_work: bool,
    sql_db_readable: Option<bool>,
    sql_has_user_input: bool,
    had_prior_output_or_tools: bool,
    original_prompt: Option<&'a str>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ModelCacheRespawnDecision {
    Respawn {
        next_attempt: u8,
        prompt_text: String,
        failure_reason: String,
    },
    DoNotRespawn,
}

fn decide_model_cache_respawn(input: &ModelCacheRespawnInput<'_>) -> ModelCacheRespawnDecision {
    if input.provider != ProviderKind::Antigravity {
        return ModelCacheRespawnDecision::DoNotRespawn;
    }
    let Some(error) = input
        .confirmed_error
        .filter(|err| is_antigravity_unknown_model_key_error(err))
    else {
        return ModelCacheRespawnDecision::DoNotRespawn;
    };
    if input.user_cancel
        || input.max_model_cache_retries == 0
        || input.retries_used >= input.max_model_cache_retries
        || input.has_live_detached_work
    {
        return ModelCacheRespawnDecision::DoNotRespawn;
    }
    // Always require a readable SQLite trajectory before respawning so we never
    // kill a worker with unknown detached-work state or duplicate an unverified prompt.
    if input.sql_db_readable != Some(true) {
        return ModelCacheRespawnDecision::DoNotRespawn;
    }
    let prompt_text = if input.sql_has_user_input || input.had_prior_output_or_tools {
        AGY_MODEL_CACHE_RESPAWN_CONTINUATION_PROMPT.to_owned()
    } else if let Some(original) = input.original_prompt.filter(|s| !s.is_empty()) {
        original.to_owned()
    } else {
        return ModelCacheRespawnDecision::DoNotRespawn;
    };
    ModelCacheRespawnDecision::Respawn {
        next_attempt: input.retries_used.saturating_add(1),
        prompt_text,
        failure_reason: error.to_owned(),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct StallRetryInput<'a> {
    provider: ProviderKind,
    stall_cancel: Option<&'a StallCancelState>,
    user_cancel: bool,
    retries_used: u8,
    max_auto_retries: u8,
    produced_content: bool,
    turn_tools_seen: bool,
    acp_tools_in_flight: bool,
    output_arrived_after_cancel: bool,
    response_ok_retryable_stop: bool,
    native_failure_present: bool,
    has_live_detached_work: bool,
    sql_db_readable: Option<bool>,
    sql_db_exists: bool,
    sql_has_user_input: bool,
    sql_has_tool_or_planner_output: bool,
    sql_has_unfinished_or_cancelled_tool_step: bool,
    original_prompt: Option<&'a str>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum StallRetryDecision {
    Retry {
        kind: StallRetryKind,
        next_attempt: u8,
        prompt_text: String,
        elapsed_secs: u64,
    },
    DoNotRetry,
}

fn decide_stall_retry(input: &StallRetryInput<'_>) -> StallRetryDecision {
    if input.provider != ProviderKind::Antigravity {
        return StallRetryDecision::DoNotRetry;
    }
    let Some(stall) = input.stall_cancel else {
        return StallRetryDecision::DoNotRetry;
    };
    if input.user_cancel
        || !stall.single_pending_request
        || input.max_auto_retries == 0
        || input.retries_used >= input.max_auto_retries
        || input.acp_tools_in_flight
        || input.output_arrived_after_cancel
        || !input.response_ok_retryable_stop
        || input.native_failure_present
        || input.has_live_detached_work
        || input.sql_has_unfinished_or_cancelled_tool_step
    {
        return StallRetryDecision::DoNotRetry;
    }
    if input.sql_db_readable != Some(true) {
        return StallRetryDecision::DoNotRetry;
    }
    let had_progress =
        input.produced_content || input.turn_tools_seen || input.sql_has_tool_or_planner_output;
    if had_progress {
        if !input.sql_db_exists
            || (!input.sql_has_user_input && !input.sql_has_tool_or_planner_output)
        {
            return StallRetryDecision::DoNotRetry;
        }
        return StallRetryDecision::Retry {
            kind: StallRetryKind::MidTurnContinuation,
            next_attempt: input.retries_used.saturating_add(1),
            prompt_text: AGY_MIDTURN_STALL_CONTINUATION_PROMPT.to_owned(),
            elapsed_secs: stall.elapsed_secs,
        };
    }
    let prompt_text = if input.sql_has_user_input {
        AGY_STALL_RETRY_CONTINUATION_PROMPT.to_owned()
    } else if let Some(original) = input.original_prompt.filter(|s| !s.is_empty()) {
        original.to_owned()
    } else {
        return StallRetryDecision::DoNotRetry;
    };
    StallRetryDecision::Retry {
        kind: StallRetryKind::ZeroOutput,
        next_attempt: input.retries_used.saturating_add(1),
        prompt_text,
        elapsed_secs: stall.elapsed_secs,
    }
}

/// Records retry-invalidating ACP updates that arrive while a stall retry is
/// parked in backoff so `RetryDue` aborts instead of dispatching a second prompt.
fn note_update_during_pending_stall_retry(state: &mut AcpStreamState, kind: Option<&str>) {
    if matches!(
        kind,
        Some(
            "agent_message_chunk"
                | "agent_thought_chunk"
                | "tool_call"
                | "tool_call_update"
                | "plan"
        )
    ) {
        state.stream_update_seq = state.stream_update_seq.wrapping_add(1);
    }
}

fn complete_active_retry_activity(state: &mut AcpStreamState, events: &impl DriverEventSink) {
    if let Some((id, title)) = state.active_retry_activity.take() {
        let _ = events.send(DriverEvent::Activity {
            id: Some(id),
            kind: ActivityKind::Tool,
            title,
            detail: None,
            complete: true,
        });
    }
}

fn format_stall_failure_reason(elapsed_secs: u64, retries_used: u8) -> String {
    if retries_used > 0 {
        tr!(
            "session.antigravity_stream_stalled_after_retries",
            seconds = elapsed_secs,
            retries = retries_used
        )
    } else {
        tr!("session.antigravity_stream_stalled", seconds = elapsed_secs)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StallAction {
    None,
    /// Idle threshold reached; caller should verify SQLite non-planner veto
    /// before issuing `CancelNotification`.
    TriggerCancel { elapsed_secs: u64 },
    /// `session/cancel` was already sent (by watchdog or user) and exceeded
    /// `cancel_grace` without settling; caller must locally settle and fence
    /// the wedged connection.
    ForceSettleUnresponsive {
        elapsed_secs: u64,
        user_initiated: bool,
    },
}

fn evaluate_antigravity_stall(
    state: &mut AcpStreamState,
    config: AntigravityStallConfig,
    now: Instant,
    has_pending_prompts: bool,
    has_pending_blockers: bool,
    current_fg_fingerprint: Option<u64>,
) -> StallAction {
    if !has_pending_prompts {
        return StallAction::None;
    }

    // Check cancellation grace deadline BEFORE returning on `user_cancel_requested`,
    // so clicking Stop on an already wedged worker still gets bounded recovery.
    if let Some(deadline) = state.cancel_deadline {
        if now >= deadline {
            let (elapsed_secs, user_initiated) = match state.stall_cancel.as_ref() {
                Some(cancel) if !state.user_cancel_requested => (cancel.elapsed_secs, false),
                _ => (
                    state
                        .last_activity_at
                        .map(|t| now.saturating_duration_since(t).as_secs().max(1))
                        .unwrap_or(config.cancel_grace.as_secs().max(1)),
                    true,
                ),
            };
            return StallAction::ForceSettleUnresponsive {
                elapsed_secs,
                user_initiated,
            };
        }
        return StallAction::None;
    }

    if state.user_cancel_requested {
        return StallAction::None;
    }

    // Track ONLY foreground-scoped SQLite writes as progress so unrelated
    // background tasks in the same DB cannot mask a stalled foreground stream.
    if current_fg_fingerprint.is_some() && current_fg_fingerprint != state.last_fg_fingerprint {
        state.last_fg_fingerprint = current_fg_fingerprint;
        state.last_activity_at = Some(now);
        state.db_error_vetoes = 0;
        return StallAction::None;
    }

    // Never fire while waiting on user approval/input or while an ACP tool call is running.
    if has_pending_blockers || !state.tools.is_empty() || state.unattributed_tool_active {
        state.last_activity_at = Some(now);
        state.db_error_vetoes = 0;
        return StallAction::None;
    }

    let Some(threshold) = config.timeout_for(state.turn_phase) else {
        return StallAction::None;
    };
    let last_activity = *state.last_activity_at.get_or_insert(now);
    let elapsed = now.saturating_duration_since(last_activity);
    if elapsed >= threshold {
        return StallAction::TriggerCancel {
            elapsed_secs: elapsed.as_secs().max(1),
        };
    }
    StallAction::None
}

type PendingPromptRequests = Arc<Mutex<PendingPrompts>>;

fn build_acp_mcp_servers(
    mcp_companion: Option<crate::mcp_companion::McpCompanionLaunch>,
    antigravity_computer_use: Option<&super::computer_use::ComputerUseConfig>,
) -> Vec<McpServer> {
    let mut mcp_servers: Vec<McpServer> = mcp_companion
        .into_iter()
        .map(|companion| {
            McpServer::Stdio(
                McpServerStdio::new(companion.server_name, companion.executable)
                    .args(companion.args),
            )
        })
        .collect();
    if let Some(computer_use) = antigravity_computer_use {
        let env = super::support::antigravity_computer_use_mcp_env(computer_use)
            .into_iter()
            .map(|(name, value)| EnvVariable::new(name, value))
            .collect();
        mcp_servers.push(McpServer::Stdio(
            McpServerStdio::new("waku_js_repl", &computer_use.repl_path).env(env),
        ));
    }
    mcp_servers
}

#[allow(clippy::too_many_arguments)]
async fn run_sdk_connection(
    agent: AcpAgent,
    provider: ProviderKind,
    cwd: std::path::PathBuf,
    mode: RuntimeMode,
    model: Option<String>,
    reasoning_effort: Option<String>,
    service_tier: Option<String>,
    context_window: Option<String>,
    resume_session_id: Option<String>,
    fork_context: Option<String>,
    mcp_companion: Option<crate::mcp_companion::McpCompanionLaunch>,
    antigravity_computer_use: Option<super::computer_use::ComputerUseConfig>,
    grok_title_home: Option<std::path::PathBuf>,
    agy_native_acp_streams_wakeups: bool,
    initial_respawn: Option<ModelCacheRespawnPlan>,
    command_tx: smol::channel::Sender<CommandMessage>,
    commands: smol::channel::Receiver<CommandMessage>,
    events: DriverEventSender,
) -> agent_client_protocol::Result<Option<RespawnContinuation>> {
    let suppress_session_updates = Arc::new(AtomicBool::new(false));
    let stream_state = Arc::new(Mutex::new(AcpStreamState::default()));
    let respawn_out: Arc<Mutex<Option<RespawnContinuation>>> = Arc::new(Mutex::new(None));
    let respawn_out_inner = respawn_out.clone();
    let pending_permissions: PendingPermissions = Arc::new(Mutex::new(HashMap::new()));
    let pending_user_inputs: PendingAcpUserInputs = Arc::new(Mutex::new(HashMap::new()));
    let prompt_requests = Arc::new(Mutex::new(PendingPrompts::default()));
    let agy_watcher_slot: Arc<
        Mutex<Option<Arc<crate::antigravity_watch::AntigravityTrajectoryWatcher>>>,
    > = Arc::new(Mutex::new(None));
    let title_refresh = super::title_refresh::NativeTitleRefresh::default();
    let auto_approve = mode != RuntimeMode::Ask;

    Client
        .builder()
        .name("waku")
        .on_receive_notification(
            {
                let events = events.clone();
                let suppress_session_updates = suppress_session_updates.clone();
                let stream_state = stream_state.clone();
                let agy_watcher_slot = agy_watcher_slot.clone();
                async move |notification: SessionNotification, _connection| {
                    if !suppress_session_updates.load(Ordering::Acquire) {
                        let update_kind = serde_json::to_value(&notification.update)
                            .ok()
                            .and_then(|v| {
                                v.get("sessionUpdate")
                                    .and_then(Value::as_str)
                                    .map(str::to_owned)
                            });
                        {
                            let mut state = stream_state.lock();
                            if state.pending_stall_retry.is_some() {
                                note_update_during_pending_stall_retry(
                                    &mut state,
                                    update_kind.as_deref(),
                                );
                                return Ok(());
                            }
                            if state.pending_model_cache_respawn.is_some() {
                                return Ok(());
                            }
                        }
                        if provider == ProviderKind::Antigravity
                            && let Some(watcher) = agy_watcher_slot.lock().clone()
                        {
                            let kind = update_kind.as_deref();
                            if matches!(
                                kind,
                                Some(
                                    "agent_message_chunk"
                                        | "agent_thought_chunk"
                                        | "tool_call"
                                        | "plan"
                                )
                            ) {
                                watcher.note_acp_autonomous_update(true);
                            } else if kind == Some("tool_call_update") {
                                watcher.note_acp_autonomous_update(false);
                            }
                        }
                        let mut state = stream_state.lock();
                        if state.pending_stall_retry.is_some() {
                            note_update_during_pending_stall_retry(
                                &mut state,
                                update_kind.as_deref(),
                            );
                            return Ok(());
                        }
                        if state.pending_model_cache_respawn.is_some() {
                            return Ok(());
                        }
                        handle_session_update(provider, notification, &events, &mut state)?;
                    }
                    Ok(())
                }
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_notification(
            {
                let events = events.clone();
                let prompt_requests = prompt_requests.clone();
                let grok_title_home = grok_title_home.clone();
                let title_refresh = title_refresh.clone();
                async move |notification: UntypedMessage, _connection| {
                    if notification.method() == "_x.ai/session/prompt_complete" {
                        if let Some(session_id) = finish_xai_prompt_complete(
                            notification.params(),
                            &prompt_requests,
                            &events,
                        ) {
                            start_grok_title_refresh(
                                grok_title_home.as_deref(),
                                &session_id,
                                &title_refresh,
                                events.clone(),
                            );
                        }
                    }
                    Ok(())
                }
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_request(
            {
                let events = events.clone();
                let pending_permissions = pending_permissions.clone();
                let stream_state = stream_state.clone();
                async move |request: RequestPermissionRequest, responder, _connection| {
                    {
                        let mut state = stream_state.lock();
                        if state.pending_stall_retry.is_some()
                            || state.pending_model_cache_respawn.is_some()
                            || state.settling_turn_id.is_some()
                        {
                            drop(state);
                            let _ = responder.respond(RequestPermissionResponse::new(
                                RequestPermissionOutcome::Cancelled,
                            ));
                            return Ok(());
                        }
                        state.last_activity_at = Some(Instant::now());
                    }
                    handle_permission_request(
                        request,
                        responder,
                        auto_approve,
                        &pending_permissions,
                        &events,
                    )
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let events = events.clone();
                let pending = pending_user_inputs.clone();
                let stream_state = stream_state.clone();
                async move |request: UntypedMessage, responder, _connection| {
                    let kind = match request.method() {
                        "cursor/ask_question" => AcpUserInputKind::Cursor,
                        "_x.ai/ask_user_question" | "x.ai/ask_user_question" => {
                            AcpUserInputKind::Xai
                        }
                        _ => {
                            return Ok(Handled::No {
                                message: (request, responder),
                                retry: false,
                            });
                        }
                    };
                    {
                        let mut state = stream_state.lock();
                        if state.pending_stall_retry.is_some()
                            || state.pending_model_cache_respawn.is_some()
                            || state.settling_turn_id.is_some()
                        {
                            drop(state);
                            responder.respond(cancelled_user_input_response(kind))?;
                            return Ok(Handled::Yes);
                        }
                        state.last_activity_at = Some(Instant::now());
                    }
                    let request_id = responder.id().to_string();
                    let params = match kind {
                        AcpUserInputKind::Cursor => request.params().clone(),
                        AcpUserInputKind::Xai => {
                            unwrap_xai_question_params(request.params()).clone()
                        }
                    };
                    let questions = match kind {
                        AcpUserInputKind::Cursor => cursor_user_input_questions(&params),
                        AcpUserInputKind::Xai => xai_user_input_questions(&params),
                    };
                    if questions.is_empty() {
                        responder.respond(cancelled_user_input_response(kind))?;
                        return Ok(Handled::Yes);
                    }
                    pending.lock().insert(
                        request_id.clone(),
                        PendingAcpUserInput {
                            kind,
                            params,
                            responder,
                        },
                    );
                    if events
                        .send(DriverEvent::UserInputRequested {
                            request_id: request_id.clone(),
                            questions,
                        })
                        .is_err()
                        && let Some(pending) = pending.lock().remove(&request_id)
                    {
                        let _ = pending
                            .responder
                            .respond(cancelled_user_input_response(pending.kind));
                    }
                    Ok(Handled::Yes)
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .connect_with(agent, async move |connection: ConnectionTo<Agent>| {
            let mut client_capabilities = ClientCapabilities::new().terminal(false);
            if provider == ProviderKind::Cursor {
                // Cursor only exposes its parameterized model controls to
                // clients that opt in. Waku applies the returned config option
                // ids rather than assuming Cursor's private ids stay stable.
                let mut meta = Map::new();
                meta.insert("parameterizedModelPicker".to_owned(), Value::Bool(true));
                client_capabilities = client_capabilities.meta(meta);
            }
            let initialize = connection
                .send_request(
                    InitializeRequest::new(ProtocolVersion::V1)
                        .client_capabilities(client_capabilities)
                        .client_info(Implementation::new("waku", env!("CARGO_PKG_VERSION"))),
                )
                .block_task()
                .await?;
            let mcp_servers =
                build_acp_mcp_servers(mcp_companion, antigravity_computer_use.as_ref());
            let pre_open_repair = if provider == ProviderKind::Antigravity
                && let Some(existing_sid) = resume_session_id.clone()
                && let Some(dir) = crate::antigravity_watch::antigravity_conversations_dir()
            {
                match smol::unblock(move || {
                    crate::antigravity_media::sanitize_antigravity_session_media(&dir, &existing_sid)
                })
                .await
                {
                    Ok(report) => crate::antigravity_media::format_media_repair_summary(&report),
                    Err(err) => {
                        eprintln!(
                            "Antigravity pre-open trajectory media repair skipped: {err}"
                        );
                        None
                    }
                }
            } else {
                None
            };
            let resume_policy = if provider == ProviderKind::DeepSeek {
                ResumePolicy::DeepSeek
            } else if initial_respawn.is_some() {
                ResumePolicy::Strict
            } else {
                ResumePolicy::AllowNew
            };
            let (mut session_id, modes, mut config_options) = establish_session(
                &connection,
                &initialize,
                resume_session_id.as_deref(),
                &cwd,
                &mcp_servers,
                &suppress_session_updates,
                resume_policy,
            )
            .await?;

            if let Some(mode_id) = desired_access_mode(provider, modes.as_ref(), mode) {
                // Mode selection is opportunistic: an agent can advertise a
                // mode but reject a later transition without invalidating the
                // session itself.
                let _ = connection
                    .send_request(SetSessionModeRequest::new(session_id.clone(), mode_id))
                    .block_task()
                    .await;
            }
            let native_session_id = session_id.to_string();
            if initial_respawn.is_none() {
                let _ = events.send(DriverEvent::Connected {
                    provider_cursor: Some(ProviderResumeCursor::from_session_id(
                        provider,
                        native_session_id.clone(),
                    )),
                });
            }
            if let Some((title, detail)) = pre_open_repair {
                let _ = events.send(DriverEvent::Activity {
                    id: None,
                    kind: ActivityKind::Tool,
                    title,
                    detail: Some(detail),
                    complete: true,
                });
            }

            let mut current_model = model;
            let mut current_effort = reasoning_effort;
            let mut current_tier = service_tier;
            let mut current_window = context_window;
            let model_applied = apply_model(
                &connection,
                provider,
                &session_id,
                config_options.as_deref(),
                current_model.as_deref(),
                current_effort.as_deref(),
                current_tier.as_deref(),
                current_window.as_deref(),
                &events,
            )
            .await;
            let mut fork_context = fork_context;
            let agy_watcher = if provider == ProviderKind::Antigravity {
                crate::antigravity_watch::antigravity_conversations_dir().map(|dir| {
                    let watcher = Arc::new(
                        crate::antigravity_watch::AntigravityTrajectoryWatcher::start_with_mode(
                            dir,
                            &native_session_id,
                            events.clone(),
                            agy_native_acp_streams_wakeups,
                        ),
                    );
                    agy_watcher_slot.lock().replace(watcher.clone());
                    watcher
                })
            } else {
                None
            };

            let stall_config = AntigravityStallConfig::from_env();
            let (retry_wake_tx, retry_wake_rx) = smol::channel::unbounded::<()>();
            let mut deferred_commands: std::collections::VecDeque<CommandMessage> =
                std::collections::VecDeque::new();

            // If we just respawned a fresh Antigravity worker to recover from a
            // stale in-memory model catalog cache, resume the still-open turn now.
            if let Some(plan) = initial_respawn {
                let mut cancelled_during_respawn = false;
                let mut shutdown_during_respawn = false;
                while let Ok(cmd) = commands.try_recv() {
                    match cmd {
                        CommandMessage::Cancel => cancelled_during_respawn = true,
                        CommandMessage::Shutdown => {
                            shutdown_during_respawn = true;
                            break;
                        }
                        CommandMessage::RespawnForModelCache(_) => {}
                        other => deferred_commands.push_back(other),
                    }
                }
                if shutdown_during_respawn || cancelled_during_respawn {
                    let _ = events.send(DriverEvent::Activity {
                        id: Some(plan.activity_id),
                        kind: ActivityKind::Tool,
                        title: plan.activity_title,
                        detail: None,
                        complete: true,
                    });
                    let _ = events.send(DriverEvent::TurnFinished {
                        success: true,
                        summary: None,
                    });
                    if shutdown_during_respawn {
                        return Ok(());
                    }
                } else if !model_applied {
                    // Fresh worker still does not advertise the requested model
                    // (e.g. genuinely retired upstream): close the turn cleanly without looping.
                    let _ = events.send(DriverEvent::Activity {
                        id: Some(plan.activity_id),
                        kind: ActivityKind::Tool,
                        title: plan.activity_title,
                        detail: None,
                        complete: true,
                    });
                    let _ = events.send(DriverEvent::TurnFinished {
                        success: false,
                        summary: Some(plan.failure_reason),
                    });
                } else {
                    {
                        let mut state = stream_state.lock();
                        state.turn_id = plan.turn_id;
                        state.turn_stall_retries_used = plan.turn_stall_retries_used;
                        state.turn_model_cache_retries_used = plan.next_attempt;
                        state.turn_user_input_persisted = plan.user_input_persisted;
                        state.turn_tools_seen = plan.turn_tools_seen;
                        state.turn_produced_content = plan.turn_produced_content;
                        state.turn_original_prompt = plan.original_prompt;
                        state.active_retry_activity =
                            Some((plan.activity_id.clone(), plan.activity_title.clone()));
                    }
                    if let Some(watcher) = agy_watcher.as_ref() {
                        watcher.mark_foreground_start();
                    }
                    if let Err(error) = send_prompt(
                        &connection,
                        &session_id,
                        plan.retry_prompt,
                        PromptDispatchMode::ModelCacheRespawnRetry,
                        &prompt_requests,
                        &events,
                        provider,
                        &native_session_id,
                        grok_title_home.clone(),
                        title_refresh.clone(),
                        stream_state.clone(),
                        agy_watcher.clone(),
                        command_tx.clone(),
                        stall_config,
                        retry_wake_tx.clone(),
                    ) {
                        let mut state = stream_state.lock();
                        complete_active_retry_activity(&mut state, &events);
                        drop(state);
                        if let Some(watcher) = agy_watcher.as_ref() {
                            watcher.on_foreground_settled(plan.turn_produced_content, true);
                        }
                        let detail = error.to_string();
                        let _ = events.send(DriverEvent::Error(detail.clone()));
                        let _ = events.send(DriverEvent::TurnFinished {
                            success: false,
                            summary: Some(detail),
                        });
                    }
                }
            }

            let mut next_watchdog_tick: Option<Instant> = None;
            enum LoopEvent {
                Command(Result<CommandMessage, smol::channel::RecvError>),
                RetryWake,
                WatchdogTick,
                RetryDue,
            }

            loop {
                let command = if let Some(command) = deferred_commands.pop_front() {
                    command
                } else {
                    let pending_retry_due = stream_state
                        .lock()
                        .pending_stall_retry
                        .as_ref()
                        .map(|retry| retry.due_at);
                    let watch_stall = provider == ProviderKind::Antigravity
                        && stall_config.is_enabled()
                        && !prompt_requests.lock().is_empty();
                    let event = if watch_stall {
                        let deadline = *next_watchdog_tick
                            .get_or_insert_with(|| Instant::now() + stall_config.poll_interval);
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        smol::future::race(
                            smol::future::race(
                                async { LoopEvent::Command(commands.recv().await) },
                                async {
                                    let _ = retry_wake_rx.recv().await;
                                    LoopEvent::RetryWake
                                },
                            ),
                            async {
                                smol::Timer::after(remaining).await;
                                LoopEvent::WatchdogTick
                            },
                        )
                        .await
                    } else if let Some(retry_due) = pending_retry_due {
                        next_watchdog_tick = None;
                        let remaining = retry_due.saturating_duration_since(Instant::now());
                        smol::future::race(
                            smol::future::race(
                                async { LoopEvent::Command(commands.recv().await) },
                                async {
                                    let _ = retry_wake_rx.recv().await;
                                    LoopEvent::RetryWake
                                },
                            ),
                            async {
                                smol::Timer::after(remaining).await;
                                LoopEvent::RetryDue
                            },
                        )
                        .await
                    } else {
                        next_watchdog_tick = None;
                        smol::future::race(
                            async { LoopEvent::Command(commands.recv().await) },
                            async {
                                let _ = retry_wake_rx.recv().await;
                                LoopEvent::RetryWake
                            },
                        )
                        .await
                    };

                    match event {
                        LoopEvent::Command(Ok(command)) => command,
                        LoopEvent::Command(Err(_)) => break,
                        LoopEvent::RetryWake => continue,
                        LoopEvent::RetryDue => {
                            // Already-queued user commands (Cancel, Steer, Prompt, Shutdown)
                            // always take precedence over dispatching a synthetic retry.
                            if let Ok(command) = commands.try_recv() {
                                command
                            } else {
                                enum RetryDueOutcome {
                                    Dispatch(PendingStallRetry),
                                    Abort {
                                        user_cancelled: bool,
                                        produced: bool,
                                        failure_reason: String,
                                    },
                                    None,
                                }
                                let outcome = {
                                    let has_pending_prompts = !prompt_requests.lock().is_empty();
                                    let has_pending_blockers = !pending_permissions.lock().is_empty()
                                        || !pending_user_inputs.lock().is_empty();
                                    let mut state = stream_state.lock();
                                    let Some(retry) = state.pending_stall_retry.take() else {
                                        continue;
                                    };
                                    let zero_output_clean = retry.kind
                                        != StallRetryKind::ZeroOutput
                                        || (!state.turn_produced_content && !state.turn_tools_seen);
                                    let eligible = retry.turn_id == state.turn_id
                                        && !state.user_cancel_requested
                                        && !state.connection_wedged
                                        && state.tools.is_empty()
                                        && !state.unattributed_tool_active
                                        && state.stream_update_seq == retry.expected_update_seq
                                        && zero_output_clean
                                        && !has_pending_prompts
                                        && !has_pending_blockers;
                                    if eligible {
                                        state.settling_turn_id = Some(retry.turn_id);
                                        RetryDueOutcome::Dispatch(retry)
                                    } else {
                                        complete_active_retry_activity(&mut state, &events);
                                        let user_cancelled = state.user_cancel_requested;
                                        state.user_cancel_requested = false;
                                        if !has_pending_prompts {
                                            RetryDueOutcome::Abort {
                                                user_cancelled,
                                                produced: state.turn_produced_content,
                                                failure_reason: retry.failure_reason,
                                            }
                                        } else {
                                            RetryDueOutcome::None
                                        }
                                    }
                                };
                                let retry = match outcome {
                                    RetryDueOutcome::Dispatch(retry) => retry,
                                    RetryDueOutcome::Abort {
                                        user_cancelled,
                                        produced,
                                        failure_reason,
                                    } => {
                                        if let Some(watcher) = agy_watcher.as_ref() {
                                            watcher.on_foreground_settled(produced, !user_cancelled);
                                        }
                                        if user_cancelled {
                                            let _ = events.send(DriverEvent::TurnFinished {
                                                success: true,
                                                summary: None,
                                            });
                                        } else {
                                            let _ = events.send(DriverEvent::Error(
                                                failure_reason.clone(),
                                            ));
                                            let _ = events.send(DriverEvent::TurnFinished {
                                                success: false,
                                                summary: Some(failure_reason),
                                            });
                                        }
                                        continue;
                                    }
                                    RetryDueOutcome::None => continue,
                                };
                                // Re-inspect the original attempt in SQLite before advancing
                                // `foreground_start_idx` so SQLite-only changes during backoff
                                // (e.g. a cancelled tool or newly started detached work) still veto dispatch.
                                let sqlite_still_safe = match agy_watcher.as_ref() {
                                    Some(watcher) => {
                                        let inspect_watcher = watcher.clone();
                                        let insp = smol::unblock(move || {
                                            inspect_watcher.inspect_foreground_attempt()
                                        })
                                        .await;
                                        insp.db_readable
                                            && !insp.has_live_detached_work
                                            && insp.native_failure.is_none()
                                            && !insp.has_unfinished_or_cancelled_tool_step
                                            && match retry.kind {
                                                StallRetryKind::ZeroOutput => {
                                                    !insp.has_tool_or_planner_output
                                                }
                                                StallRetryKind::MidTurnContinuation => {
                                                    insp.db_exists
                                                        && (insp.has_user_input_step
                                                            || insp.has_tool_or_planner_output)
                                                }
                                            }
                                    }
                                    None => false,
                                };
                                let recheck = {
                                    let has_pending_prompts = !prompt_requests.lock().is_empty();
                                    let has_pending_blockers = !pending_permissions.lock().is_empty()
                                        || !pending_user_inputs.lock().is_empty();
                                    let mut state = stream_state.lock();
                                    if state.turn_id != retry.turn_id
                                        || state.settling_turn_id != Some(retry.turn_id)
                                    {
                                        RetryDueOutcome::None
                                    } else {
                                        state.settling_turn_id = None;
                                        let zero_output_clean = retry.kind
                                            != StallRetryKind::ZeroOutput
                                            || (!state.turn_produced_content
                                                && !state.turn_tools_seen);
                                        let still_eligible = sqlite_still_safe
                                            && !state.user_cancel_requested
                                            && !state.connection_wedged
                                            && state.tools.is_empty()
                                            && !state.unattributed_tool_active
                                            && state.stream_update_seq == retry.expected_update_seq
                                            && zero_output_clean
                                            && !has_pending_prompts
                                            && !has_pending_blockers;
                                        if still_eligible {
                                            RetryDueOutcome::Dispatch(retry)
                                        } else {
                                            complete_active_retry_activity(&mut state, &events);
                                            let user_cancelled = state.user_cancel_requested;
                                            state.user_cancel_requested = false;
                                            if !has_pending_prompts {
                                                RetryDueOutcome::Abort {
                                                    user_cancelled,
                                                    produced: state.turn_produced_content,
                                                    failure_reason: retry.failure_reason,
                                                }
                                            } else {
                                                RetryDueOutcome::None
                                            }
                                        }
                                    }
                                };
                                let retry = match recheck {
                                    RetryDueOutcome::Dispatch(retry) => retry,
                                    RetryDueOutcome::Abort {
                                        user_cancelled,
                                        produced,
                                        failure_reason,
                                    } => {
                                        if let Some(watcher) = agy_watcher.as_ref() {
                                            watcher.on_foreground_settled(produced, !user_cancelled);
                                        }
                                        if user_cancelled {
                                            let _ = events.send(DriverEvent::TurnFinished {
                                                success: true,
                                                summary: None,
                                            });
                                        } else {
                                            let _ = events.send(DriverEvent::Error(
                                                failure_reason.clone(),
                                            ));
                                            let _ = events.send(DriverEvent::TurnFinished {
                                                success: false,
                                                summary: Some(failure_reason),
                                            });
                                        }
                                        continue;
                                    }
                                    RetryDueOutcome::None => continue,
                                };
                                if let Some(watcher) = agy_watcher.as_ref() {
                                    watcher.mark_foreground_start();
                                }
                                if let Err(error) = send_prompt(
                                    &connection,
                                    &session_id,
                                    retry.prompt_text,
                                    PromptDispatchMode::StallAutoRetry,
                                    &prompt_requests,
                                    &events,
                                    provider,
                                    &native_session_id,
                                    grok_title_home.clone(),
                                    title_refresh.clone(),
                                    stream_state.clone(),
                                    agy_watcher.clone(),
                                    command_tx.clone(),
                                    stall_config,
                                    retry_wake_tx.clone(),
                                ) {
                                    let turn_produced = {
                                        let mut state = stream_state.lock();
                                        complete_active_retry_activity(&mut state, &events);
                                        state.turn_produced_content
                                    };
                                    if let Some(watcher) = agy_watcher.as_ref() {
                                        watcher.on_foreground_settled(turn_produced, true);
                                    }
                                    let detail = error.to_string();
                                    let _ = events.send(DriverEvent::Error(detail.clone()));
                                    let _ = events.send(DriverEvent::TurnFinished {
                                        success: false,
                                        summary: Some(detail),
                                    });
                                }
                                continue;
                            }
                        }
                        LoopEvent::WatchdogTick => {
                        next_watchdog_tick = None;
                        let now = Instant::now();
                        // Only query SQLite foreground fingerprint when the on-disk
                        // stat stamp changed, keeping idle ticks zero-DB-overhead.
                        let current_fg_fingerprint = if let Some(watcher) = agy_watcher.as_ref() {
                            let stamp = watcher.db_stamp();
                            let stamp_changed = {
                                let mut state = stream_state.lock();
                                if stamp.is_some() && stamp != state.last_db_stamp {
                                    state.last_db_stamp = stamp;
                                    true
                                } else {
                                    false
                                }
                            };
                            if stamp_changed {
                                let probe_watcher = watcher.clone();
                                smol::unblock(move || probe_watcher.foreground_progress_probe())
                                    .await
                                    .foreground_fingerprint
                            } else {
                                stream_state.lock().last_fg_fingerprint
                            }
                        } else {
                            None
                        };
                        let action = {
                            let has_pending_prompts = !prompt_requests.lock().is_empty();
                            let has_pending_blockers = !pending_permissions.lock().is_empty()
                                || !pending_user_inputs.lock().is_empty();
                            let mut state = stream_state.lock();
                            evaluate_antigravity_stall(
                                &mut state,
                                stall_config,
                                now,
                                has_pending_prompts,
                                has_pending_blockers,
                                current_fg_fingerprint,
                            )
                        };
                        match action {
                            StallAction::None => {}
                            StallAction::TriggerCancel { elapsed_secs } => {
                                if let Some(watcher) = agy_watcher.as_ref() {
                                    let probe_watcher = watcher.clone();
                                    let probe = smol::unblock(move || {
                                        probe_watcher.foreground_progress_probe()
                                    })
                                    .await;
                                    let mut state = stream_state.lock();
                                    if probe.foreground_fingerprint.is_some()
                                        && probe.foreground_fingerprint != state.last_fg_fingerprint
                                    {
                                        state.last_fg_fingerprint = probe.foreground_fingerprint;
                                        state.last_activity_at = Some(Instant::now());
                                        state.db_error_vetoes = 0;
                                        continue;
                                    }
                                    if probe.running_tool_step {
                                        // Preserve `turn_phase` across veto so disabling
                                        // waiting_timeout cannot permanently exempt mid-stream stalls.
                                        state.last_activity_at = Some(Instant::now());
                                        state.db_error_vetoes = 0;
                                        continue;
                                    }
                                    if probe.db_read_error
                                        && state.db_error_vetoes < MAX_CONSECUTIVE_DB_ERROR_VETOES
                                    {
                                        state.db_error_vetoes += 1;
                                        continue;
                                    }
                                }
                                let should_cancel = {
                                    let pending_count = prompt_requests.lock().len();
                                    let has_pending_prompts = pending_count > 0;
                                    let has_pending_blockers =
                                        !pending_permissions.lock().is_empty()
                                            || !pending_user_inputs.lock().is_empty();
                                    let mut state = stream_state.lock();
                                    if has_pending_prompts
                                        && !has_pending_blockers
                                        && !state.user_cancel_requested
                                        && state.stall_cancel.is_none()
                                        && state.cancel_deadline.is_none()
                                        && state.tools.is_empty()
                                        && !state.unattributed_tool_active
                                    {
                                        let reason = format_stall_failure_reason(
                                            elapsed_secs,
                                            state.turn_stall_retries_used,
                                        );
                                        state.stall_cancel = Some(StallCancelState {
                                            reason,
                                            elapsed_secs,
                                            single_pending_request: pending_count == 1,
                                            cancel_update_seq: state.stream_update_seq,
                                        });
                                        state.cancel_deadline =
                                            Some(Instant::now() + stall_config.cancel_grace);
                                        true
                                    } else {
                                        false
                                    }
                                };
                                if should_cancel {
                                    let _ = connection.send_notification(CancelNotification::new(
                                        session_id.clone(),
                                    ));
                                    cancel_pending_permissions(&pending_permissions);
                                    cancel_pending_user_inputs(&pending_user_inputs);
                                }
                            }
                            StallAction::ForceSettleUnresponsive {
                                elapsed_secs,
                                user_initiated,
                            } => {
                                if prompt_requests.lock().drain_all() {
                                    // Fence off any late foreground chunks from the wedged turn.
                                    suppress_session_updates.store(true, Ordering::Release);
                                    let produced = {
                                        let mut state = stream_state.lock();
                                        let produced = state.produced_content;
                                        state.stall_cancel = None;
                                        state.pending_stall_retry = None;
                                        state.pending_model_cache_respawn = None;
                                        state.settling_turn_id = None;
                                        complete_active_retry_activity(&mut state, &events);
                                        state.cancel_deadline = None;
                                        state.user_cancel_requested = false;
                                        state.turn_phase = AcpTurnPhase::Idle;
                                        state.last_activity_at = None;
                                        state.unattributed_tool_active = false;
                                        state.db_error_vetoes = 0;
                                        state.connection_wedged = true;
                                        produced
                                    };
                                    let settlement = agy_watcher.as_ref().map(|watcher| {
                                        watcher.on_foreground_settled(produced, !user_initiated)
                                    });
                                    let has_live_detached = settlement
                                        .as_ref()
                                        .is_some_and(|s| s.has_live_detached_work);
                                    if has_live_detached
                                        && let Some(watcher) = agy_watcher.as_ref()
                                    {
                                        // Since foreground ACP updates are permanently fenced on
                                        // this wedged connection, fall back to SQLite streaming
                                        // for any subsequent autonomous wakeup turns.
                                        watcher.disable_native_acp_streams();
                                    }
                                    if user_initiated {
                                        let _ = events.send(DriverEvent::TurnFinished {
                                            success: true,
                                            summary: None,
                                        });
                                    } else {
                                        let reason = settlement
                                            .as_ref()
                                            .filter(|s| s.is_invalid_media)
                                            .and_then(|s| s.native_failure.clone())
                                            .unwrap_or_else(|| {
                                                tr!(
                                                    "session.antigravity_stream_stalled_unresponsive",
                                                    seconds = elapsed_secs
                                                )
                                            });
                                        let _ = events.send(DriverEvent::Error(reason.clone()));
                                        let _ = events.send(DriverEvent::TurnFinished {
                                            success: false,
                                            summary: Some(reason),
                                        });
                                    }
                                    // Retire the wedged ACP process immediately unless detached
                                    // background work is live (in which case foreground updates
                                    // remain fenced and the next prompt forces a clean respawn).
                                    if !has_live_detached {
                                        break;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    }
                };

                match command {
                    CommandMessage::Prompt(text) => {
                        if stream_state.lock().connection_wedged {
                            let reason = tr!(
                                "session.antigravity_stream_stalled_unresponsive",
                                seconds = stall_config.cancel_grace.as_secs().max(1)
                            );
                            let _ = events.send(DriverEvent::Error(reason));
                            break;
                        }
                        let superseded_open_turn = {
                            let mut state = stream_state.lock();
                            let had_retry = state.pending_stall_retry.take().is_some();
                            let had_respawn = state.pending_model_cache_respawn.take().is_some();
                            let had_settling = state.settling_turn_id.take().is_some();
                            if had_retry || had_respawn || had_settling {
                                complete_active_retry_activity(&mut state, &events);
                            }
                            (
                                had_retry || had_respawn || had_settling,
                                state.turn_produced_content,
                            )
                        };
                        if superseded_open_turn.0 {
                            if let Some(watcher) = agy_watcher.as_ref() {
                                watcher.on_foreground_settled(superseded_open_turn.1, false);
                            }
                            let _ = events.send(DriverEvent::TurnFinished {
                                success: true,
                                summary: None,
                            });
                        }
                        let text = fork_context
                            .take()
                            .map(|context| {
                                crate::cursor_session::prompt_with_fork_context(&context, &text)
                            })
                            .unwrap_or(text);
                        if let Some(watcher) = agy_watcher.as_ref() {
                            watcher.mark_foreground_start();
                        }
                        let _ = events.send(DriverEvent::TurnStarted);
                        if let Err(error) = send_prompt(
                            &connection,
                            &session_id,
                            text,
                            PromptDispatchMode::UserTurn,
                            &prompt_requests,
                            &events,
                            provider,
                            &native_session_id,
                            grok_title_home.clone(),
                            title_refresh.clone(),
                            stream_state.clone(),
                            agy_watcher.clone(),
                            command_tx.clone(),
                            stall_config,
                            retry_wake_tx.clone(),
                        ) {
                            let _ = events.send(DriverEvent::Error(error.to_string()));
                            let _ = events.send(DriverEvent::TurnFinished {
                                success: false,
                                summary: None,
                            });
                        }
                    }
                    CommandMessage::Steer(text) => {
                        let (wedged, cancel_in_flight, had_pending_retry, prev_produced) = {
                            let mut state = stream_state.lock();
                            if state.connection_wedged {
                                (true, false, false, false)
                            } else if state.stall_cancel.is_some()
                                || state.cancel_deadline.is_some()
                                || state.user_cancel_requested
                                || state.settling_turn_id.is_some()
                                || state.pending_model_cache_respawn.is_some()
                            {
                                (false, true, false, false)
                            } else {
                                let had_retry = state.pending_stall_retry.take().is_some();
                                if had_retry {
                                    complete_active_retry_activity(&mut state, &events);
                                }
                                (false, false, had_retry, state.turn_produced_content)
                            }
                        };
                        if wedged {
                            let _ = events.send(DriverEvent::SteerRejected {
                                message: text,
                                reason: format!(
                                    "{} connection is reconnecting after a stalled turn.",
                                    provider.display_name()
                                ),
                            });
                            break;
                        }
                        if cancel_in_flight {
                            let _ = events.send(DriverEvent::SteerRejected {
                                message: text,
                                reason: format!(
                                    "{} is cancelling the current turn.",
                                    provider.display_name()
                                ),
                            });
                            continue;
                        }
                        let parked_bg = agy_watcher
                            .as_ref()
                            .is_some_and(|watcher| watcher.has_live_detached_work());
                        if !had_pending_retry && prompt_requests.lock().is_empty() && !parked_bg {
                            let _ = events.send(DriverEvent::SteerRejected {
                                message: text,
                                reason: format!(
                                    "{} has no active turn to steer.",
                                    provider.display_name()
                                ),
                            });
                            continue;
                        }
                        if let Some(watcher) = agy_watcher.as_ref() {
                            watcher.mark_foreground_start();
                        }
                        match send_prompt(
                            &connection,
                            &session_id,
                            text.clone(),
                            PromptDispatchMode::Steer,
                            &prompt_requests,
                            &events,
                            provider,
                            &native_session_id,
                            grok_title_home.clone(),
                            title_refresh.clone(),
                            stream_state.clone(),
                            agy_watcher.clone(),
                            command_tx.clone(),
                            stall_config,
                            retry_wake_tx.clone(),
                        ) {
                            Ok(()) => {
                                let _ = events.send(DriverEvent::SteerAccepted { message: text });
                            }
                            Err(error) => {
                                let detail = error.to_string();
                                let _ = events.send(DriverEvent::SteerRejected {
                                    message: text,
                                    reason: detail.clone(),
                                });
                                if had_pending_retry {
                                    if let Some(watcher) = agy_watcher.as_ref() {
                                        watcher.on_foreground_settled(prev_produced, true);
                                    }
                                    let _ = events.send(DriverEvent::TurnFinished {
                                        success: false,
                                        summary: Some(detail),
                                    });
                                }
                            }
                        }
                    }
                    CommandMessage::RefreshBackgroundWork => {
                        if let Some(watcher) = agy_watcher.as_ref() {
                            watcher.refresh_now();
                        }
                    }
                    CommandMessage::RecoverCorruptMedia { after_idx } => {
                        let busy_or_wedged = {
                            let state = stream_state.lock();
                            state.connection_wedged
                                || state.pending_stall_retry.is_some()
                                || state.pending_model_cache_respawn.is_some()
                                || state.settling_turn_id.is_some()
                        };
                        if provider != ProviderKind::Antigravity
                            || !prompt_requests.lock().is_empty()
                            || busy_or_wedged
                        {
                            continue;
                        }
                        let Some(dir) = agy_watcher
                            .as_ref()
                            .map(|w| w.conversations_dir().to_path_buf())
                            .or_else(crate::antigravity_watch::antigravity_conversations_dir)
                        else {
                            continue;
                        };
                        let check_dir = dir.clone();
                        let check_sid = native_session_id.clone();
                        let still_corrupt = smol::unblock(move || {
                            crate::antigravity_media::has_corrupt_antigravity_session_media(
                                &check_dir, &check_sid, after_idx,
                            )
                        })
                        .await;
                        if !still_corrupt {
                            continue;
                        }

                        let supports_close = initialize
                            .agent_capabilities
                            .session_capabilities
                            .close
                            .is_some();
                        let supports_reload = initialize
                            .agent_capabilities
                            .session_capabilities
                            .resume
                            .is_some()
                            || initialize.agent_capabilities.load_session;
                        let close_failure = if supports_close && supports_reload {
                            let close_req = CloseSessionRequest::new(session_id.clone());
                            let close_fut = async {
                                match connection.send_request(close_req).block_task().await {
                                    Ok(_) => None,
                                    Err(err) => Some(format!("session/close failed: {err}")),
                                }
                            };
                            let timeout_fut = async {
                                smol::Timer::after(Duration::from_secs(5)).await;
                                Some("session/close timed out".to_string())
                            };
                            smol::future::race(close_fut, timeout_fut).await
                        } else {
                            Some("session close and reload capabilities are unavailable".into())
                        };
                        if let Some(reason) = close_failure {
                            let _ = events.send(DriverEvent::Activity {
                                id: None,
                                kind: ActivityKind::Tool,
                                title: "Could not safely repair unreadable images in session history"
                                    .into(),
                                detail: Some(format!("History was left unchanged: {reason}")),
                                complete: true,
                            });
                            continue;
                        }

                        let repair_sid = native_session_id.clone();
                        let repair_outcome = smol::unblock(move || {
                            crate::antigravity_media::sanitize_antigravity_session_media_after(
                                &dir,
                                &repair_sid,
                                after_idx,
                            )
                        })
                        .await;
                        match establish_session(
                            &connection,
                            &initialize,
                            Some(&native_session_id),
                            &cwd,
                            &mcp_servers,
                            &suppress_session_updates,
                            ResumePolicy::AllowNew,
                        )
                        .await
                        {
                            Ok((reloaded_id, reloaded_modes, reloaded_opts)) => {
                                session_id = reloaded_id;
                                config_options = reloaded_opts;
                                if let Some(mode_id) =
                                    desired_access_mode(provider, reloaded_modes.as_ref(), mode)
                                {
                                    let _ = connection
                                        .send_request(SetSessionModeRequest::new(
                                            session_id.clone(),
                                            mode_id,
                                        ))
                                        .block_task()
                                        .await;
                                }
                                apply_model(
                                    &connection,
                                    provider,
                                    &session_id,
                                    config_options.as_deref(),
                                    current_model.as_deref(),
                                    current_effort.as_deref(),
                                    current_tier.as_deref(),
                                    current_window.as_deref(),
                                    &events,
                                )
                                .await;
                            }
                            Err(err) => {
                                let _ = events.send(DriverEvent::Error(format!(
                                    "Antigravity session reload after media repair failed: {err}"
                                )));
                            }
                        }
                        match repair_outcome {
                            Ok(report) => {
                                if let Some((title, detail)) =
                                    crate::antigravity_media::format_media_repair_summary(&report)
                                {
                                    let _ = events.send(DriverEvent::Activity {
                                        id: None,
                                        kind: ActivityKind::Tool,
                                        title,
                                        detail: Some(detail),
                                        complete: true,
                                    });
                                }
                            }
                            Err(err) => {
                                let _ = events.send(DriverEvent::Activity {
                                    id: None,
                                    kind: ActivityKind::Tool,
                                    title: "Antigravity trajectory media repair failed".into(),
                                    detail: Some(err),
                                    complete: true,
                                });
                            }
                        }
                    }
                    CommandMessage::Cancel => {
                        let (had_in_flight, cancelled_pending_retry, prev_produced) = {
                            let mut state = stream_state.lock();
                            state.user_cancel_requested = true;
                            state.stall_cancel = None;
                            let had_retry = state.pending_stall_retry.take().is_some();
                            let had_respawn = state.pending_model_cache_respawn.take().is_some();
                            if had_retry || had_respawn {
                                complete_active_retry_activity(&mut state, &events);
                            }
                            // Preserve any earlier watchdog deadline, or start a fresh
                            // grace window so manual Stop also recovers if `agy` is wedged.
                            let had_in_flight = !prompt_requests.lock().is_empty();
                            if had_in_flight {
                                state
                                    .cancel_deadline
                                    .get_or_insert_with(|| Instant::now() + stall_config.cancel_grace);
                            }
                            (
                                had_in_flight,
                                had_retry || had_respawn,
                                state.turn_produced_content,
                            )
                        };
                        if had_in_flight {
                            let _ = connection
                                .send_notification(CancelNotification::new(session_id.clone()));
                        }
                        cancel_pending_permissions(&pending_permissions);
                        cancel_pending_user_inputs(&pending_user_inputs);
                        if cancelled_pending_retry && !had_in_flight {
                            stream_state.lock().user_cancel_requested = false;
                            if let Some(watcher) = agy_watcher.as_ref() {
                                watcher.on_foreground_settled(prev_produced, false);
                            }
                            let _ = events.send(DriverEvent::TurnFinished {
                                success: true,
                                summary: None,
                            });
                        }
                    }
                    CommandMessage::Respond {
                        request_id,
                        option_id,
                    } => {
                        if let Some(responder) = pending_permissions.lock().remove(&request_id) {
                            let _ = responder.respond(RequestPermissionResponse::new(
                                RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
                                    option_id,
                                )),
                            ));
                        }
                        if pending_permissions.lock().is_empty()
                            && pending_user_inputs.lock().is_empty()
                        {
                            let mut state = stream_state.lock();
                            state.last_activity_at = Some(Instant::now());
                            state.turn_phase = AcpTurnPhase::WaitingForModel;
                        }
                    }
                    CommandMessage::RespondUserInput {
                        request_id,
                        answers,
                    } => {
                        if let Some(pending) = pending_user_inputs.lock().remove(&request_id) {
                            let response = match pending.kind {
                                AcpUserInputKind::Cursor => {
                                    cursor_user_input_response(&pending.params, &answers)
                                }
                                AcpUserInputKind::Xai => {
                                    xai_user_input_response(&pending.params, &answers)
                                }
                            };
                            let _ = pending.responder.respond(response);
                        }
                        if pending_permissions.lock().is_empty()
                            && pending_user_inputs.lock().is_empty()
                        {
                            let mut state = stream_state.lock();
                            state.last_activity_at = Some(Instant::now());
                            state.turn_phase = AcpTurnPhase::WaitingForModel;
                        }
                    }
                    CommandMessage::Options(options) => {
                        if options.model != current_model
                            || options.reasoning_effort != current_effort
                            || options.service_tier != current_tier
                            || options.context_window != current_window
                        {
                            current_model = options.model;
                            current_effort = options.reasoning_effort;
                            current_tier = options.service_tier;
                            current_window = options.context_window;
                            apply_model(
                                &connection,
                                provider,
                                &session_id,
                                config_options.as_deref(),
                                current_model.as_deref(),
                                current_effort.as_deref(),
                                current_tier.as_deref(),
                                current_window.as_deref(),
                                &events,
                            )
                            .await;
                        }
                    }
                    CommandMessage::RespawnForModelCache(plan) => {
                        let should_respawn = {
                            let mut state = stream_state.lock();
                            if state.pending_model_cache_respawn == Some(plan.turn_id)
                                && state.turn_id == plan.turn_id
                                && !state.user_cancel_requested
                                && !state.connection_wedged
                                && prompt_requests.lock().is_empty()
                            {
                                state.pending_model_cache_respawn = None;
                                true
                            } else {
                                false
                            }
                        };
                        if should_respawn {
                            *respawn_out_inner.lock() = Some(RespawnContinuation {
                                resume_session_id: native_session_id.clone(),
                                model: current_model.clone(),
                                reasoning_effort: current_effort.clone(),
                                service_tier: current_tier.clone(),
                                context_window: current_window.clone(),
                                plan,
                            });
                            break;
                        }
                    }
                    CommandMessage::Shutdown => break,
                }
            }
            cancel_pending_permissions(&pending_permissions);
            cancel_pending_user_inputs(&pending_user_inputs);
            Ok(())
        })
        .await?;
    Ok(respawn_out.lock().take())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResumePolicy {
    AllowNew,
    Strict,
    DeepSeek,
}

async fn establish_session(
    connection: &ConnectionTo<Agent>,
    initialize: &InitializeResponse,
    resume_session_id: Option<&str>,
    cwd: &Path,
    mcp_servers: &[McpServer],
    suppress_session_updates: &AtomicBool,
    policy: ResumePolicy,
) -> agent_client_protocol::Result<(
    SessionId,
    Option<SessionModeState>,
    Option<Vec<SessionConfigOption>>,
)> {
    if let Some(existing) = resume_session_id {
        if initialize.agent_capabilities.session_capabilities.resume.is_some() {
            let response = connection
                .send_request(
                    ResumeSessionRequest::new(existing.to_owned(), cwd)
                        .mcp_servers(mcp_servers.to_vec()),
                )
                .block_task()
                .await;
            match response {
                Ok(response) => {
                    return Ok((
                        SessionId::new(existing.to_owned()),
                        response.modes,
                        response.config_options,
                    ));
                }
                Err(error) if policy == ResumePolicy::DeepSeek && !initialize.agent_capabilities.load_session => {
                    return Err(error);
                }
                Err(_) => {}
            }
        }

        if initialize.agent_capabilities.load_session {
            suppress_session_updates.store(true, Ordering::Release);
            let response = connection
                .send_request(
                    LoadSessionRequest::new(existing.to_owned(), cwd)
                        .mcp_servers(mcp_servers.to_vec()),
                )
                .block_task()
                .await;
            suppress_session_updates.store(false, Ordering::Release);
            match response {
                Ok(response) => {
                    return Ok((
                        SessionId::new(existing.to_owned()),
                        response.modes,
                        response.config_options,
                    ));
                }
                Err(error) if policy == ResumePolicy::DeepSeek => return Err(error),
                Err(_) => {}
            }
        }

        if policy == ResumePolicy::DeepSeek {
            return Err(agent_client_protocol::Error::internal_error()
                .data("DeepSeek Harness does not advertise session/resume or session/load"));
        }
        if policy == ResumePolicy::Strict {
            return Err(agent_client_protocol::Error::internal_error().data(format!(
                "failed to resume existing ACP session {existing} during automatic recovery"
            )));
        }
    }

    let response = connection
        .send_request(NewSessionRequest::new(cwd).mcp_servers(mcp_servers.to_vec()))
        .block_task()
        .await?;
    Ok((response.session_id, response.modes, response.config_options))
}

fn desired_access_mode(
    provider: ProviderKind,
    modes: Option<&SessionModeState>,
    mode: RuntimeMode,
) -> Option<SessionModeId> {
    let modes = modes?;
    let desired = if provider == ProviderKind::Antigravity {
        let candidates: &[&str] = match mode {
            RuntimeMode::Ask => &["default"],
            RuntimeMode::AutoAcceptEdits => &["accept-edits", "auto_edit", "default"],
            RuntimeMode::Auto => &["auto", "yolo", "accept-edits", "auto_edit", "default"],
            RuntimeMode::FullAccess => &["yolo", "auto", "accept-edits", "auto_edit", "default"],
        };
        candidates
            .iter()
            .find_map(|candidate| {
                modes
                    .available_modes
                    .iter()
                    .find(|item| item.id.to_string().eq_ignore_ascii_case(candidate))
                    .map(|item| item.id.clone())
            })?
    } else if provider == ProviderKind::Fx {
        let desired = if mode == RuntimeMode::Ask {
            "ask"
        } else {
            "code"
        };
        modes
            .available_modes
            .iter()
            .find(|mode| mode.id.to_string().eq_ignore_ascii_case(desired))?
            .id
            .clone()
    } else {
        // Sessions created before the interaction toggle was removed may
        // retain the provider's read-only mode. Return only those sessions to
        // the provider's ordinary execution mode; otherwise leave externally
        // selected native modes untouched.
        if !modes
            .current_mode_id
            .to_string()
            .eq_ignore_ascii_case("plan")
        {
            return None;
        }
        modes
            .available_modes
            .iter()
            .find(|mode| {
                let id = mode.id.to_string();
                id.eq_ignore_ascii_case("agent") || id.eq_ignore_ascii_case("default")
            })?
            .id
            .clone()
    };
    (modes.current_mode_id != desired).then_some(desired)
}

/// Which session config option carries reasoning effort. ACP leaves the id to
/// the agent: Antigravity exposes `thinking_level`, Kimi Code exposes it as its
/// `thinking` level, while the other agents Waku drives keep it on `mode`. Grok
/// does not use this path: its effort rides on `session/set_model` as
/// `_meta.reasoningEffort`.
fn reasoning_effort_config_id(provider: ProviderKind) -> &'static str {
    match provider {
        ProviderKind::Antigravity => "thinking_level",
        ProviderKind::DeepSeek => "reasoning_effort",
        ProviderKind::Kimi => "thinking",
        _ => "mode",
    }
}

fn session_config_select_values(option: &SessionConfigOption) -> Vec<&str> {
    let SessionConfigKind::Select(select) = &option.kind else {
        return Vec::new();
    };
    match &select.options {
        SessionConfigSelectOptions::Ungrouped(options) => options
            .iter()
            .map(|option| option.value.0.as_ref())
            .collect(),
        SessionConfigSelectOptions::Grouped(groups) => groups
            .iter()
            .flat_map(|group| group.options.iter())
            .map(|option| option.value.0.as_ref())
            .collect(),
        _ => Vec::new(),
    }
}

fn cursor_model_selection(
    option: &SessionConfigOption,
    requested: &str,
) -> Option<CursorModelSelection> {
    resolve_cursor_model(session_config_select_values(option), requested)
}

fn cursor_option_id(option: &SessionConfigOption) -> String {
    option.id.to_string().to_ascii_lowercase()
}

fn cursor_option_name(option: &SessionConfigOption) -> String {
    option.name.to_ascii_lowercase()
}

fn is_cursor_thinking_option(option: &SessionConfigOption) -> bool {
    option.category == Some(SessionConfigOptionCategory::ModelConfig) && {
        let id = cursor_option_id(option);
        let name = cursor_option_name(option);
        id == "thinking" || name.contains("thinking")
    }
}

fn is_cursor_fast_option(option: &SessionConfigOption) -> bool {
    option.category == Some(SessionConfigOptionCategory::ModelConfig) && {
        let id = cursor_option_id(option);
        let name = cursor_option_name(option);
        id == "fast" || name == "fast" || name.contains("fast mode")
    }
}

fn is_cursor_context_option(option: &SessionConfigOption) -> bool {
    option.category == Some(SessionConfigOptionCategory::ModelConfig) && {
        let id = cursor_option_id(option);
        let name = cursor_option_name(option);
        id == "context" || id == "context_size" || name.contains("context")
    }
}

fn is_cursor_effort_option(option: &SessionConfigOption) -> bool {
    if !matches!(option.kind, SessionConfigKind::Select(_)) {
        return false;
    }
    let id = cursor_option_id(option);
    let name = cursor_option_name(option);
    id == "effort"
        || id == "reasoning"
        || name == "effort"
        || name == "reasoning"
        || name.contains("effort")
        || name.contains("reasoning")
}

fn find_cursor_effort_option(options: &[SessionConfigOption]) -> Option<&SessionConfigOption> {
    let candidates: Vec<&SessionConfigOption> = options
        .iter()
        .filter(|option| is_cursor_effort_option(option))
        .collect();
    candidates
        .iter()
        .copied()
        .find(|option| {
            matches!(
                option.category.as_ref(),
                Some(SessionConfigOptionCategory::Other(value))
                    if value.eq_ignore_ascii_case("model_option")
            )
        })
        .or_else(|| {
            candidates
                .iter()
                .copied()
                .find(|option| option.id.to_string().eq_ignore_ascii_case("effort"))
        })
        .or_else(|| {
            candidates
                .iter()
                .copied()
                .find(|option| option.category == Some(SessionConfigOptionCategory::ThoughtLevel))
        })
        .or_else(|| candidates.first().copied())
}

fn cursor_matching_select_value<'a>(values: &[&'a str], requested: &str) -> Option<&'a str> {
    let normalized = normalize_cursor_reasoning_effort(requested);
    values
        .iter()
        .find(|value| normalize_cursor_reasoning_effort(value) == normalized)
        .copied()
}

fn cursor_desired_effort_value(
    option: &SessionConfigOption,
    selection: &CursorModelSelection,
    reasoning_effort: Option<&str>,
) -> Option<String> {
    let values = session_config_select_values(option);
    if let Some(effort) = reasoning_effort.filter(|effort| !effort.is_empty())
        && let Some(value) = cursor_matching_select_value(&values, effort)
    {
        return Some(value.to_owned());
    }
    if selection.suffix.contains("extra-high")
        && let Some(value) = values
            .iter()
            .find(|value| normalize_cursor_reasoning_effort(value) == "xhigh")
    {
        return Some((*value).to_owned());
    }
    values
        .iter()
        .find(|value| cursor_suffix_has(&selection.suffix, value))
        .map(|value| (*value).to_owned())
}

fn cursor_desired_thinking(
    selection: &CursorModelSelection,
    reasoning_effort: Option<&str>,
) -> Option<bool> {
    if let Some(effort) = reasoning_effort {
        return Some(normalize_cursor_reasoning_effort(effort) != "none");
    }
    cursor_suffix_has(&selection.suffix, "thinking").then_some(true)
}

fn cursor_desired_fast(
    selection: &CursorModelSelection,
    service_tier: Option<&str>,
) -> Option<bool> {
    match service_tier {
        Some("fast") => Some(true),
        Some(_) => Some(false),
        None if cursor_suffix_has(&selection.suffix, "fast") => Some(true),
        None => None,
    }
}

fn cursor_desired_context_value(
    option: &SessionConfigOption,
    context_window: Option<&str>,
) -> Option<String> {
    let requested = context_window.filter(|value| !value.is_empty())?;
    let values = session_config_select_values(option);
    let normalized = requested.replace(['_', ' '], "-");
    values
        .iter()
        .find(|value| {
            value.eq_ignore_ascii_case(requested)
                || value
                    .replace(['_', ' '], "-")
                    .eq_ignore_ascii_case(&normalized)
        })
        .map(|value| (*value).to_owned())
}

fn cursor_flag_request_value(
    option: &SessionConfigOption,
    enabled: bool,
) -> Option<SessionConfigOptionValue> {
    match &option.kind {
        SessionConfigKind::Boolean(_) => Some(SessionConfigOptionValue::boolean(enabled)),
        SessionConfigKind::Select(_) => {
            let value = if enabled { "true" } else { "false" };
            session_config_select_values(option)
                .contains(&value)
                .then(|| SessionConfigOptionValue::value_id(value))
        }
        _ => None,
    }
}

fn cursor_flag_matches(option: &SessionConfigOption, enabled: bool) -> bool {
    match &option.kind {
        SessionConfigKind::Boolean(boolean) => boolean.current_value == enabled,
        SessionConfigKind::Select(_) => {
            let value = if enabled { "true" } else { "false" };
            session_config_current_value(option) == Some(value)
        }
        _ => false,
    }
}

fn session_config_current_value(option: &SessionConfigOption) -> Option<&str> {
    let SessionConfigKind::Select(select) = &option.kind else {
        return None;
    };
    Some(select.current_value.0.as_ref())
}

async fn apply_cursor_variant_configs(
    connection: &ConnectionTo<Agent>,
    session_id: &SessionId,
    mut options: Vec<SessionConfigOption>,
    selection: &CursorModelSelection,
    reasoning_effort: Option<&str>,
    service_tier: Option<&str>,
    context_window: Option<&str>,
) -> agent_client_protocol::Result<()> {
    // Thinking can reveal a thought-level option, so apply it first and use
    // each response's refreshed option set for the next selection.
    for target in ["thinking", "effort", "context", "fast"] {
        let Some(option) = (match target {
            "thinking" => options
                .iter()
                .find(|option| is_cursor_thinking_option(option)),
            "effort" => find_cursor_effort_option(&options),
            "context" => options
                .iter()
                .find(|option| is_cursor_context_option(option)),
            "fast" => options.iter().find(|option| is_cursor_fast_option(option)),
            _ => None,
        })
        .cloned() else {
            continue;
        };
        let value = match target {
            "thinking" => {
                let Some(enabled) = cursor_desired_thinking(selection, reasoning_effort) else {
                    continue;
                };
                if cursor_flag_matches(&option, enabled) {
                    continue;
                }
                let Some(value) = cursor_flag_request_value(&option, enabled) else {
                    continue;
                };
                value
            }
            "effort" => {
                let Some(value) = cursor_desired_effort_value(&option, selection, reasoning_effort)
                else {
                    continue;
                };
                if session_config_current_value(&option) == Some(value.as_str()) {
                    continue;
                }
                SessionConfigOptionValue::value_id(value)
            }
            "context" => {
                let Some(value) = cursor_desired_context_value(&option, context_window) else {
                    continue;
                };
                if session_config_current_value(&option) == Some(value.as_str()) {
                    continue;
                }
                SessionConfigOptionValue::value_id(value)
            }
            "fast" => {
                let Some(enabled) = cursor_desired_fast(selection, service_tier) else {
                    continue;
                };
                if cursor_flag_matches(&option, enabled) {
                    continue;
                }
                let Some(value) = cursor_flag_request_value(&option, enabled) else {
                    continue;
                };
                value
            }
            _ => continue,
        };
        options = connection
            .send_request(SetSessionConfigOptionRequest::new(
                session_id.clone(),
                option.id,
                value,
            ))
            .block_task()
            .await?
            .config_options;
    }
    Ok(())
}

fn find_config_option(
    config_options: &[SessionConfigOption],
    category: SessionConfigOptionCategory,
) -> Option<&SessionConfigOption> {
    config_options
        .iter()
        .find(|option| option.category.as_ref() == Some(&category))
}

fn fx_model_option(config_options: &[SessionConfigOption]) -> Option<&SessionConfigOption> {
    config_options.iter().find(|option| {
        option.category == Some(SessionConfigOptionCategory::Model)
            && option.id.to_string().eq_ignore_ascii_case("model")
    })
}

fn fx_model_provider_switch<'a>(
    config_options: &'a [SessionConfigOption],
    model: &str,
) -> Option<(&'a SessionConfigOption, &'static str)> {
    if fx_model_option(config_options)
        .is_some_and(|option| session_config_select_values(option).contains(&model))
    {
        return None;
    }
    // Fx scopes model options to the selected account route. AI Gateway IDs
    // are provider/model pairs, while subscription IDs are flat. Selecting the
    // Gateway route returns a refreshed model option that contains these IDs.
    if !model.contains('/') {
        return None;
    }
    let provider = config_options.iter().find(|option| {
        option.category == Some(SessionConfigOptionCategory::Model)
            && option.id.to_string().eq_ignore_ascii_case("provider")
    })?;
    (session_config_current_value(provider) != Some("gateway")
        && session_config_select_values(provider).contains(&"gateway"))
    .then_some((provider, "gateway"))
}

fn set_model_params(
    session_id: &SessionId,
    model: &str,
    reasoning_effort: Option<&str>,
    provider: ProviderKind,
) -> serde_json::Value {
    let mut params = json!({"sessionId": session_id, "modelId": model});
    if provider == ProviderKind::Grok
        && let Some(effort) = reasoning_effort.filter(|effort| !effort.is_empty())
    {
        params["_meta"] = json!({"reasoningEffort": effort});
    }
    params
}

#[allow(clippy::too_many_arguments)]
async fn apply_model(
    connection: &ConnectionTo<Agent>,
    provider: ProviderKind,
    session_id: &SessionId,
    config_options: Option<&[SessionConfigOption]>,
    model: Option<&str>,
    reasoning_effort: Option<&str>,
    service_tier: Option<&str>,
    context_window: Option<&str>,
    events: &DriverEventSender,
) -> bool {
    let Some(model) = model else {
        if provider == ProviderKind::Antigravity
            && let Some(effort) = reasoning_effort.filter(|effort| !effort.is_empty())
        {
            let _ = connection
                .send_request(SetSessionConfigOptionRequest::new(
                    session_id.clone(),
                    reasoning_effort_config_id(provider),
                    effort,
                ))
                .block_task()
                .await;
        }
        return true;
    };
    if matches!(provider, ProviderKind::Antigravity | ProviderKind::DeepSeek) {
        if let Some(option) = config_options
            .and_then(|options| find_config_option(options, SessionConfigOptionCategory::Model))
        {
            if let Err(error) = connection
                .send_request(SetSessionConfigOptionRequest::new(
                    session_id.clone(),
                    option.id.clone(),
                    model,
                ))
                .block_task()
                .await
            {
                let _ = events.send(DriverEvent::Error(tr!(
                    "errors.select_model",
                    error = error
                )));
                return false;
            }
            if let Some(effort) = reasoning_effort.filter(|effort| !effort.is_empty()) {
                let _ = connection
                    .send_request(SetSessionConfigOptionRequest::new(
                        session_id.clone(),
                        reasoning_effort_config_id(provider),
                        effort,
                    ))
                    .block_task()
                    .await;
            }
            return true;
        }
    }
    let cursor_model_option = (provider == ProviderKind::Cursor)
        .then_some(config_options)
        .flatten()
        .and_then(|options| find_config_option(options, SessionConfigOptionCategory::Model));
    if let Some(option) = cursor_model_option
        && let Some(selection) = cursor_model_selection(option, model)
    {
        match connection
            .send_request(SetSessionConfigOptionRequest::new(
                session_id.clone(),
                option.id.clone(),
                selection.value.as_str(),
            ))
            .block_task()
            .await
        {
            Ok(response) => {
                if let Err(error) = apply_cursor_variant_configs(
                    connection,
                    session_id,
                    response.config_options,
                    &selection,
                    reasoning_effort,
                    service_tier,
                    context_window,
                )
                .await
                {
                    let _ = events.send(DriverEvent::Error(tr!(
                        "errors.select_model",
                        error = error
                    )));
                    return false;
                }
            }
            Err(error) => {
                let _ = events.send(DriverEvent::Error(tr!(
                    "errors.select_model",
                    error = error
                )));
                return false;
            }
        }
        return true;
    }

    if provider == ProviderKind::Fx {
        let mut options = config_options.unwrap_or_default().to_vec();
        if let Some((provider_option, value)) = fx_model_provider_switch(&options, model) {
            let config_id = provider_option.id.clone();
            match connection
                .send_request(SetSessionConfigOptionRequest::new(
                    session_id.clone(),
                    config_id,
                    value,
                ))
                .block_task()
                .await
            {
                Ok(response) => options = response.config_options,
                Err(error) => {
                    let _ = events.send(DriverEvent::Error(tr!(
                        "errors.select_model",
                        error = error
                    )));
                    return false;
                }
            }
        }
        let Some(option) = fx_model_option(&options) else {
            let _ = events.send(DriverEvent::Error(tr!(
                "errors.select_model",
                error = "Fx did not advertise its model configuration"
            )));
            return false;
        };
        if !session_config_select_values(option).contains(&model) {
            let _ = events.send(DriverEvent::Error(tr!(
                "errors.select_model",
                error = format!("Fx did not advertise model {model}")
            )));
            return false;
        }
        if let Err(error) = connection
            .send_request(SetSessionConfigOptionRequest::new(
                session_id.clone(),
                option.id.clone(),
                model,
            ))
            .block_task()
            .await
        {
            let _ = events.send(DriverEvent::Error(tr!(
                "errors.select_model",
                error = error
            )));
            return false;
        }
        return true;
    }

    // Grok, Kimi, and Cursor agents that do not advertise a model config
    // option retain the legacy request unchanged. Fx intentionally
    // stays on session/set_config_option, its documented model API.
    let request = match UntypedMessage::new(
        "session/set_model",
        set_model_params(session_id, model, reasoning_effort, provider),
    ) {
        Ok(request) => request,
        Err(error) => {
            let _ = events.send(DriverEvent::Error(tr!(
                "errors.select_model",
                error = error
            )));
            return false;
        }
    };
    if let Err(error) = connection.send_request(request).block_task().await {
        let _ = events.send(DriverEvent::Error(tr!(
            "errors.select_model",
            error = error
        )));
        return false;
    }
    if provider != ProviderKind::Grok
        && let Some(effort) = reasoning_effort
    {
        // Reasoning effort is an optional config extension and is deliberately
        // non-fatal when an agent does not expose it.
        let _ = connection
            .send_request(SetSessionConfigOptionRequest::new(
                session_id.clone(),
                reasoning_effort_config_id(provider),
                effort,
            ))
            .block_task()
            .await;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn send_prompt(
    connection: &ConnectionTo<Agent>,
    session_id: &SessionId,
    text: String,
    dispatch_mode: PromptDispatchMode,
    prompt_requests: &PendingPromptRequests,
    events: &DriverEventSender,
    provider: ProviderKind,
    native_session_id: &str,
    grok_title_home: Option<std::path::PathBuf>,
    title_refresh: super::title_refresh::NativeTitleRefresh,
    stream_state: Arc<Mutex<AcpStreamState>>,
    agy_watcher: Option<Arc<crate::antigravity_watch::AntigravityTrajectoryWatcher>>,
    command_tx: smol::channel::Sender<CommandMessage>,
    stall_config: AntigravityStallConfig,
    retry_wake: smol::channel::Sender<()>,
) -> agent_client_protocol::Result<()> {
    let is_fresh_turn = dispatch_mode != PromptDispatchMode::Steer
        || prompt_requests.lock().is_empty();
    let initial_db_stamp = agy_watcher.as_ref().and_then(|w| w.db_stamp());
    let initial_fg_fingerprint = agy_watcher
        .as_ref()
        .and_then(|w| w.foreground_progress_probe().foreground_fingerprint);
    {
        let mut state = stream_state.lock();
        match dispatch_mode {
            PromptDispatchMode::UserTurn => {
                state.turn_id = state.turn_id.wrapping_add(1);
                state.turn_stall_retries_used = 0;
                state.turn_model_cache_retries_used = 0;
                state.turn_tools_seen = false;
                state.turn_produced_content = false;
                state.turn_user_input_persisted = false;
                state.turn_original_prompt = Some(text.clone());
                state.pending_stall_retry = None;
                state.pending_model_cache_respawn = None;
                state.settling_turn_id = None;
                state.active_retry_activity = None;
            }
            PromptDispatchMode::StallAutoRetry | PromptDispatchMode::ModelCacheRespawnRetry => {
                state.settling_turn_id = None;
                state.pending_model_cache_respawn = None;
            }
            PromptDispatchMode::Steer => {
                state.turn_original_prompt = Some(text.clone());
            }
        }
        if is_fresh_turn {
            state.produced_content = false;
            state.saw_unknown_model_key_notice = false;
            state.unknown_model_notice_tail.clear();
            state.tools.clear();
            state.unattributed_tool_active = false;
            state.stall_cancel = None;
            state.cancel_deadline = None;
            state.user_cancel_requested = false;
            state.db_error_vetoes = 0;
        }
        state.turn_phase = AcpTurnPhase::WaitingForModel;
        state.last_activity_at = Some(Instant::now());
        state.last_db_stamp = initial_db_stamp;
        state.last_fg_fingerprint = initial_fg_fingerprint;
    }
    // Read before the turn runs, so the failure lookup cannot mistake an
    // earlier turn's record for this one's.
    let wire_offset = (provider == ProviderKind::Kimi)
        .then(|| crate::kimi_session::wire_offset(native_session_id));
    let extension_id =
        (provider == ProviderKind::Grok).then(|| format!("waku-{}", uuid::Uuid::new_v4()));
    let mut request = PromptRequest::new(
        session_id.clone(),
        vec![ContentBlock::Text(TextContent::new(text))],
    );
    if let Some(extension_id) = extension_id.as_ref() {
        let mut meta = serde_json::Map::new();
        meta.insert("promptId".into(), Value::String(extension_id.clone()));
        meta.insert("requestId".into(), Value::String(extension_id.clone()));
        request = request.meta(meta);
    }
    let sent = connection.send_request(request);
    let request_id = sent.id().clone();
    prompt_requests.lock().insert(
        request_id.clone(),
        extension_id,
        native_session_id.to_owned(),
    );
    let callback_request_id = request_id.clone();
    let callback_requests = prompt_requests.clone();
    let callback_events = events.clone();
    let native_session_id = native_session_id.to_owned();
    let registered = sent.on_receiving_result(async move |result| {
        // Atomically drain the settled prompt and mark `settling_turn_id` under
        // `stream_state` lock first (consistent with `CommandMessage::Cancel` lock
        // order: `stream_state` -> `prompt_requests`), closing the race window
        // while SQLite inspection runs off-executor.
        let settled = {
            let mut state = stream_state.lock();
            if settle_prompt_request(&callback_requests, &callback_request_id) {
                let produced = state.produced_content;
                let turn_produced_content = state.turn_produced_content;
                let turn_tools_seen = state.turn_tools_seen;
                let acp_tools_in_flight =
                    !state.tools.is_empty() || state.unattributed_tool_active;
                let settled_update_seq = state.stream_update_seq;
                let retries_used = state.turn_stall_retries_used;
                let model_cache_retries_used = state.turn_model_cache_retries_used;
                let saw_unknown_model_key_notice = state.saw_unknown_model_key_notice;
                let user_input_persisted = state.turn_user_input_persisted;
                let stall_cancel = state.stall_cancel.take();
                let user_cancel = state.user_cancel_requested;
                let turn_id = state.turn_id;
                let original_prompt = state.turn_original_prompt.clone();
                state.settling_turn_id = Some(turn_id);
                state.saw_unknown_model_key_notice = false;
                state.unknown_model_notice_tail.clear();
                state.cancel_deadline = None;
                state.user_cancel_requested = false;
                state.turn_phase = AcpTurnPhase::Idle;
                state.last_activity_at = None;
                state.unattributed_tool_active = false;
                state.db_error_vetoes = 0;
                Some((
                    turn_id,
                    produced,
                    turn_produced_content,
                    turn_tools_seen,
                    acp_tools_in_flight,
                    settled_update_seq,
                    retries_used,
                    model_cache_retries_used,
                    saw_unknown_model_key_notice,
                    user_input_persisted,
                    stall_cancel,
                    user_cancel,
                    original_prompt,
                ))
            } else {
                None
            }
        };

        if let Some((
            turn_id,
            produced,
            turn_produced_content,
            turn_tools_seen,
            acp_tools_in_flight,
            settled_update_seq,
            retries_used,
            model_cache_retries_used,
            saw_unknown_model_key_notice,
            user_input_persisted,
            stall_cancel,
            user_cancel,
            original_prompt,
        )) = settled
        {
            let rpc_unknown_model_error = result
                .as_ref()
                .err()
                .map(ToString::to_string)
                .filter(|msg| is_antigravity_unknown_model_key_error(msg));

            if provider == ProviderKind::Antigravity
                && !user_cancel
                && (saw_unknown_model_key_notice || rpc_unknown_model_error.is_some())
            {
                let inspection = match agy_watcher.as_ref() {
                    Some(watcher) => {
                        let inspect_watcher = watcher.clone();
                        Some(
                            smol::unblock(move || inspect_watcher.inspect_foreground_attempt())
                                .await,
                        )
                    }
                    None => None,
                };
                let confirmed_error = rpc_unknown_model_error.clone().or_else(|| {
                    inspection
                        .as_ref()
                        .and_then(|insp| insp.native_failure.as_ref())
                        .filter(|msg| is_antigravity_unknown_model_key_error(msg))
                        .cloned()
                });
                let sql_has_user_input = user_input_persisted
                    || inspection
                        .as_ref()
                        .is_some_and(|insp| insp.has_user_input_step);
                let had_prior_output_or_tools = turn_tools_seen
                    || inspection
                        .as_ref()
                        .is_some_and(|insp| insp.has_tool_or_planner_output);
                let decision = decide_model_cache_respawn(&ModelCacheRespawnInput {
                    provider,
                    confirmed_error: confirmed_error.as_deref(),
                    user_cancel,
                    retries_used: model_cache_retries_used,
                    max_model_cache_retries: stall_config.max_model_cache_retries,
                    has_live_detached_work: inspection
                        .as_ref()
                        .is_some_and(|insp| insp.has_live_detached_work),
                    sql_db_readable: inspection.as_ref().map(|insp| insp.db_readable),
                    sql_has_user_input,
                    had_prior_output_or_tools,
                    original_prompt: original_prompt.as_deref(),
                });
                if let ModelCacheRespawnDecision::Respawn {
                    next_attempt,
                    prompt_text,
                    failure_reason,
                } = decision
                {
                    let mut state = stream_state.lock();
                    if state.turn_id != turn_id || state.settling_turn_id != Some(turn_id) {
                        return Ok(());
                    }
                    if sql_has_user_input {
                        state.turn_user_input_persisted = true;
                    }
                    if state.user_cancel_requested {
                        state.settling_turn_id = None;
                        state.user_cancel_requested = false;
                        complete_active_retry_activity(&mut state, &callback_events);
                        drop(state);
                        if let Some(watcher) = agy_watcher.as_ref() {
                            watcher.on_foreground_settled(produced, false);
                        }
                        let _ = callback_events.send(DriverEvent::TurnFinished {
                            success: true,
                            summary: None,
                        });
                        return Ok(());
                    }
                    if !state.connection_wedged && callback_requests.lock().is_empty() {
                        state.settling_turn_id = None;
                        state.turn_model_cache_retries_used = next_attempt;
                        state.pending_model_cache_respawn = Some(turn_id);
                        let activity_id = format!("agy-model-cache-retry:{native_session_id}");
                        let activity_title = tr!(
                            "activity.antigravity_model_cache_retrying",
                            attempt = next_attempt,
                            max = stall_config.max_model_cache_retries
                        );
                        state.active_retry_activity =
                            Some((activity_id.clone(), activity_title.clone()));
                        let plan = ModelCacheRespawnPlan {
                            turn_id,
                            next_attempt,
                            turn_stall_retries_used: state.turn_stall_retries_used,
                            retry_prompt: prompt_text,
                            activity_id: activity_id.clone(),
                            activity_title: activity_title.clone(),
                            failure_reason,
                            user_input_persisted: state.turn_user_input_persisted,
                            turn_tools_seen: state.turn_tools_seen,
                            turn_produced_content: state.turn_produced_content,
                            original_prompt: state.turn_original_prompt.clone(),
                        };
                        drop(state);
                        let _ = callback_events.send(DriverEvent::Activity {
                            id: Some(activity_id),
                            kind: ActivityKind::Tool,
                            title: activity_title,
                            detail: None,
                            complete: false,
                        });
                        let _ = command_tx.try_send(CommandMessage::RespawnForModelCache(plan));
                        return Ok(());
                    }
                }
            }

            if provider == ProviderKind::Antigravity && stall_cancel.is_some() && !user_cancel {
                let response_ok_retryable_stop = matches!(
                    &result,
                    Ok(resp) if matches!(resp.stop_reason, StopReason::Cancelled | StopReason::EndTurn)
                );
                let inspection = match agy_watcher.as_ref() {
                    Some(watcher) => {
                        let inspect_watcher = watcher.clone();
                        Some(
                            smol::unblock(move || inspect_watcher.inspect_foreground_attempt())
                                .await,
                        )
                    }
                    None => None,
                };
                let sql_has_user_input = user_input_persisted
                    || inspection
                        .as_ref()
                        .is_some_and(|insp| insp.has_user_input_step);
                let output_arrived_after_cancel = stall_cancel
                    .as_ref()
                    .is_some_and(|stall| settled_update_seq != stall.cancel_update_seq);
                let decision = decide_stall_retry(&StallRetryInput {
                    provider,
                    stall_cancel: stall_cancel.as_ref(),
                    user_cancel,
                    retries_used,
                    max_auto_retries: stall_config.max_auto_retries,
                    produced_content: produced || turn_produced_content,
                    turn_tools_seen,
                    acp_tools_in_flight,
                    output_arrived_after_cancel,
                    response_ok_retryable_stop,
                    native_failure_present: inspection
                        .as_ref()
                        .is_some_and(|insp| insp.native_failure.is_some()),
                    has_live_detached_work: inspection
                        .as_ref()
                        .is_some_and(|insp| insp.has_live_detached_work),
                    sql_db_readable: inspection.as_ref().map(|insp| insp.db_readable),
                    sql_db_exists: inspection.as_ref().is_some_and(|insp| insp.db_exists),
                    sql_has_user_input,
                    sql_has_tool_or_planner_output: inspection
                        .as_ref()
                        .is_some_and(|insp| insp.has_tool_or_planner_output),
                    sql_has_unfinished_or_cancelled_tool_step: inspection
                        .as_ref()
                        .is_some_and(|insp| insp.has_unfinished_or_cancelled_tool_step),
                    original_prompt: original_prompt.as_deref(),
                });
                if let StallRetryDecision::Retry {
                    kind,
                    next_attempt,
                    prompt_text,
                    elapsed_secs,
                } = decision
                {
                    let mut state = stream_state.lock();
                    if state.turn_id != turn_id || state.settling_turn_id != Some(turn_id) {
                        return Ok(());
                    }
                    if sql_has_user_input {
                        state.turn_user_input_persisted = true;
                    }
                    if state.user_cancel_requested {
                        state.settling_turn_id = None;
                        state.user_cancel_requested = false;
                        complete_active_retry_activity(&mut state, &callback_events);
                        drop(state);
                        if let Some(watcher) = agy_watcher.as_ref() {
                            watcher.on_foreground_settled(produced || turn_produced_content, false);
                        }
                        let _ = callback_events.send(DriverEvent::TurnFinished {
                            success: true,
                            summary: None,
                        });
                        return Ok(());
                    }
                    let zero_output_clean = kind != StallRetryKind::ZeroOutput
                        || (!state.produced_content
                            && !state.turn_produced_content
                            && !state.turn_tools_seen);
                    if !state.connection_wedged
                        && state.tools.is_empty()
                        && !state.unattributed_tool_active
                        && state.stream_update_seq == settled_update_seq
                        && zero_output_clean
                        && callback_requests.lock().is_empty()
                    {
                        state.settling_turn_id = None;
                        state.turn_stall_retries_used = next_attempt;
                        state.pending_stall_retry = Some(PendingStallRetry {
                            turn_id,
                            kind,
                            expected_update_seq: settled_update_seq,
                            due_at: Instant::now() + stall_config.retry_backoff,
                            prompt_text,
                            failure_reason: format_stall_failure_reason(elapsed_secs, retries_used),
                        });
                        let activity_id = format!("agy-stall-retry:{native_session_id}");
                        let title = match kind {
                            StallRetryKind::ZeroOutput => tr!(
                                "activity.antigravity_stall_retrying",
                                seconds = elapsed_secs,
                                attempt = next_attempt,
                                max = stall_config.max_auto_retries
                            ),
                            StallRetryKind::MidTurnContinuation => tr!(
                                "activity.antigravity_stall_continuing",
                                seconds = elapsed_secs,
                                attempt = next_attempt,
                                max = stall_config.max_auto_retries
                            ),
                        };
                        state.active_retry_activity = Some((activity_id.clone(), title.clone()));
                        drop(state);
                        let _ = callback_events.send(DriverEvent::Activity {
                            id: Some(activity_id),
                            kind: ActivityKind::Tool,
                            title,
                            detail: None,
                            complete: false,
                        });
                        let _ = retry_wake.try_send(());
                        return Ok(());
                    }
                }
            }

            let (superseded, late_user_cancel) = {
                let mut state = stream_state.lock();
                if state.turn_id != turn_id || state.settling_turn_id != Some(turn_id) {
                    (true, false)
                } else {
                    state.settling_turn_id = None;
                    let late_cancel = state.user_cancel_requested;
                    state.user_cancel_requested = false;
                    complete_active_retry_activity(&mut state, &callback_events);
                    (false, late_cancel)
                }
            };
            if superseded {
                return Ok(());
            }
            let effective_user_cancel = user_cancel || late_user_cancel;
            // Once the stall watchdog initiates cancel (and user didn't cancel),
            // fail the turn even if the ACP worker answers `EndTurn` to `session/cancel`.
            let stall_failure = (!effective_user_cancel)
                .then(|| stall_cancel.map(|stall| stall.reason))
                .flatten();
            let prompt_failed =
                result.is_err() || stall_failure.is_some() || saw_unknown_model_key_notice;
            let err_is_invalid_media = result
                .as_ref()
                .err()
                .is_some_and(|e| crate::antigravity_media::is_invalid_media_error_text(&e.to_string()));
            let agy_settlement = agy_watcher.as_ref().map(|watcher| {
                watcher.on_foreground_settled(produced || turn_produced_content, prompt_failed)
            });
            // Only an empty turn pays for this lookup, so a healthy turn never
            // waits on Kimi's records.
            let native_failure = wire_offset
                .filter(|_| !produced)
                .and_then(|offset| crate::kimi_session::turn_failure(&native_session_id, offset))
                .or_else(|| {
                    agy_settlement
                        .as_ref()
                        .and_then(|s| s.native_failure.clone())
                });
            let park_on_background = agy_settlement
                .as_ref()
                .is_some_and(|s| s.has_live_detached_work);
            let success = finish_prompt_with_stall(
                result,
                native_failure,
                stall_failure,
                park_on_background,
                &callback_events,
            );
            if provider == ProviderKind::Antigravity
                && !park_on_background
                && let Some(watcher) = agy_watcher.as_ref()
            {
                let is_invalid_media = err_is_invalid_media
                    || agy_settlement.as_ref().is_some_and(|s| s.is_invalid_media);
                let scan_after = if is_invalid_media {
                    None
                } else {
                    agy_settlement
                        .as_ref()
                        .map(|s| s.turn_start_idx)
                        .filter(|&idx| idx >= 0)
                };
                let dir = watcher.conversations_dir().to_path_buf();
                let sid = native_session_id.clone();
                let has_corrupt = smol::unblock(move || {
                    crate::antigravity_media::has_corrupt_antigravity_session_media(
                        &dir, &sid, scan_after,
                    )
                })
                .await;
                if has_corrupt {
                    let _ = command_tx.try_send(CommandMessage::RecoverCorruptMedia {
                        after_idx: scan_after,
                    });
                }
            }
            if provider == ProviderKind::Grok && success {
                start_grok_title_refresh(
                    grok_title_home.as_deref(),
                    &native_session_id,
                    &title_refresh,
                    callback_events,
                );
            }
        }
        Ok(())
    });
    if registered.is_err() {
        prompt_requests.lock().settle_request(&request_id);
    }
    registered
}

fn settle_prompt_request(prompt_requests: &Mutex<PendingPrompts>, request_id: &RequestId) -> bool {
    prompt_requests.lock().settle_request(request_id)
}

fn finish_xai_prompt_complete(
    params: &Value,
    prompt_requests: &Mutex<PendingPrompts>,
    events: &DriverEventSender,
) -> Option<String> {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        return None;
    };
    let prompt_id = params.get("promptId").and_then(Value::as_str);
    if !prompt_requests
        .lock()
        .settle_extension(session_id, prompt_id)
    {
        return None;
    }

    let stop_reason = match params.get("stopReason").and_then(Value::as_str) {
        Some("cancelled") => StopReason::Cancelled,
        Some("max_tokens") => StopReason::MaxTokens,
        Some("max_turn_requests") => StopReason::MaxTurnRequests,
        Some("refusal") => StopReason::Refusal,
        _ => StopReason::EndTurn,
    };
    finish_prompt(Ok(PromptResponse::new(stop_reason)), None, events).then(|| session_id.to_owned())
}

fn start_grok_title_refresh(
    grok_title_home: Option<&Path>,
    native_session_id: &str,
    title_refresh: &super::title_refresh::NativeTitleRefresh,
    events: DriverEventSender,
) {
    let grok_title_home = grok_title_home.map(ToOwned::to_owned);
    let native_session_id = native_session_id.to_owned();
    title_refresh.start(
        "waku-grok-title",
        vec![
            Duration::ZERO,
            Duration::from_millis(250),
            Duration::from_millis(750),
            Duration::from_millis(1_500),
            Duration::from_secs(3),
            Duration::from_secs(5),
            Duration::from_millis(7_500),
            Duration::from_secs(10),
        ],
        events,
        move || match grok_title_home.as_deref() {
            Some(home) => crate::grok_session::generated_title_in(home, &native_session_id),
            None => crate::grok_session::generated_title(&native_session_id),
        },
    );
}

fn finish_prompt(
    result: agent_client_protocol::Result<PromptResponse>,
    native_failure: Option<String>,
    events: &impl DriverEventSink,
) -> bool {
    finish_prompt_with_park(result, native_failure, false, events)
}

fn finish_prompt_with_park(
    result: agent_client_protocol::Result<PromptResponse>,
    native_failure: Option<String>,
    park_on_background: bool,
    events: &impl DriverEventSink,
) -> bool {
    finish_prompt_with_stall(result, native_failure, None, park_on_background, events)
}

fn finish_prompt_with_stall(
    result: agent_client_protocol::Result<PromptResponse>,
    native_failure: Option<String>,
    stall_failure: Option<String>,
    park_on_background: bool,
    events: &impl DriverEventSink,
) -> bool {
    // Prefer concrete RPC / native provider failures (including AGE-173 INVALID_MEDIA)
    // over generic stall banners so auth, quota, media, or refusal errors are never masked.
    let response = match result {
        Ok(response) => response,
        Err(error) => {
            let acp_error = error.to_string();
            let message = match native_failure {
                Some(failure)
                    if !failure.trim().is_empty()
                        && (crate::antigravity_media::is_invalid_media_error_text(&failure)
                            || !acp_error.contains(failure.trim())) =>
                {
                    failure
                }
                _ => acp_error,
            };
            let summary = stall_failure.is_some().then(|| message.clone());
            let _ = events.send(DriverEvent::Error(message));
            let _ = events.send(DriverEvent::TurnFinished {
                success: false,
                summary,
            });
            return false;
        }
    };
    // An agent can end a turn cleanly and still have failed upstream. Where
    // that failure is recoverable from the provider's own records, it outranks
    // the protocol's verdict: reporting success here would show the user an
    // empty answer and no reason for it.
    if let Some(failure) = native_failure {
        let summary = stall_failure.is_some().then(|| failure.clone());
        let _ = events.send(DriverEvent::Error(failure));
        let _ = events.send(DriverEvent::TurnFinished {
            success: false,
            summary,
        });
        return false;
    }
    if matches!(
        response.stop_reason,
        StopReason::EndTurn | StopReason::Cancelled
    ) && let Some(failure) = stall_failure
    {
        let _ = events.send(DriverEvent::Error(failure.clone()));
        let _ = events.send(DriverEvent::TurnFinished {
            success: false,
            summary: Some(failure),
        });
        return false;
    }
    let (success, summary) = match response.stop_reason {
        StopReason::EndTurn | StopReason::Cancelled => (true, None),
        StopReason::MaxTokens => (false, Some(tr!("session.agent_ran_out_of_context"))),
        StopReason::Refusal => (false, Some(tr!("session.agent_declined_turn"))),
        StopReason::MaxTurnRequests => (
            false,
            Some(tr!(
                "session.agent_stopped_reason",
                reason = "max_turn_requests"
            )),
        ),
        _ => (
            false,
            Some(tr!("session.agent_stopped_reason", reason = "unknown")),
        ),
    };
    if success && park_on_background && response.stop_reason == StopReason::EndTurn {
        let _ = events.send(DriverEvent::TurnParked);
    } else {
        let _ = events.send(DriverEvent::TurnFinished { success, summary });
    }
    success
}

fn cancel_pending_permissions(pending: &PendingPermissions) {
    for (_, responder) in pending.lock().drain() {
        let _ = responder.respond(RequestPermissionResponse::new(
            RequestPermissionOutcome::Cancelled,
        ));
    }
}

fn cancel_pending_user_inputs(pending: &PendingAcpUserInputs) {
    for (_, pending) in pending.lock().drain() {
        let _ = pending
            .responder
            .respond(cancelled_user_input_response(pending.kind));
    }
}

fn cancelled_user_input_response(kind: AcpUserInputKind) -> Value {
    match kind {
        AcpUserInputKind::Cursor => json!({"answers": {}}),
        AcpUserInputKind::Xai => json!({"outcome": "cancelled"}),
    }
}

fn unwrap_xai_question_params(params: &Value) -> &Value {
    if matches!(
        params.get("method").and_then(Value::as_str),
        Some("x.ai/ask_user_question" | "_x.ai/ask_user_question")
    ) {
        params.get("params").unwrap_or(params)
    } else {
        params
    }
}

fn cursor_user_input_questions(params: &Value) -> Vec<UserInputQuestion> {
    params
        .get("questions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|question| {
            let text = question.get("prompt").and_then(Value::as_str)?.trim();
            if text.is_empty() {
                return None;
            }
            let mut options = question
                .get("options")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|option| {
                    let label = option.get("label").and_then(Value::as_str)?.trim();
                    (!label.is_empty()).then(|| UserInputOption {
                        label: label.to_owned(),
                        description: Some(label.to_owned()),
                    })
                })
                .collect::<Vec<_>>();
            if options.is_empty() {
                options.push(UserInputOption {
                    label: "OK".into(),
                    description: Some("Continue".into()),
                });
            }
            Some(UserInputQuestion {
                id: question
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .unwrap_or(text)
                    .to_owned(),
                header: "Question".into(),
                question: text.to_owned(),
                options,
                multi_select: question
                    .get("allowMultiple")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            })
        })
        .collect()
}

fn cursor_user_input_response(params: &Value, submitted: &[UserInputAnswer]) -> Value {
    let mut answers = serde_json::Map::new();
    for question in params
        .get("questions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(id) = question.get("id").and_then(Value::as_str) else {
            continue;
        };
        let values = submitted
            .iter()
            .find(|answer| answer.question_id == id)
            .map(|answer| answer.answers.as_slice())
            .unwrap_or_default();
        let value = if question
            .get("allowMultiple")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            json!(values)
        } else {
            values
                .first()
                .map_or(Value::String(String::new()), |value| json!(value))
        };
        answers.insert(id.to_owned(), value);
    }
    json!({"answers": answers})
}

fn xai_user_input_questions(params: &Value) -> Vec<UserInputQuestion> {
    params
        .get("questions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(|(index, question)| {
            let text = question.get("question").and_then(Value::as_str)?.trim();
            if text.is_empty() {
                return None;
            }
            let mut options = question
                .get("options")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|option| {
                    let label = option.get("label").and_then(Value::as_str)?.trim();
                    (!label.is_empty()).then(|| UserInputOption {
                        label: label.to_owned(),
                        description: option
                            .get("description")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|description| !description.is_empty())
                            .map(str::to_owned),
                    })
                })
                .collect::<Vec<_>>();
            if options.is_empty() {
                options.push(UserInputOption {
                    label: "OK".into(),
                    description: Some("Continue".into()),
                });
            }
            Some(UserInputQuestion {
                id: question
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .unwrap_or(text)
                    .to_owned(),
                header: format!("Question {}", index + 1),
                question: text.to_owned(),
                options,
                multi_select: question
                    .get("multiSelect")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            })
        })
        .collect()
}

fn xai_user_input_response(params: &Value, submitted: &[UserInputAnswer]) -> Value {
    let mut answers = serde_json::Map::new();
    let mut annotations = serde_json::Map::new();
    for question in params
        .get("questions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(question_text) = question.get("question").and_then(Value::as_str) else {
            continue;
        };
        let id = question
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or(question_text);
        let values = submitted
            .iter()
            .find(|answer| answer.question_id == id || answer.question_id == question_text)
            .map(|answer| answer.answers.as_slice())
            .unwrap_or_default();
        let options = question
            .get("options")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        let option_labels = options
            .iter()
            .filter_map(|option| option.get("label").and_then(Value::as_str))
            .collect::<Vec<_>>();
        let selected = values
            .iter()
            .filter(|value| option_labels.contains(&value.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        let notes = values
            .iter()
            .filter(|value| !option_labels.contains(&value.as_str()))
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        let preview = if question
            .get("multiSelect")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            None
        } else {
            selected.iter().find_map(|selected| {
                options.iter().find_map(|option| {
                    (option.get("label").and_then(Value::as_str) == Some(selected.as_str()))
                        .then(|| {
                            option
                                .get("preview")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|preview| !preview.is_empty())
                                .map(str::to_owned)
                        })
                        .flatten()
                })
            })
        };
        answers.insert(
            question_text.to_owned(),
            json!(if selected.is_empty() && !notes.is_empty() {
                vec!["Other".to_owned()]
            } else {
                selected
            }),
        );
        let mut annotation = serde_json::Map::new();
        if let Some(preview) = preview {
            annotation.insert("preview".into(), Value::String(preview));
        }
        if !notes.is_empty() {
            annotation.insert("notes".into(), Value::String(notes));
        }
        if !annotation.is_empty() {
            annotations.insert(question_text.to_owned(), Value::Object(annotation));
        }
    }
    let mut response = json!({"outcome": "accepted", "answers": answers});
    if !annotations.is_empty() {
        response["annotations"] = Value::Object(annotations);
    }
    response
}

fn handle_permission_request(
    request: RequestPermissionRequest,
    responder: PermissionResponder,
    auto_approve: bool,
    pending: &PendingPermissions,
    events: &impl DriverEventSink,
) -> agent_client_protocol::Result<()> {
    let request_id = responder.id().to_string();
    let params = serde_json::to_value(&request)?;
    let options = request
        .options
        .iter()
        .map(|option| PermissionOption {
            id: option.option_id.to_string(),
            label: option.name.clone(),
            allow: matches!(
                option.kind,
                PermissionOptionKind::AllowOnce | PermissionOptionKind::AllowAlways
            ),
        })
        .collect::<Vec<_>>();

    if auto_approve {
        let choice = request
            .options
            .iter()
            .find(|option| option.kind == PermissionOptionKind::AllowAlways)
            .or_else(|| {
                request
                    .options
                    .iter()
                    .find(|option| option.kind == PermissionOptionKind::AllowOnce)
            });
        return match choice {
            Some(choice) => responder.respond(RequestPermissionResponse::new(
                RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
                    choice.option_id.clone(),
                )),
            )),
            None => responder.respond(RequestPermissionResponse::new(
                RequestPermissionOutcome::Cancelled,
            )),
        };
    }

    let raw_title = params.pointer("/toolCall/title").and_then(Value::as_str);
    let reason_or_kind = permission_reason(&params).unwrap_or_else(|| {
        params
            .pointer("/toolCall/kind")
            .and_then(Value::as_str)
            .map(|kind| tr!("permission.agent_wants_to", action = kind))
            .unwrap_or_else(|| tr!("permission.agent_asks_for_permission"))
    });
    let (title, detail) = normalize_permission_text(raw_title, reason_or_kind);
    pending.lock().insert(request_id.clone(), responder);
    if events
        .send(DriverEvent::Permission {
            request_id: request_id.clone(),
            title,
            detail,
            options,
        })
        .is_err()
        && let Some(responder) = pending.lock().remove(&request_id)
    {
        let _ = responder.respond(RequestPermissionResponse::new(
            RequestPermissionOutcome::Cancelled,
        ));
    }
    Ok(())
}

fn handle_session_update(
    provider: ProviderKind,
    notification: SessionNotification,
    events: &impl DriverEventSink,
    state: &mut AcpStreamState,
) -> agent_client_protocol::Result<()> {
    state.last_activity_at = Some(Instant::now());
    let update = serde_json::to_value(notification.update)?;
    let kind = update.get("sessionUpdate").and_then(Value::as_str);
    if provider == ProviderKind::Fx
        && !state.produced_content
        && kind == Some("agent_message_chunk")
        && update
            .pointer("/content/text")
            .and_then(Value::as_str)
            .is_some_and(fx_context_notice)
    {
        return Ok(());
    }
    let is_model_cache_notice = provider == ProviderKind::Antigravity
        && kind == Some("agent_message_chunk")
        && update
            .pointer("/content/text")
            .and_then(Value::as_str)
            .is_some_and(|chunk| {
                push_unknown_model_notice_chunk(&mut state.unknown_model_notice_tail, chunk)
            });
    if is_model_cache_notice {
        state.saw_unknown_model_key_notice = true;
    }
    if matches!(
        kind,
        Some(
            "agent_message_chunk"
                | "agent_thought_chunk"
                | "tool_call"
                | "tool_call_update"
                | "plan"
        )
    ) {
        state.stream_update_seq = state.stream_update_seq.wrapping_add(1);
        state.produced_content = true;
        state.turn_produced_content = true;
        if matches!(kind, Some("tool_call" | "tool_call_update")) {
            state.turn_tools_seen = true;
        }
        if !is_model_cache_notice {
            complete_active_retry_activity(state, events);
        }
    }
    match kind {
        Some("agent_message_chunk") => {
            if let Some(text) = update
                .pointer("/content/text")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                state.turn_phase = AcpTurnPhase::StreamingText;
                state.unattributed_tool_active = false;
                let _ = events.send(DriverEvent::TextDelta(text.to_owned()));
            }
        }
        Some("agent_thought_chunk") => {
            if let Some(text) = update
                .pointer("/content/text")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                state.unattributed_tool_active = false;
                let _ = events.send(DriverEvent::ReasoningDelta(text.to_owned()));
            }
        }
        Some("tool_call" | "tool_call_update") => tool_activity(&update, events, state),
        Some("plan") => {
            let _ = events.send(DriverEvent::Activity {
                id: Some("acp-plan".into()),
                kind: ActivityKind::Plan,
                title: tr!("activity.plan_updated"),
                detail: None,
                complete: false,
            });
        }
        Some("available_commands_update") => {
            let commands = update
                .get("availableCommands")
                .and_then(Value::as_array)
                .map(|list| {
                    list.iter()
                        .filter_map(|command| {
                            let name = command.get("name").and_then(Value::as_str)?;
                            Some(crate::model::ReportedCommand {
                                name: name.to_owned(),
                                description: command
                                    .get("description")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_owned(),
                            })
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            if !commands.is_empty() {
                let _ = events.send(DriverEvent::AvailableCommands(commands));
            }
        }
        Some("session_info_update") => {
            if update.get("title").is_some() {
                let title = update
                    .get("title")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let _ = events.send(DriverEvent::AutoTitleUpdated(title));
            }
        }
        Some("usage_update") => {
            let used = update
                .get("used")
                .and_then(Value::as_u64)
                .filter(|used| *used > 0);
            let window = ["max", "limit", "size", "contextWindow", "context_window"]
                .into_iter()
                .find_map(|key| update.get(key).and_then(Value::as_u64))
                .filter(|window| *window > 0);
            if used.is_some() || window.is_some() {
                let _ = events.send(DriverEvent::UsageUpdated {
                    context_tokens: used,
                    context_window: window,
                });
            }
        }
        // `user_message_chunk` is Waku's own prompt echoed back. Other typed
        // updates currently have no transcript representation.
        _ => {}
    }
    Ok(())
}

fn fx_context_notice(text: &str) -> bool {
    text.starts_with("[context] ") || text.starts_with("skill discovery warning: ")
}

#[derive(Default)]
struct AcpStreamState {
    tools: HashMap<String, (ActivityKind, String)>,
    /// Whether the running turn has produced anything visible. A turn that
    /// ends having produced nothing is the shape a swallowed provider error
    /// takes, which is what makes a native failure worth looking up.
    produced_content: bool,
    /// Current foreground phase for Antigravity stream-stall detection.
    turn_phase: AcpTurnPhase,
    /// Monotone timestamp of the most recent ACP notification, permission/input
    /// interaction, prompt/steer, or SQLite trajectory write.
    last_activity_at: Option<Instant>,
    /// Last observed `(db, wal)` stat stamp used to avoid opening SQLite when
    /// nothing changed on disk.
    last_db_stamp: Option<((u64, u128), Option<(u64, u128)>)>,
    /// Last observed foreground-only SQLite step fingerprint (excludes detached
    /// background tasks so background writes cannot mask a stalled stream).
    last_fg_fingerprint: Option<u64>,
    /// Set when a non-terminal tool update arrives without a `toolCallId`,
    /// preventing false stall cancellation until a completion or model chunk arrives.
    unattributed_tool_active: bool,
    /// Populated when the stall watchdog initiates `session/cancel`.
    stall_cancel: Option<StallCancelState>,
    /// Deadline by which an in-flight `session/cancel` (watchdog or user) must
    /// settle before the driver force-settles locally and fences the connection.
    cancel_deadline: Option<Instant>,
    /// Populated when the user explicitly requests cancel (`CommandMessage::Cancel`),
    /// ensuring user intent wins over any concurrent stall timeout.
    user_cancel_requested: bool,
    /// Bounded count of consecutive SQLite read errors allowed to defer cancellation.
    db_error_vetoes: u8,
    /// Set after force-settling an unresponsive worker so no new foreground prompts
    /// are sent over the wedged connection.
    connection_wedged: bool,
    /// Monotonic identifier incremented on each user-submitted turn.
    turn_id: u64,
    /// Number of automatic stall retries already consumed in the current user turn.
    turn_stall_retries_used: u8,
    /// Number of automatic worker-respawn retries consumed in the current user turn
    /// for transient Antigravity `unknown model key MODEL_PLACEHOLDER_*` cache errors.
    turn_model_cache_retries_used: u8,
    /// Hint set when an Antigravity `agent_message_chunk` carries the `⚠ ... unknown
    /// model key MODEL_PLACEHOLDER_*: model not found` notice so SQLite terminal error
    /// inspection runs even though `produced_content` became true.
    saw_unknown_model_key_notice: bool,
    /// Bounded rolling tail buffer of recent `agent_message_chunk` text for detecting
    /// split-chunk `⚠ ... unknown model key MODEL_PLACEHOLDER_*: model not found` notices.
    unknown_model_notice_tail: String,
    /// True if any tool call started during the current user turn (persists even
    /// after `tools` empties on completion so completed tools veto auto-retry).
    turn_tools_seen: bool,
    /// True if any visible/thought/tool/plan update arrived during the current user turn.
    turn_produced_content: bool,
    /// Monotonic counter incremented on every content/thought/tool/plan ACP update,
    /// guarding against late chunks arriving during async stall settlement or backoff.
    stream_update_seq: u64,
    /// Sticky flag remembering that SQLite already persisted the user's input step in
    /// this turn, preventing duplicate user prompts when `max_auto_retries > 1`.
    turn_user_input_persisted: bool,
    /// Original user prompt for the current turn, used only if SQLite confirms the
    /// user step was not persisted before a zero-output stall cancel.
    turn_original_prompt: Option<String>,
    /// Guards the async settle window between draining `prompt_requests` and either
    /// scheduling `pending_stall_retry` or emitting `TurnFinished`.
    settling_turn_id: Option<u64>,
    /// Scheduled automatic continuation retry awaiting its backoff timer.
    pending_stall_retry: Option<PendingStallRetry>,
    /// Set when a model-cache respawn retry has been handed off to the main loop,
    /// fencing late notifications, permissions, and steers until the old worker exits.
    pending_model_cache_respawn: Option<u64>,
    /// In-flight UI activity `(id, title)` representing an active stall auto-retry,
    /// completed once output resumes or the turn settles.
    active_retry_activity: Option<(String, String)>,
}

/// Pull the agent's explanation out of a permission request's tool call.
fn permission_reason(params: &Value) -> Option<String> {
    let content = params
        .pointer("/toolCall/content")
        .and_then(Value::as_array)?;
    let reason = content
        .iter()
        .filter_map(|entry| {
            entry
                .pointer("/content/text")
                .or_else(|| entry.get("text"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
        })
        .collect::<Vec<_>>()
        .join("\n");
    (!reason.is_empty()).then(|| truncate(&reason, 400))
}

const PERMISSION_TITLE_MAX_CHARS: usize = 120;

/// Keep permission card titles to a single concise line. Some ACP agents (such
/// as Antigravity) place an entire multi-line shell script in `toolCall.title`,
/// which would otherwise blow up the permission header; move the full body into
/// the scrollable `detail` field instead.
fn normalize_permission_text(raw_title: Option<&str>, detail: String) -> (String, String) {
    let trimmed = raw_title.map(str::trim).unwrap_or_default();
    if trimmed.is_empty() {
        return (tr!("permission.run_a_tool"), detail);
    }
    let has_newline = trimmed.contains('\n') || trimmed.contains('\r');
    let too_long = trimmed.chars().count() > PERMISSION_TITLE_MAX_CHARS;
    if !has_newline && !too_long {
        return (trimmed.to_owned(), detail);
    }
    let first_line = trimmed
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or(trimmed);
    let compact_title = truncate(first_line, PERMISSION_TITLE_MAX_CHARS);
    let trimmed_detail = detail.trim();
    let expanded_detail = if trimmed_detail.is_empty() || trimmed_detail == trimmed {
        trimmed.to_owned()
    } else if trimmed_detail.contains(trimmed) {
        trimmed_detail.to_owned()
    } else {
        format!("{trimmed_detail}\n\n{trimmed}")
    };
    (compact_title, expanded_detail)
}

fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    text.chars()
        .take(max_chars)
        .chain(std::iter::once('…'))
        .collect()
}

fn tool_activity(update: &Value, events: &impl DriverEventSink, state: &mut AcpStreamState) {
    let id = update
        .get("toolCallId")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let status = update
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("pending");
    let complete = matches!(status, "completed" | "failed");
    let failed = status == "failed";

    let wire_kind = update.get("kind").and_then(Value::as_str);
    let wire_title = update.get("title").and_then(Value::as_str);
    let stored = id.as_ref().and_then(|id| {
        if complete {
            state.tools.remove(id)
        } else {
            state.tools.get(id).cloned()
        }
    });
    let mut kind = wire_kind
        .map(classify)
        .or_else(|| stored.as_ref().map(|(kind, _)| *kind))
        .unwrap_or(ActivityKind::Tool);
    if matches!(kind, ActivityKind::Search | ActivityKind::Tool)
        && let Some(wire_title) = wire_title
    {
        let named_kind = ActivityKind::from_tool_name(wire_title);
        if named_kind != ActivityKind::Tool {
            kind = named_kind;
        }
    }
    let arguments = update.get("rawInput").filter(|value| !value.is_null());
    let title = activity::input_title(arguments)
        .or_else(|| {
            wire_title
                .filter(|title| !title.is_empty())
                .map(str::to_owned)
        })
        .or_else(|| stored.map(|(_, title)| title))
        .unwrap_or_else(|| "Tool".to_owned());
    if !complete {
        if let Some(id) = id.as_ref() {
            state.tools.insert(id.clone(), (kind, title.clone()));
        } else {
            state.unattributed_tool_active = true;
        }
    } else if state.tools.is_empty() {
        state.unattributed_tool_active = false;
        state.turn_phase = AcpTurnPhase::WaitingForModel;
    }

    let output = update
        .get("content")
        .filter(|value| !value.is_null())
        .or_else(|| update.get("rawOutput").filter(|value| !value.is_null()));
    let (mcp_server, tool_name) = resolve_acp_mcp_tool_identity(update, arguments, wire_title);
    let item =
        activity::tool_activity(id, kind, title, arguments, output, output, failed, complete)
            .with_tool_name(tool_name)
            .with_mcp_server(mcp_server);
    let _ = events.send(DriverEvent::RichActivity(item));
}

fn resolve_acp_mcp_tool_identity<'a>(
    update: &'a Value,
    arguments: Option<&'a Value>,
    wire_title: Option<&'a str>,
) -> (Option<&'a str>, Option<&'a str>) {
    let agy_name = update
        .get("name")
        .and_then(Value::as_str)
        .or_else(|| wire_title.and_then(|title| title.strip_prefix("Run ")))
        .or(wire_title);
    match agy_name {
        Some("mcp_waku_js_repl_js") => return (Some("waku_js_repl"), Some("js")),
        Some("mcp_waku_js_repl_js_reset") => return (Some("waku_js_repl"), Some("js_reset")),
        _ => {}
    }
    let fallback_tool = arguments
        .and_then(|input| input.get("tool_name"))
        .and_then(Value::as_str)
        .or_else(|| wire_title.filter(|title| title.starts_with("mcp__")));
    (None, fallback_tool)
}

fn classify(kind: &str) -> ActivityKind {
    match kind {
        "execute" => ActivityKind::Command,
        "edit" | "delete" | "move" => ActivityKind::FileChange,
        "read" => ActivityKind::FileRead,
        "search" | "fetch" => ActivityKind::Search,
        "think" => ActivityKind::Reasoning,
        _ => ActivityKind::Tool,
    }
}

impl DriverControl for AcpDriver {
    fn prompt(&self, prompt: String) {
        let _ = self.commands.try_send(CommandMessage::Prompt(prompt));
    }

    fn supports_steer(&self) -> bool {
        self.supports_steer
    }

    fn steer(&self, prompt: String) {
        let _ = self.commands.try_send(CommandMessage::Steer(prompt));
    }

    fn cancel(&self) {
        let _ = self.commands.try_send(CommandMessage::Cancel);
    }

    fn refresh_background_work(&self) {
        let _ = self
            .commands
            .try_send(CommandMessage::RefreshBackgroundWork);
    }

    fn cancel_computer_use(&self) {
        if let Some(computer_use) = self.computer_use.as_ref() {
            computer_use.stop();
        }
    }

    fn respond(&self, request_id: String, option_id: String) {
        let _ = self.commands.try_send(CommandMessage::Respond {
            request_id,
            option_id,
        });
    }

    fn respond_user_input(&self, request_id: String, answers: Vec<UserInputAnswer>) {
        let _ = self.commands.try_send(CommandMessage::RespondUserInput {
            request_id,
            answers,
        });
    }

    fn apply_options(&self, options: SessionOptions) -> bool {
        if options.mode != self.mode {
            return false;
        }
        self.commands
            .try_send(CommandMessage::Options(options))
            .is_ok()
    }

    fn rollback(&self, _turns: usize) -> anyhow::Result<Option<ProviderResumeCursor>> {
        Err(anyhow!(
            "conversation rollback is not supported by this provider transport"
        ))
    }
}

impl Drop for AcpDriver {
    fn drop(&mut self) {
        self.cancel_computer_use();
        let _ = self.commands.try_send(CommandMessage::Shutdown);
        let _ = self.shutdown.try_send(());
        self.shutdown.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::schema::v1::{
        SessionConfigSelectOption, SessionMode, SessionModeState, ToolCallUpdate,
        ToolCallUpdateFields,
    };

    fn select_config_option(
        id: &str,
        category: SessionConfigOptionCategory,
        current: &str,
        values: &[&str],
    ) -> SessionConfigOption {
        SessionConfigOption::select(
            id.to_owned(),
            id.to_owned(),
            current.to_owned(),
            values
                .iter()
                .map(|value| SessionConfigSelectOption::new((*value).to_owned(), *value))
                .collect::<Vec<_>>(),
        )
        .category(category)
    }

    #[test]
    fn deepseek_launches_its_supported_acp_profile() {
        let launch = launch_for(
            ProviderKind::DeepSeek,
            Path::new("/usr/local/bin/dsh"),
            RuntimeMode::Ask,
            None,
        )
        .unwrap();

        assert_eq!(launch.args, vec!["acp".to_owned()]);
        assert!(launch.env.is_empty());
    }

    #[test]
    #[ignore = "requires a configured DSH profile and Node.js 24.9 or newer"]
    fn deepseek_live_acp_smoke_uses_configured_route() {
        let binary = crate::command_env::find_executable("dsh")
            .expect("DeepSeek Harness is not installed");
        let models = crate::model_catalog::discover_catalog(ProviderKind::DeepSeek, &binary).0;
        let requested = std::env::var("AGENTOS_DSH_SMOKE_MODEL").ok();
        let model = models
            .into_iter()
            .find(|model| {
                requested.as_deref().is_some_and(|requested| {
                    model.id == requested || model.name.eq_ignore_ascii_case(requested)
                }) || (requested.is_none() && model.is_default)
            })
            .expect("DSH did not advertise the requested or current default model");
        let cwd = std::env::current_dir().expect("current workspace");
        let (events, event_rx) = crate::driver::test_event_channel();
        let driver = AcpDriver::start(
            ProviderKind::DeepSeek,
            DriverStartOptions {
                binary,
                cwd,
                mode: RuntimeMode::Ask,
                model: Some(model.id),
                reasoning_effort: model.default_reasoning_effort,
                service_tier: None,
                context_window: None,
                agent_preset: None,
                computer_use_enabled: false,
                provider_cursor: None,
            },
            events,
        )
        .expect("DSH ACP driver should start");
        let mut text = String::new();
        let mut connected = false;
        loop {
            match event_rx
                .recv_timeout(Duration::from_secs(120))
                .expect("DSH should respond within two minutes")
            {
                DriverEvent::Connected {
                    provider_cursor: Some(ProviderResumeCursor::DeepSeek { .. }),
                } => {
                    connected = true;
                    driver.prompt("请只回复：DSH_LUNA_REAL_OK".into());
                }
                DriverEvent::TextDelta(chunk) => text.push_str(&chunk),
                DriverEvent::TurnFinished { success, .. } => {
                    assert!(success, "DSH model turn failed: {text}");
                    break;
                }
                DriverEvent::Error(error) => panic!("DSH ACP turn failed: {error}"),
                _ => {}
            }
        }
        assert!(connected, "DSH ACP session never connected");
        assert!(text.contains("DSH_LUNA_REAL_OK"), "unexpected response: {text}");
        drop(driver);
    }

    #[test]
    #[ignore = "requires a configured DSH profile and Node.js 24.9 or newer"]
    fn deepseek_live_acp_catalog_does_not_persist_probe_sessions() {
        let binary = crate::command_env::find_executable("dsh")
            .expect("DeepSeek Harness is not installed");
        let profile = crate::agent_profiles::resolve_isolated_profile(ProviderKind::DeepSeek)
            .expect("DeepSeek profile should resolve")
            .expect("DeepSeek profile should be enabled");
        let sessions = profile.directory.join("sessions");
        let before = std::fs::read_dir(&sessions)
            .map(|entries| entries.count())
            .unwrap_or_default();

        let models = crate::model_catalog::discover_catalog(ProviderKind::DeepSeek, &binary).0;

        let after = std::fs::read_dir(&sessions)
            .map(|entries| entries.count())
            .unwrap_or_default();
        assert!(!models.is_empty(), "DSH ACP did not advertise any models");
        assert_eq!(after, before, "catalog discovery wrote a session to DSH history");
    }

    #[test]
    fn cursor_question_response_uses_native_scalar_and_array_answers() {
        let params = json!({
            "toolCallId": "ask-1",
            "questions": [
                {
                    "id": "scope",
                    "prompt": "Which scope?",
                    "options": [{"id": "workspace", "label": "Workspace"}]
                },
                {
                    "id": "checks",
                    "prompt": "Which checks?",
                    "options": [
                        {"id": "tests", "label": "Tests"},
                        {"id": "lint", "label": "Lint"}
                    ],
                    "allowMultiple": true
                }
            ]
        });

        let questions = cursor_user_input_questions(&params);
        assert_eq!(questions.len(), 2);
        assert!(!questions[0].multi_select);
        assert!(questions[1].multi_select);

        let response = cursor_user_input_response(
            &params,
            &[
                UserInputAnswer {
                    question_id: "scope".into(),
                    answers: vec!["Workspace".into()],
                },
                UserInputAnswer {
                    question_id: "checks".into(),
                    answers: vec!["Tests".into(), "Lint".into()],
                },
            ],
        );
        assert_eq!(
            response.pointer("/answers/scope"),
            Some(&json!("Workspace"))
        );
        assert_eq!(
            response.pointer("/answers/checks"),
            Some(&json!(["Tests", "Lint"]))
        );
    }

    #[test]
    fn grok_question_response_keeps_native_labels_and_annotates_custom_text() {
        let params = json!({
            "sessionId": "session-1",
            "toolCallId": "tool-1",
            "mode": "default",
            "questions": [
                {
                    "id": "environment",
                    "question": "Where should this deploy?",
                    "options": [{"label": "Preview", "preview": "Deploy to preview"}],
                    "multiSelect": false
                },
                {
                    "id": "notes",
                    "question": "Anything else?",
                    "options": [{"label": "No"}],
                    "multiSelect": false
                }
            ]
        });
        let response = xai_user_input_response(
            &params,
            &[
                UserInputAnswer {
                    question_id: "environment".into(),
                    answers: vec!["Preview".into()],
                },
                UserInputAnswer {
                    question_id: "notes".into(),
                    answers: vec!["Use the EU region".into()],
                },
            ],
        );

        assert_eq!(response["outcome"], "accepted");
        assert_eq!(
            response.pointer("/answers/Where should this deploy?/0"),
            Some(&json!("Preview"))
        );
        assert_eq!(
            response.pointer("/answers/Anything else?/0"),
            Some(&json!("Other"))
        );
        assert_eq!(
            response.pointer("/annotations/Where should this deploy?/preview"),
            Some(&json!("Deploy to preview"))
        );
        assert_eq!(
            response.pointer("/annotations/Anything else?/notes"),
            Some(&json!("Use the EU region"))
        );
    }

    #[test]
    fn legacy_read_only_sessions_return_to_the_advertised_agent_mode() {
        let modes = SessionModeState::new(
            "plan",
            vec![
                SessionMode::new("agent", "Agent"),
                SessionMode::new("plan", "Plan"),
            ],
        );

        assert_eq!(
            desired_access_mode(ProviderKind::Cursor, Some(&modes), RuntimeMode::FullAccess)
                .map(|mode| mode.to_string()),
            Some("agent".to_owned())
        );
    }

    #[test]
    fn fx_access_mode_selects_ask_or_code() {
        let modes = SessionModeState::new(
            "code",
            vec![
                SessionMode::new("ask", "Ask before sensitive actions"),
                SessionMode::new("code", "Review sensitive actions automatically"),
            ],
        );
        assert_eq!(
            desired_access_mode(ProviderKind::Fx, Some(&modes), RuntimeMode::Ask)
                .map(|mode| mode.to_string()),
            Some("ask".to_owned())
        );
        assert!(
            desired_access_mode(ProviderKind::Fx, Some(&modes), RuntimeMode::FullAccess).is_none()
        );
    }

    #[test]
    fn fx_launches_its_documented_acp_subcommand() {
        let launch = launch_for(ProviderKind::Fx, Path::new("fx"), RuntimeMode::Ask, None).unwrap();
        assert_eq!(launch.args, ["acp"]);
        assert!(launch.env.is_empty());
    }

    #[test]
    fn fx_model_option_ignores_provider_selector_in_same_category() {
        let provider = select_config_option(
            "provider",
            SessionConfigOptionCategory::Model,
            "gateway",
            &["gateway", "codex", "grok"],
        );
        let model = select_config_option(
            "model",
            SessionConfigOptionCategory::Model,
            "openai/gpt-5.6-sol",
            &["openai/gpt-5.6-sol", "anthropic/claude-sonnet-5"],
        );

        assert_eq!(
            fx_model_option(&[provider, model]).map(|option| option.id.to_string()),
            Some("model".to_owned())
        );
    }

    #[test]
    fn fx_gateway_model_selects_the_gateway_route_first() {
        let provider = select_config_option(
            "provider",
            SessionConfigOptionCategory::Model,
            "codex",
            &["gateway", "codex", "grok"],
        );
        let model = select_config_option(
            "model",
            SessionConfigOptionCategory::Model,
            "gpt-5.6-luna",
            &["gpt-5.6-sol", "gpt-5.6-luna"],
        );
        let options = [provider, model];

        let (option, value) =
            fx_model_provider_switch(&options, "openai/gpt-5.6-luna-fast").unwrap();
        assert_eq!(option.id.to_string(), "provider");
        assert_eq!(value, "gateway");
    }

    #[test]
    fn cursor_model_aliases_resolve_to_advertised_parameterized_picker_values() {
        let option = select_config_option(
            "model",
            SessionConfigOptionCategory::Model,
            "default",
            &["default", "grok-4.6", "composer-2.5", "claude-sonnet-4-6"],
        );

        assert_eq!(
            cursor_model_selection(&option, "auto"),
            Some(CursorModelSelection {
                value: "default".into(),
                suffix: String::new(),
            })
        );
        assert_eq!(
            cursor_model_selection(&option, "composer-2.5"),
            Some(CursorModelSelection {
                value: "composer-2.5".into(),
                suffix: String::new(),
            })
        );
        assert_eq!(
            cursor_model_selection(&option, "cursor-grok-4.6-xhigh-fast"),
            Some(CursorModelSelection {
                value: "grok-4.6".into(),
                suffix: "xhigh-fast".into(),
            })
        );
        assert_eq!(
            cursor_model_selection(&option, "claude-4.6-sonnet-medium-thinking"),
            Some(CursorModelSelection {
                value: "claude-sonnet-4-6".into(),
                suffix: "medium-thinking".into(),
            })
        );
    }

    #[test]
    fn cursor_model_suffix_selects_dynamic_effort_thinking_and_fast_options() {
        let selection = CursorModelSelection {
            value: "claude-opus-5".into(),
            suffix: "thinking-extra-high-fast".into(),
        };
        let effort = select_config_option(
            "effort",
            SessionConfigOptionCategory::ThoughtLevel,
            "high",
            &["low", "medium", "high", "xhigh"],
        );
        let extra_high = select_config_option(
            "reasoning",
            SessionConfigOptionCategory::ThoughtLevel,
            "high",
            &["low", "medium", "high", "extra-high"],
        );
        let context = select_config_option(
            "context",
            SessionConfigOptionCategory::ModelConfig,
            "272k",
            &["272k", "1m"],
        );

        assert_eq!(
            cursor_desired_effort_value(&effort, &selection, None).as_deref(),
            Some("xhigh")
        );
        assert_eq!(
            cursor_desired_effort_value(&extra_high, &selection, Some("xhigh")).as_deref(),
            Some("extra-high")
        );
        assert_eq!(cursor_desired_thinking(&selection, None), Some(true));
        assert_eq!(cursor_desired_fast(&selection, None), Some(true));
        assert_eq!(
            cursor_desired_effort_value(&effort, &selection, Some("low")).as_deref(),
            Some("low")
        );
        assert_eq!(
            cursor_desired_fast(&selection, Some("default")),
            Some(false)
        );
        assert_eq!(
            cursor_desired_context_value(&context, Some("1m")).as_deref(),
            Some("1m")
        );
        assert_eq!(
            cursor_desired_thinking(&selection, Some("none")),
            Some(false)
        );
    }

    #[test]
    fn cursor_prefers_model_option_effort_over_thought_level() {
        let thought = select_config_option(
            "reasoning",
            SessionConfigOptionCategory::ThoughtLevel,
            "high",
            &["low", "medium", "high"],
        );
        let effort = select_config_option(
            "effort",
            SessionConfigOptionCategory::Other("model_option".into()),
            "max",
            &["low", "medium", "high", "max"],
        );
        let options = [thought, effort];
        let selected = find_cursor_effort_option(&options).unwrap();
        assert_eq!(selected.id.to_string(), "effort");
    }

    #[test]
    fn a_steer_only_settles_when_the_last_sdk_request_finishes() {
        let requests = Mutex::new(PendingPrompts::default());
        requests
            .lock()
            .insert(RequestId::Str("first".into()), None, "session".into());
        requests
            .lock()
            .insert(RequestId::Str("steer".into()), None, "session".into());
        assert!(!settle_prompt_request(
            &requests,
            &RequestId::Str("first".into())
        ));
        assert!(settle_prompt_request(
            &requests,
            &RequestId::Str("steer".into())
        ));
        assert!(!settle_prompt_request(
            &requests,
            &RequestId::Str("steer".into())
        ));
    }

    #[test]
    fn xai_prompt_complete_settles_a_missing_standard_response_once() {
        let requests = Mutex::new(PendingPrompts::default());
        let request_id = RequestId::Str("sdk-request".into());
        requests.lock().insert(
            request_id.clone(),
            Some("waku-prompt".into()),
            "grok-session".into(),
        );
        let (events, event_rx) = crate::driver::test_event_channel();

        assert_eq!(
            finish_xai_prompt_complete(
                &json!({
                    "sessionId": "grok-session",
                    "promptId": "waku-prompt",
                    "stopReason": "end_turn"
                }),
                &requests,
                &events,
            ),
            Some("grok-session".into())
        );
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::TurnFinished {
                success: true,
                summary: None
            }
        ));
        assert!(!settle_prompt_request(&requests, &request_id));
        assert!(event_rx.try_recv().is_err());
    }

    /// Kimi ends a failed turn with `end_turn` and no content at all, so the
    /// provider's own record is the only thing that can name the cause.
    #[test]
    fn a_recovered_provider_failure_overrides_a_clean_stop_reason() {
        let (events, event_rx) = crossbeam_channel::unbounded();

        assert!(!finish_prompt(
            Ok(PromptResponse::new(StopReason::EndTurn)),
            Some("402 membership inactive".to_owned()),
            &events
        ));

        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::Error(message) if message == "402 membership inactive"
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::TurnFinished {
                success: false,
                summary: None
            }
        ));
    }

    #[test]
    fn typed_prompt_response_settles_the_turn() {
        let (events, event_rx) = crossbeam_channel::unbounded();
        assert!(finish_prompt(
            Ok(PromptResponse::new(StopReason::EndTurn)),
            None,
            &events
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::TurnFinished {
                success: true,
                summary: None
            }
        ));
    }

    #[test]
    fn typed_updates_preserve_text_reasoning_and_correlated_tools() {
        let (events, event_rx) = crossbeam_channel::unbounded();
        let mut state = AcpStreamState::default();
        let updates = [
            json!({"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"thinking"}}),
            json!({"sessionUpdate":"tool_call","toolCallId":"call_1","title":"read","kind":"read","status":"pending","rawInput":{}}),
            json!({"sessionUpdate":"tool_call_update","toolCallId":"call_1","status":"completed","title":"fixture.txt","content":[{"type":"content","content":{"type":"text","text":"waku probe fixture"}}]}),
            json!({"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"OK"}}),
            json!({"sessionUpdate":"usage_update","used":9677,"size":500000}),
        ];
        for update in updates {
            let update = serde_json::from_value(update).unwrap();
            handle_session_update(
                ProviderKind::Cursor,
                SessionNotification::new("s", update),
                &events,
                &mut state,
            )
            .unwrap();
        }

        let seen = event_rx.try_iter().collect::<Vec<_>>();
        assert!(matches!(&seen[0], DriverEvent::ReasoningDelta(text) if text == "thinking"));
        assert!(matches!(&seen[1], DriverEvent::RichActivity(item)
                if item.kind == ActivityKind::FileRead && !item.complete));
        assert!(matches!(&seen[2], DriverEvent::RichActivity(item)
                if item.complete
                    && item.title == "fixture.txt"
                    && item.output.as_deref().is_some_and(|output| output.contains("waku probe fixture"))));
        assert!(matches!(&seen[3], DriverEvent::TextDelta(text) if text == "OK"));
        assert!(matches!(
            &seen[4],
            DriverEvent::UsageUpdated {
                context_tokens: Some(9677),
                context_window: Some(500000),
            }
        ));
    }

    #[test]
    fn fx_context_notices_do_not_become_assistant_text() {
        let (events, event_rx) = crossbeam_channel::unbounded();
        let mut state = AcpStreamState::default();
        for text in [
            "[context] skill catalog omitted 19 entries",
            "skill discovery warning: candidate was skipped",
            "Hi! How can I help?",
            "[context] is ordinary text after the answer starts",
        ] {
            let update = serde_json::from_value(json!({
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": text}
            }))
            .unwrap();
            handle_session_update(
                ProviderKind::Fx,
                SessionNotification::new("s", update),
                &events,
                &mut state,
            )
            .unwrap();
        }

        let seen = event_rx.try_iter().collect::<Vec<_>>();
        assert_eq!(seen.len(), 2);
        assert!(matches!(&seen[0], DriverEvent::TextDelta(text) if text == "Hi! How can I help?"));
        assert!(matches!(&seen[1], DriverEvent::TextDelta(text) if text.starts_with("[context]")));
        assert!(state.produced_content);
    }

    #[test]
    fn grok_launch_passes_reasoning_effort_before_stdio() {
        let launch = launch_for(
            ProviderKind::Grok,
            Path::new("grok"),
            RuntimeMode::Ask,
            Some("xhigh"),
        )
        .unwrap();
        assert_eq!(
            launch.args,
            ["agent", "--reasoning-effort", "xhigh", "stdio"]
        );
        let bare =
            launch_for(ProviderKind::Grok, Path::new("grok"), RuntimeMode::Ask, None).unwrap();
        assert_eq!(bare.args, ["agent", "stdio"]);
    }

    #[test]
    fn grok_set_model_includes_reasoning_effort_meta() {
        let params = set_model_params(
            &SessionId::new("sess"),
            "grok-4.6",
            Some("xhigh"),
            ProviderKind::Grok,
        );
        assert_eq!(params["modelId"], "grok-4.6");
        assert_eq!(params["_meta"]["reasoningEffort"], "xhigh");
    }

    #[test]
    fn permission_reason_preserves_the_agents_explanation() {
        let tool_call = ToolCallUpdate::new(
            "tool-1",
            serde_json::from_value::<ToolCallUpdateFields>(json!({
                "title": "rm -rf build",
                "kind": "execute",
                "content": [
                    {"type":"content","content":{"type":"text","text":"Not in allowlist: rm"}}
                ]
            }))
            .unwrap(),
        );
        let request = RequestPermissionRequest::new("s", tool_call, Vec::new());
        let params = serde_json::to_value(request).unwrap();
        assert_eq!(
            permission_reason(&params).as_deref(),
            Some("Not in allowlist: rm")
        );
    }

    #[test]
    fn normalize_permission_text_moves_multiline_command_title_into_detail() {
        let script = "python3 - <<'PY'\nimport sqlite3\nprint('hello')\nPY";
        let (title, detail) =
            normalize_permission_text(Some(script), "The agent wants to execute".into());
        assert_eq!(title, "python3 - <<'PY'");
        assert!(!title.contains('\n'));
        assert!(detail.starts_with("The agent wants to execute\n\n"));
        assert!(detail.contains("import sqlite3"));
    }

    #[test]
    fn normalize_permission_text_keeps_short_single_line_title() {
        let (title, detail) =
            normalize_permission_text(Some("git status"), "The agent wants to execute".into());
        assert_eq!(title, "git status");
        assert_eq!(detail, "The agent wants to execute");
    }

    #[test]
    fn normalize_permission_text_truncates_overlong_single_line_title() {
        let long_cmd = format!("cargo test {}", "a".repeat(200));
        let (title, detail) = normalize_permission_text(Some(&long_cmd), String::new());
        assert!(title.chars().count() <= PERMISSION_TITLE_MAX_CHARS + 1);
        assert!(title.ends_with('…'));
        assert_eq!(detail, long_cmd);
    }

    /// Drives a real agent through the SDK-backed driver. Ignored by default:
    /// it needs the CLI installed, credentials, and the network.
    #[test]
    #[ignore = "requires an installed, authenticated grok"]
    fn grok_prompt_response_from_the_sdk_finishes_the_turn() {
        let binary = crate::command_env::find_executable("grok").expect("grok is not installed");
        let (events, event_rx) = crate::driver::test_event_channel();
        let driver = AcpDriver::start(
            ProviderKind::Grok,
            DriverStartOptions {
                binary,
                cwd: std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")),
                mode: RuntimeMode::FullAccess,
                model: Some("grok-4.5".into()),
                reasoning_effort: None,
                service_tier: None,
                context_window: None,
                agent_preset: None,
                computer_use_enabled: false,
                provider_cursor: None,
            },
            events,
        )
        .expect("the ACP session should open");

        loop {
            let event = event_rx
                .recv_timeout(Duration::from_secs(60))
                .expect("the agent should report its session");
            match event {
                DriverEvent::Connected {
                    provider_cursor: Some(ProviderResumeCursor::Grok { .. }),
                } => break,
                DriverEvent::Error(error) => panic!("the agent reported: {error}"),
                _ => {}
            }
        }
        driver.prompt("hi".into());
        let mut finished = None;
        while let Ok(event) = event_rx.recv_timeout(Duration::from_secs(120)) {
            match event {
                DriverEvent::TurnFinished { success, .. } => {
                    finished = Some(success);
                    break;
                }
                DriverEvent::Error(error) => panic!("the agent reported: {error}"),
                _ => {}
            }
        }
        assert_eq!(finished, Some(true));
    }

    /// Covers Cursor's provider-private parameterized picker with a model id
    /// whose CLI alias carries both effort and fast-mode values.
    #[test]
    #[ignore = "requires an installed, authenticated cursor-agent"]
    fn cursor_parameterized_model_selection_finishes_a_real_turn() {
        let binary = crate::command_env::find_executable("cursor-agent")
            .expect("cursor-agent is not installed");
        let (events, event_rx) = crate::driver::test_event_channel();
        let driver = AcpDriver::start(
            ProviderKind::Cursor,
            DriverStartOptions {
                binary,
                cwd: std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")),
                mode: RuntimeMode::FullAccess,
                model: Some("cursor-grok-4.6-xhigh".into()),
                reasoning_effort: None,
                service_tier: None,
                context_window: None,
                agent_preset: None,
                computer_use_enabled: false,
                provider_cursor: None,
            },
            events,
        )
        .expect("the ACP session should open");

        loop {
            let event = event_rx
                .recv_timeout(Duration::from_secs(60))
                .expect("the agent should report its session");
            match event {
                DriverEvent::Connected {
                    provider_cursor: Some(ProviderResumeCursor::Cursor { .. }),
                } => break,
                DriverEvent::Error(error) => panic!("the agent reported: {error}"),
                _ => {}
            }
        }
        driver.prompt("Reply exactly OK.".into());

        let mut produced_text = false;
        let mut finished = None;
        while let Ok(event) = event_rx.recv_timeout(Duration::from_secs(120)) {
            match event {
                DriverEvent::TextDelta(text) => produced_text |= !text.is_empty(),
                DriverEvent::TurnFinished { success, .. } => {
                    finished = Some(success);
                    break;
                }
                DriverEvent::Error(error) => panic!("the agent reported: {error}"),
                _ => {}
            }
        }
        assert!(produced_text, "the Cursor turn produced no text");
        assert_eq!(finished, Some(true));
    }

    /// The invariant Kimi's silent failures break: a turn may finish
    /// successfully or report why it did not, but it must never claim success
    /// having produced nothing at all. Holds whether or not the account is
    /// currently able to serve the request.
    #[test]
    #[ignore = "requires an installed, authenticated kimi"]
    fn kimi_never_reports_an_empty_turn_as_a_success() {
        let binary = crate::command_env::find_executable("kimi").expect("kimi is not installed");
        let (events, event_rx) = crate::driver::test_event_channel();
        let driver = AcpDriver::start(
            ProviderKind::Kimi,
            DriverStartOptions {
                binary,
                cwd: std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")),
                mode: RuntimeMode::FullAccess,
                model: None,
                reasoning_effort: None,
                service_tier: None,
                context_window: None,
                agent_preset: None,
                computer_use_enabled: false,
                provider_cursor: None,
            },
            events,
        )
        .expect("the ACP session should open");

        loop {
            let event = event_rx
                .recv_timeout(Duration::from_secs(60))
                .expect("the agent should report its session");
            match event {
                DriverEvent::Connected {
                    provider_cursor: Some(ProviderResumeCursor::Kimi { .. }),
                } => break,
                DriverEvent::Error(error) => panic!("the agent reported: {error}"),
                _ => {}
            }
        }
        driver.prompt("Say hi in three words.".into());

        let mut produced_content = false;
        let mut reported_error = None;
        let mut finished = None;
        while let Ok(event) = event_rx.recv_timeout(Duration::from_secs(120)) {
            match event {
                DriverEvent::TextDelta(_) | DriverEvent::ReasoningDelta(_) => {
                    produced_content = true;
                }
                DriverEvent::Error(error) => reported_error = Some(error),
                DriverEvent::TurnFinished { success, .. } => {
                    finished = Some(success);
                    break;
                }
                _ => {}
            }
        }

        match finished.expect("the turn should settle") {
            true => assert!(
                produced_content,
                "the turn was reported successful without producing anything"
            ),
            false => assert!(
                reported_error.is_some_and(|error| !error.trim().is_empty()),
                "the turn failed without naming a reason"
            ),
        }
    }

    #[test]
    fn antigravity_launch_and_access_modes_follow_acp_contract() {
        let legacy_launch = launch_for(
            ProviderKind::Antigravity,
            Path::new("/cache/agy_acp_server.par"),
            RuntimeMode::FullAccess,
            Some("low"),
        )
        .unwrap();
        if cfg!(target_os = "linux") {
            assert_eq!(legacy_launch.args, ["--uid="]);
        } else {
            assert!(legacy_launch.args.is_empty());
        }

        let cli_ask = launch_for(
            ProviderKind::Antigravity,
            Path::new("/usr/local/bin/agy"),
            RuntimeMode::Ask,
            Some("low"),
        )
        .unwrap();
        assert_eq!(cli_ask.args.first().map(String::as_str), Some("acp"));
        assert!(cli_ask.args.iter().any(|arg| arg == "--process-per-session"));
        assert!(cli_ask.args.iter().any(|arg| arg == "--gemini-dir"));
        assert!(cli_ask.args.iter().any(|arg| arg == "--app-data-dir"));
        assert!(!cli_ask
            .args
            .iter()
            .any(|arg| arg == "--dangerously-skip-permissions"));

        let cli_yolo = launch_for(
            ProviderKind::Antigravity,
            Path::new("/usr/local/bin/agy"),
            RuntimeMode::FullAccess,
            Some("low"),
        )
        .unwrap();
        assert!(cli_yolo
            .args
            .iter()
            .any(|arg| arg == "--dangerously-skip-permissions"));

        assert_eq!(
            reasoning_effort_config_id(ProviderKind::Antigravity),
            "thinking_level"
        );

        // Legacy agy_acp_server.par mode set
        let legacy_modes: SessionModeState = serde_json::from_value(json!({
            "currentModeId": "default",
            "availableModes": [
                {"id": "default", "name": "Default"},
                {"id": "auto_edit", "name": "Auto Edit"},
                {"id": "yolo", "name": "YOLO"}
            ]
        }))
        .unwrap();
        assert!(
            desired_access_mode(
                ProviderKind::Antigravity,
                Some(&legacy_modes),
                RuntimeMode::Ask
            )
            .is_none()
        );
        assert_eq!(
            desired_access_mode(
                ProviderKind::Antigravity,
                Some(&legacy_modes),
                RuntimeMode::AutoAcceptEdits
            )
            .map(|id| id.to_string()),
            Some("auto_edit".into())
        );
        assert_eq!(
            desired_access_mode(
                ProviderKind::Antigravity,
                Some(&legacy_modes),
                RuntimeMode::FullAccess
            )
            .map(|id| id.to_string()),
            Some("yolo".into())
        );

        // Official agy Go CLI 1.5.x mode set (yolo omitted; auto & accept-edits advertised)
        let cli_modes: SessionModeState = serde_json::from_value(json!({
            "currentModeId": "default",
            "availableModes": [
                {"id": "default", "name": "Default"},
                {"id": "auto", "name": "Auto"},
                {"id": "accept-edits", "name": "Accept Edits"},
                {"id": "plan", "name": "Plan"}
            ]
        }))
        .unwrap();
        assert!(
            desired_access_mode(ProviderKind::Antigravity, Some(&cli_modes), RuntimeMode::Ask)
                .is_none()
        );
        assert_eq!(
            desired_access_mode(
                ProviderKind::Antigravity,
                Some(&cli_modes),
                RuntimeMode::AutoAcceptEdits
            )
            .map(|id| id.to_string()),
            Some("accept-edits".into())
        );
        assert_eq!(
            desired_access_mode(
                ProviderKind::Antigravity,
                Some(&cli_modes),
                RuntimeMode::Auto
            )
            .map(|id| id.to_string()),
            Some("auto".into())
        );
        assert_eq!(
            desired_access_mode(
                ProviderKind::Antigravity,
                Some(&cli_modes),
                RuntimeMode::FullAccess
            )
            .map(|id| id.to_string()),
            Some("auto".into())
        );
    }

    #[cfg(unix)]
    #[test]
    fn antigravity_acp_driver_streams_turn_isolates_profile_and_resumes_cursor() {
        use std::os::unix::fs::PermissionsExt as _;

        let sandbox = std::env::temp_dir()
            .canonicalize()
            .unwrap_or_else(|_| std::env::temp_dir())
            .join(format!("waku-agy-acp-e2e-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&sandbox).unwrap();
        let state_file = sandbox.join("rpc_log.json");
        let fake_server = sandbox.join("fake_agy_acp.py");

        let script = r#"#!/usr/bin/env python3
import json, os, sys

log_path = os.environ["FAKE_AGY_LOG"]
def record(entry):
    items = []
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            items = json.load(f)
    items.append(entry)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(items, f)

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

record({
    "event": "spawn",
    "gemini_home": os.environ.get("GEMINI_HOME"),
    "force_file_storage": os.environ.get("AGY_ACP_FORCE_FILE_STORAGE"),
    "cwd": os.getcwd(),
})

config_options = [
    {
        "id": "model",
        "name": "Model",
        "category": "model",
        "type": "select",
        "currentValue": "gemini-3.8-flash",
        "options": [
            {"value": "gemini-3.8-flash", "name": "Gemini 3.8 Flash"},
            {"value": "gemini-4-carbon", "name": "Gemini 4 Carbon"},
        ],
    },
    {
        "id": "thinking_level",
        "name": "Thinking Level",
        "category": "thought_level",
        "type": "select",
        "currentValue": "high",
        "options": [
            {"value": "low", "name": "Low"},
            {"value": "medium", "name": "Medium"},
            {"value": "high", "name": "High"},
        ],
    },
]
modes = {
    "currentModeId": "default",
    "availableModes": [
        {"id": "default", "name": "Default"},
        {"id": "auto_edit", "name": "Auto Edit"},
        {"id": "yolo", "name": "YOLO"},
    ],
}

session_id = "agy-session-test-001"
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    record({"method": method, "params": params})
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "loadSession": True,
                    "sessionCapabilities": {"list": {}, "resume": {}},
                },
                "agentInfo": {
                    "name": "antigravity-acp",
                    "title": "Google Antigravity",
                    "version": "1.4.5",
                },
            },
        })
    elif method == "session/new":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": session_id,
                "modes": modes,
                "configOptions": config_options,
            },
        })
    elif method == "session/resume":
        session_id = params["sessionId"]
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "modes": modes,
                "configOptions": config_options,
            },
        })
    elif method == "session/set_mode":
        send({"jsonrpc": "2.0", "id": req_id, "result": {}})
    elif method == "session/set_config_option":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"configOptions": config_options},
        })
    elif method == "session/prompt":
        sid = params["sessionId"]
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "checking isolated profile"},
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "call-agy-1",
                    "title": "read_file",
                    "kind": "read",
                    "status": "pending",
                    "rawInput": {"Path": "README.md"},
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "call-agy-1",
                    "status": "completed",
                    "title": "README.md",
                    "content": [{"type": "content", "content": {"type": "text", "text": "hello waku"}}],
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Antigravity ACP ready."},
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"stopReason": "end_turn"},
        })
"#;
        std::fs::write(&fake_server, script).unwrap();
        std::fs::set_permissions(&fake_server, std::fs::Permissions::from_mode(0o755)).unwrap();

        let wrapper = sandbox.join("run_fake_agy.sh");
        std::fs::write(
            &wrapper,
            format!(
                "#!/bin/sh\nexport FAKE_AGY_LOG='{}'\nexec python3 '{}' \"$@\"\n",
                state_file.display(),
                fake_server.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();

        let cwd = sandbox.join("workspace");
        std::fs::create_dir_all(&cwd).unwrap();

        // Turn 1: fresh session/new + configOptions + streaming tool & text
        let (events, event_rx) = crate::driver::test_event_channel();
        let driver = AcpDriver::start(
            ProviderKind::Antigravity,
            DriverStartOptions {
                binary: wrapper.clone(),
                cwd: cwd.clone(),
                mode: RuntimeMode::FullAccess,
                model: Some("gemini-3.8-flash".into()),
                reasoning_effort: Some("low".into()),
                service_tier: None,
                context_window: None,
                agent_preset: None,
                computer_use_enabled: false,
                provider_cursor: None,
            },
            events,
        )
        .unwrap();

        let cursor = loop {
            match event_rx.recv_timeout(Duration::from_secs(10)).unwrap() {
                DriverEvent::Connected {
                    provider_cursor: Some(cursor @ ProviderResumeCursor::Antigravity { .. }),
                } => break cursor,
                DriverEvent::Error(err) => panic!("unexpected driver error: {err}"),
                _ => {}
            }
        };
        assert_eq!(cursor.native_id(), "agy-session-test-001");

        driver.prompt("First Antigravity turn".into());
        let mut text = String::new();
        let mut saw_tool_complete = false;
        loop {
            match event_rx.recv_timeout(Duration::from_secs(10)).unwrap() {
                DriverEvent::TextDelta(chunk) => text.push_str(&chunk),
                DriverEvent::RichActivity(item) if item.complete => saw_tool_complete = true,
                DriverEvent::TurnFinished { success, .. } => {
                    assert!(success);
                    break;
                }
                DriverEvent::Error(err) => panic!("turn 1 error: {err}"),
                _ => {}
            }
        }
        assert_eq!(text, "Antigravity ACP ready.");
        assert!(saw_tool_complete);
        drop(driver);

        // Turn 2: resume from persisted ProviderResumeCursor::Antigravity
        let (events2, event_rx2) = crate::driver::test_event_channel();
        let driver2 = AcpDriver::start(
            ProviderKind::Antigravity,
            DriverStartOptions {
                binary: wrapper,
                cwd,
                mode: RuntimeMode::FullAccess,
                model: Some("gemini-3.8-flash".into()),
                reasoning_effort: Some("low".into()),
                service_tier: None,
                context_window: None,
                agent_preset: None,
                computer_use_enabled: false,
                provider_cursor: Some(cursor),
            },
            events2,
        )
        .unwrap();

        loop {
            match event_rx2.recv_timeout(Duration::from_secs(10)).unwrap() {
                DriverEvent::Connected {
                    provider_cursor: Some(ProviderResumeCursor::Antigravity { session_id }),
                } => {
                    assert_eq!(session_id, "agy-session-test-001");
                    break;
                }
                DriverEvent::Error(err) => panic!("resume error: {err}"),
                _ => {}
            }
        }
        driver2.prompt("Resumed Antigravity turn".into());
        loop {
            match event_rx2.recv_timeout(Duration::from_secs(10)).unwrap() {
                DriverEvent::TurnFinished { success, .. } => {
                    assert!(success);
                    break;
                }
                DriverEvent::Error(err) => panic!("turn 2 error: {err}"),
                _ => {}
            }
        }
        drop(driver2);

        let recorded: Vec<Value> =
            serde_json::from_str(&std::fs::read_to_string(&state_file).unwrap()).unwrap();
        let spawn = recorded
            .iter()
            .find(|item| item.get("event").and_then(Value::as_str) == Some("spawn"))
            .unwrap();
        let gemini_home = spawn["gemini_home"].as_str().unwrap();
        assert!(gemini_home.ends_with("antigravity"));
        if let Some(personal) = dirs::home_dir().map(|h| h.join(".gemini")) {
            assert_ne!(Path::new(gemini_home), personal);
        }
        assert_eq!(spawn["force_file_storage"].as_str(), Some("1"));
        assert!(
            recorded
                .iter()
                .any(|item| item.get("method").and_then(Value::as_str) == Some("session/resume"))
        );
        assert!(recorded.iter().any(|item| {
            item.get("method").and_then(Value::as_str) == Some("session/set_config_option")
                && item.pointer("/params/configId").and_then(Value::as_str)
                    == Some("thinking_level")
                && item.pointer("/params/value").and_then(Value::as_str) == Some("low")
        }));

        let _ = std::fs::remove_dir_all(sandbox);
    }

    #[test]
    fn finish_prompt_prefers_rich_native_invalid_media_failure_over_generic_acp_err() {
        let (tx, rx) = crossbeam_channel::unbounded();
        let success = finish_prompt_with_park(
            Err(agent_client_protocol::Error::internal_error()),
            Some("INVALID_MEDIA (error 2011): INVALID_ARGUMENT (code 400)".into()),
            false,
            &tx,
        );
        drop(tx);
        let recorded: Vec<DriverEvent> = rx.iter().collect();
        assert!(!success);
        assert!(recorded.iter().any(|ev| matches!(
            ev,
            DriverEvent::Error(msg) if msg.contains("INVALID_MEDIA (error 2011)")
        )));
        assert!(recorded.iter().any(|ev| matches!(
            ev,
            DriverEvent::TurnFinished { success: false, .. }
        )));
    }

    #[test]
    fn antigravity_stall_watchdog_respects_phases_blockers_and_sqlite_activity() {
        let cfg = AntigravityStallConfig {
            streaming_timeout: Some(Duration::from_secs(90)),
            waiting_timeout: Some(Duration::from_secs(180)),
            cancel_grace: Duration::from_secs(15),
            poll_interval: Duration::from_secs(2),
            max_auto_retries: 1,
            retry_backoff: Duration::from_secs(2),
            max_model_cache_retries: 1,
        };
        let t0 = Instant::now();
        let mut state = AcpStreamState {
            turn_phase: AcpTurnPhase::WaitingForModel,
            last_activity_at: Some(t0),
            last_fg_fingerprint: Some(1001),
            ..Default::default()
        };

        // WaitingForModel does NOT fire at 95s (still within 180s).
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                t0 + Duration::from_secs(95),
                true,
                false,
                Some(1001),
            ),
            StallAction::None
        );
        // WaitingForModel fires at 180s.
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                t0 + Duration::from_secs(180),
                true,
                false,
                Some(1001),
            ),
            StallAction::TriggerCancel { elapsed_secs: 180 }
        );

        // Foreground SQLite fingerprint change counts as live progress and resets the clock.
        state.turn_phase = AcpTurnPhase::StreamingText;
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                t0 + Duration::from_secs(95),
                true,
                false,
                Some(2002),
            ),
            StallAction::None
        );
        assert_eq!(state.last_activity_at, Some(t0 + Duration::from_secs(95)));

        // After 90s of true silence in StreamingText with no tools/blockers, it triggers.
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                t0 + Duration::from_secs(185),
                true,
                false,
                Some(2002),
            ),
            StallAction::TriggerCancel { elapsed_secs: 90 }
        );

        // Active ACP tool or pending permission/user-input vetoes cancellation.
        state
            .tools
            .insert("call_1".into(), (ActivityKind::Command, "run".into()));
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                t0 + Duration::from_secs(300),
                true,
                false,
                Some(2002),
            ),
            StallAction::None
        );
        state.tools.clear();
        state.unattributed_tool_active = true;
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                t0 + Duration::from_secs(450),
                true,
                false,
                Some(2002),
            ),
            StallAction::None
        );
        state.unattributed_tool_active = false;
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                t0 + Duration::from_secs(600),
                true,
                true,
                Some(2002),
            ),
            StallAction::None
        );

        // Stall cancel escalates to ForceSettleUnresponsive after cancel_grace.
        let cancel_at = t0 + Duration::from_secs(1000);
        state.stall_cancel = Some(StallCancelState {
            reason: "stalled".into(),
            elapsed_secs: 90,
            single_pending_request: true,
            cancel_update_seq: 0,
        });
        state.cancel_deadline = Some(cancel_at + cfg.cancel_grace);
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                cancel_at + Duration::from_secs(14),
                true,
                false,
                Some(2002),
            ),
            StallAction::None
        );
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                cancel_at + Duration::from_secs(15),
                true,
                false,
                Some(2002),
            ),
            StallAction::ForceSettleUnresponsive {
                elapsed_secs: 90,
                user_initiated: false,
            }
        );

        // Clicking Stop while a wedged cancel is pending preserves the deadline and
        // escalates cleanly as user_initiated instead of hanging forever.
        state.user_cancel_requested = true;
        state.stall_cancel = None;
        assert_eq!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                cancel_at + Duration::from_secs(14),
                true,
                false,
                Some(2002),
            ),
            StallAction::None
        );
        assert!(matches!(
            evaluate_antigravity_stall(
                &mut state,
                cfg,
                cancel_at + Duration::from_secs(15),
                true,
                false,
                Some(2002),
            ),
            StallAction::ForceSettleUnresponsive {
                user_initiated: true,
                ..
            }
        ));
    }

    #[test]
    fn stall_cancel_overrides_cancelled_and_end_turn_while_preserving_user_cancel() {
        let (events, event_rx) = crossbeam_channel::unbounded();
        let reason = "Antigravity response stream stalled (no update for 90s).".to_owned();

        // Watchdog-initiated cancel fails the turn even when the worker answers `Cancelled` or `EndTurn`.
        for stop_reason in [StopReason::Cancelled, StopReason::EndTurn] {
            assert!(!finish_prompt_with_stall(
                Ok(PromptResponse::new(stop_reason)),
                None,
                Some(reason.clone()),
                false,
                &events,
            ));
            assert!(matches!(
                event_rx.try_recv().unwrap(),
                DriverEvent::Error(msg) if msg == reason
            ));
            assert!(matches!(
                event_rx.try_recv().unwrap(),
                DriverEvent::TurnFinished {
                    success: false,
                    summary: Some(summary)
                } if summary == reason
            ));
        }

        // Confirmed INVALID_MEDIA native failure takes precedence over generic stall cancellation.
        let invalid_media =
            "INVALID_MEDIA (error 2011): INVALID_ARGUMENT (code 400)".to_owned();
        assert!(!finish_prompt_with_stall(
            Ok(PromptResponse::new(StopReason::Cancelled)),
            Some(invalid_media.clone()),
            Some(reason),
            false,
            &events,
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::Error(msg) if msg == invalid_media
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::TurnFinished {
                success: false,
                summary: Some(summary)
            } if summary == invalid_media
        ));

        // User-initiated cancel (stall_failure = None) keeps StopReason::Cancelled => success: true.
        assert!(finish_prompt_with_stall(
            Ok(PromptResponse::new(StopReason::Cancelled)),
            None,
            None,
            false,
            &events,
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::TurnFinished {
                success: true,
                summary: None
            }
        ));
    }

    #[test]
    fn finish_prompt_with_stall_prefers_native_and_rpc_failures_over_stall_banner() {
        let (events, event_rx) = crossbeam_channel::unbounded();
        let stall_reason = "Antigravity response stream stalled (no update for 180s).".to_owned();

        // Native provider error (e.g. auth / quota) must not be masked by stall cancel.
        assert!(!finish_prompt_with_stall(
            Ok(PromptResponse::new(StopReason::Cancelled)),
            Some("429 quota exceeded".into()),
            Some(stall_reason.clone()),
            false,
            &events,
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::Error(msg) if msg == "429 quota exceeded"
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::TurnFinished {
                success: false,
                summary: Some(summary)
            } if summary == "429 quota exceeded"
        ));

        // RPC error must not be masked by stall cancel.
        assert!(!finish_prompt_with_stall(
            Err(agent_client_protocol::Error::internal_error()),
            None,
            Some(stall_reason.clone()),
            false,
            &events,
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::Error(_)
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::TurnFinished {
                success: false,
                summary: Some(_)
            }
        ));

        // Explicit refusal must not be masked by stall cancel.
        assert!(!finish_prompt_with_stall(
            Ok(PromptResponse::new(StopReason::Refusal)),
            None,
            Some(stall_reason),
            false,
            &events,
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap(),
            DriverEvent::TurnFinished {
                success: false,
                summary: Some(summary)
            } if summary == tr!("session.agent_declined_turn")
        ));
    }

    #[test]
    fn antigravity_stall_auto_retry_decision_matrix() {
        let stall = StallCancelState {
            reason: "stalled".into(),
            elapsed_secs: 180,
            single_pending_request: true,
            cancel_update_seq: 0,
        };
        let base = || StallRetryInput {
            provider: ProviderKind::Antigravity,
            stall_cancel: Some(&stall),
            user_cancel: false,
            retries_used: 0,
            max_auto_retries: 1,
            produced_content: false,
            turn_tools_seen: false,
            acp_tools_in_flight: false,
            output_arrived_after_cancel: false,
            response_ok_retryable_stop: true,
            native_failure_present: false,
            has_live_detached_work: false,
            sql_db_readable: Some(true),
            sql_db_exists: true,
            sql_has_user_input: true,
            sql_has_tool_or_planner_output: false,
            sql_has_unfinished_or_cancelled_tool_step: false,
            original_prompt: Some("fix the bug"),
        };

        // 1. Eligible zero-output stall with persisted SQLite user step -> synthetic continuation.
        assert_eq!(
            decide_stall_retry(&base()),
            StallRetryDecision::Retry {
                kind: StallRetryKind::ZeroOutput,
                next_attempt: 1,
                prompt_text: AGY_STALL_RETRY_CONTINUATION_PROMPT.to_owned(),
                elapsed_secs: 180,
            }
        );

        // 2. Eligible zero-output stall when SQLite does NOT exist yet -> resend original prompt.
        let mut no_persisted_user = base();
        no_persisted_user.sql_db_exists = false;
        no_persisted_user.sql_has_user_input = false;
        assert_eq!(
            decide_stall_retry(&no_persisted_user),
            StallRetryDecision::Retry {
                kind: StallRetryKind::ZeroOutput,
                next_attempt: 1,
                prompt_text: "fix the bug".to_owned(),
                elapsed_secs: 180,
            }
        );

        // 3. Exhausted budget or disabled auto-retry -> DoNotRetry.
        let mut exhausted = base();
        exhausted.retries_used = 1;
        assert_eq!(decide_stall_retry(&exhausted), StallRetryDecision::DoNotRetry);

        let mut disabled = base();
        disabled.max_auto_retries = 0;
        assert_eq!(decide_stall_retry(&disabled), StallRetryDecision::DoNotRetry);

        // 4. Mid-turn stalls after partial text or completed tool calls (with existing SQLite DB
        //    and zero unfinished/cancelled tools) schedule MidTurnContinuation.
        let mut partial_text = base();
        partial_text.produced_content = true;
        assert_eq!(
            decide_stall_retry(&partial_text),
            StallRetryDecision::Retry {
                kind: StallRetryKind::MidTurnContinuation,
                next_attempt: 1,
                prompt_text: AGY_MIDTURN_STALL_CONTINUATION_PROMPT.to_owned(),
                elapsed_secs: 180,
            }
        );

        let mut completed_tools = base();
        completed_tools.produced_content = true;
        completed_tools.turn_tools_seen = true;
        completed_tools.sql_has_tool_or_planner_output = true;
        assert_eq!(
            decide_stall_retry(&completed_tools),
            StallRetryDecision::Retry {
                kind: StallRetryKind::MidTurnContinuation,
                next_attempt: 1,
                prompt_text: AGY_MIDTURN_STALL_CONTINUATION_PROMPT.to_owned(),
                elapsed_secs: 180,
            }
        );

        // 5. Mid-turn continuation MUST refuse when SQLite DB is absent, when ACP-only output
        //    has no persisted SQLite user/tool/planner evidence, or when output raced cancel.
        let mut missing_db_midturn = partial_text.clone();
        missing_db_midturn.sql_db_exists = false;
        assert_eq!(
            decide_stall_retry(&missing_db_midturn),
            StallRetryDecision::DoNotRetry
        );

        let mut acp_only_no_sql = partial_text.clone();
        acp_only_no_sql.sql_has_user_input = false;
        acp_only_no_sql.sql_has_tool_or_planner_output = false;
        assert_eq!(
            decide_stall_retry(&acp_only_no_sql),
            StallRetryDecision::DoNotRetry
        );

        let mut raced_cancel = completed_tools.clone();
        raced_cancel.output_arrived_after_cancel = true;
        assert_eq!(
            decide_stall_retry(&raced_cancel),
            StallRetryDecision::DoNotRetry
        );

        // 6. User cancel, in-flight ACP tool, unfinished/cancelled SQLite tool step, non-retryable stop,
        //    native failure, detached work, unreadable DB, missing watcher, or concurrent steer -> DoNotRetry.
        let mut user_cancelled = base();
        user_cancelled.user_cancel = true;
        assert_eq!(decide_stall_retry(&user_cancelled), StallRetryDecision::DoNotRetry);

        let mut tool_in_flight = completed_tools.clone();
        tool_in_flight.acp_tools_in_flight = true;
        assert_eq!(decide_stall_retry(&tool_in_flight), StallRetryDecision::DoNotRetry);

        let mut cancelled_tool_step = completed_tools.clone();
        cancelled_tool_step.sql_has_unfinished_or_cancelled_tool_step = true;
        assert_eq!(
            decide_stall_retry(&cancelled_tool_step),
            StallRetryDecision::DoNotRetry
        );

        let mut bad_stop = base();
        bad_stop.response_ok_retryable_stop = false;
        assert_eq!(decide_stall_retry(&bad_stop), StallRetryDecision::DoNotRetry);

        let mut native_err = base();
        native_err.native_failure_present = true;
        assert_eq!(decide_stall_retry(&native_err), StallRetryDecision::DoNotRetry);

        let mut detached = base();
        detached.has_live_detached_work = true;
        assert_eq!(decide_stall_retry(&detached), StallRetryDecision::DoNotRetry);

        let mut unreadable = base();
        unreadable.sql_db_readable = Some(false);
        assert_eq!(decide_stall_retry(&unreadable), StallRetryDecision::DoNotRetry);

        let mut no_watcher = base();
        no_watcher.sql_db_readable = None;
        assert_eq!(decide_stall_retry(&no_watcher), StallRetryDecision::DoNotRetry);

        let multi_stall = StallCancelState {
            reason: "stalled".into(),
            elapsed_secs: 180,
            single_pending_request: false,
            cancel_update_seq: 0,
        };
        let mut concurrent_steer = base();
        concurrent_steer.stall_cancel = Some(&multi_stall);
        assert_eq!(decide_stall_retry(&concurrent_steer), StallRetryDecision::DoNotRetry);

        let mut other_provider = base();
        other_provider.provider = ProviderKind::Cursor;
        assert_eq!(decide_stall_retry(&other_provider), StallRetryDecision::DoNotRetry);

        // 7. Late tool/content ACP updates during backoff must bump stream_update_seq so RetryDue aborts.
        let mut backoff_state = AcpStreamState::default();
        let baseline_seq = backoff_state.stream_update_seq;
        note_update_during_pending_stall_retry(&mut backoff_state, Some("available_commands_update"));
        assert_eq!(backoff_state.stream_update_seq, baseline_seq);
        note_update_during_pending_stall_retry(&mut backoff_state, Some("tool_call"));
        assert_ne!(backoff_state.stream_update_seq, baseline_seq);

        // 8. Attempt 2/2 keeps continuation prompt when sticky user_input_persisted is true.
        let mut second_retry = base();
        second_retry.retries_used = 1;
        second_retry.max_auto_retries = 2;
        assert_eq!(
            decide_stall_retry(&second_retry),
            StallRetryDecision::Retry {
                kind: StallRetryKind::ZeroOutput,
                next_attempt: 2,
                prompt_text: AGY_STALL_RETRY_CONTINUATION_PROMPT.to_owned(),
                elapsed_secs: 180,
            }
        );

        // 7. Locale keys for auto-retry/continuation status and post-retry failure must resolve.
        let retrying = tr!(
            "activity.antigravity_stall_retrying",
            seconds = 180,
            attempt = 1,
            max = 1
        );
        assert_ne!(retrying, "activity.antigravity_stall_retrying");
        let continuing = tr!(
            "activity.antigravity_stall_continuing",
            seconds = 180,
            attempt = 1,
            max = 1
        );
        assert_ne!(continuing, "activity.antigravity_stall_continuing");
        let after_retries = format_stall_failure_reason(180, 1);
        assert_ne!(
            after_retries,
            "session.antigravity_stream_stalled_after_retries"
        );
        let first_stall = format_stall_failure_reason(180, 0);
        assert_ne!(first_stall, "session.antigravity_stream_stalled");
    }

    #[test]
    fn antigravity_model_cache_error_matching_and_respawn_decision_matrix() {
        let exec_err =
            "agent executor error: generating and executing: unknown model key MODEL_PLACEHOLDER_M532: model not found";
        let construct_err =
            "failed to construct executor: unknown model key MODEL_PLACEHOLDER_M532: model not found";
        assert!(is_antigravity_unknown_model_key_error(exec_err));
        assert!(is_antigravity_unknown_model_key_error(construct_err));
        assert!(is_antigravity_unknown_model_key_notice(&format!(
            "\n⚠ {exec_err}\n"
        )));
        assert!(!is_antigravity_unknown_model_key_notice(exec_err));
        assert!(!is_antigravity_unknown_model_key_error(
            "429 quota exceeded"
        ));

        // Split-chunk warning detection works across chunk boundaries while plain prose does not.
        let mut tail = String::new();
        assert!(!push_unknown_model_notice_chunk(&mut tail, "\n⚠ "));
        assert!(!push_unknown_model_notice_chunk(
            &mut tail,
            "agent executor error: generating and executing: "
        ));
        assert!(push_unknown_model_notice_chunk(
            &mut tail,
            "unknown model key MODEL_PLACEHOLDER_M532: model not found\n"
        ));
        let mut prose_tail = String::new();
        assert!(!push_unknown_model_notice_chunk(&mut prose_tail, exec_err));

        let base = || ModelCacheRespawnInput {
            provider: ProviderKind::Antigravity,
            confirmed_error: Some(exec_err),
            user_cancel: false,
            retries_used: 0,
            max_model_cache_retries: 1,
            has_live_detached_work: false,
            sql_db_readable: Some(true),
            sql_has_user_input: true,
            had_prior_output_or_tools: false,
            original_prompt: Some("continue debugging"),
        };

        // 1. Confirmed SQLite error with persisted user step -> respawn with continuation.
        assert_eq!(
            decide_model_cache_respawn(&base()),
            ModelCacheRespawnDecision::Respawn {
                next_attempt: 1,
                prompt_text: AGY_MODEL_CACHE_RESPAWN_CONTINUATION_PROMPT.to_owned(),
                failure_reason: exec_err.to_owned(),
            }
        );

        // 2. Mid-turn crash after tools completed -> respawn with continuation.
        let mut mid_turn = base();
        mid_turn.sql_has_user_input = false;
        mid_turn.had_prior_output_or_tools = true;
        assert_eq!(
            decide_model_cache_respawn(&mid_turn),
            ModelCacheRespawnDecision::Respawn {
                next_attempt: 1,
                prompt_text: AGY_MODEL_CACHE_RESPAWN_CONTINUATION_PROMPT.to_owned(),
                failure_reason: exec_err.to_owned(),
            }
        );

        // 3. Turn-start crash before user step persisted -> resend original prompt.
        let mut no_persisted_user = base();
        no_persisted_user.sql_has_user_input = false;
        assert_eq!(
            decide_model_cache_respawn(&no_persisted_user),
            ModelCacheRespawnDecision::Respawn {
                next_attempt: 1,
                prompt_text: "continue debugging".to_owned(),
                failure_reason: exec_err.to_owned(),
            }
        );

        // 4. Budget exhausted, disabled, user cancel, detached background work,
        //    unreadable DB (without RPC err), or non-Antigravity -> DoNotRespawn.
        let mut exhausted = base();
        exhausted.retries_used = 1;
        assert_eq!(
            decide_model_cache_respawn(&exhausted),
            ModelCacheRespawnDecision::DoNotRespawn
        );

        let mut disabled = base();
        disabled.max_model_cache_retries = 0;
        assert_eq!(
            decide_model_cache_respawn(&disabled),
            ModelCacheRespawnDecision::DoNotRespawn
        );

        let mut user_cancelled = base();
        user_cancelled.user_cancel = true;
        assert_eq!(
            decide_model_cache_respawn(&user_cancelled),
            ModelCacheRespawnDecision::DoNotRespawn
        );

        let mut detached = base();
        detached.has_live_detached_work = true;
        assert_eq!(
            decide_model_cache_respawn(&detached),
            ModelCacheRespawnDecision::DoNotRespawn
        );

        let mut unreadable = base();
        unreadable.sql_db_readable = Some(false);
        assert_eq!(
            decide_model_cache_respawn(&unreadable),
            ModelCacheRespawnDecision::DoNotRespawn
        );

        let mut other_provider = base();
        other_provider.provider = ProviderKind::Cursor;
        assert_eq!(
            decide_model_cache_respawn(&other_provider),
            ModelCacheRespawnDecision::DoNotRespawn
        );

        // 5. Locale key for model-cache respawn activity resolves cleanly.
        let activity_title = tr!(
            "activity.antigravity_model_cache_retrying",
            attempt = 1,
            max = 1
        );
        assert_ne!(activity_title, "activity.antigravity_model_cache_retrying");
    }

    #[test]
    fn build_acp_mcp_servers_appends_waku_js_repl_with_computer_use_env() {
        let cu = super::super::computer_use::ComputerUseConfig {
            server_path: std::path::PathBuf::from("/Applications/AgentOS Waku.app/Helper"),
            repl_path: std::path::PathBuf::from("/Applications/AgentOS Waku.app/waku_js_repl"),
            skill_path: std::path::PathBuf::from(
                "/Applications/AgentOS Waku.app/Resources/skills/waku-computer-use/SKILL.md",
            ),
            process_directory: std::path::PathBuf::from("/tmp/waku-cu-session"),
        };
        let servers = build_acp_mcp_servers(None, Some(&cu));
        assert_eq!(servers.len(), 1);
        let McpServer::Stdio(stdio) = &servers[0] else {
            panic!("expected stdio MCP server");
        };
        assert_eq!(stdio.name, "waku_js_repl");
        assert_eq!(stdio.command, cu.repl_path);
        let env: HashMap<_, _> = stdio
            .env
            .iter()
            .map(|entry| (entry.name.as_str(), entry.value.as_str()))
            .collect();
        assert_eq!(
            env.get("WAKU_COMPUTER_USE_SERVER"),
            Some(&"/Applications/AgentOS Waku.app/Helper")
        );
        assert_eq!(
            env.get("WAKU_COMPUTER_USE_PROCESS_DIRECTORY"),
            Some(&"/tmp/waku-cu-session")
        );
        assert_eq!(
            env.get("WAKU_JS_REPL_SKILL_PATH"),
            Some(&"/Applications/AgentOS Waku.app/Resources/skills/waku-computer-use/SKILL.md")
        );
    }

    #[test]
    fn antigravity_waku_js_repl_tool_call_sets_mcp_server_tool_name_and_input_title() {
        let (events, event_rx) = crossbeam_channel::unbounded();
        let mut state = AcpStreamState::default();
        let frame = json!({
            "sessionUpdate": "tool_call_update",
            "toolCallId": "call_16231305637187070713",
            "name": "mcp_waku_js_repl_js",
            "status": "completed",
            "kind": "other",
            "title": "Run mcp_waku_js_repl_js",
            "rawInput": {
                "code": "jsRepl.write('ok');",
                "title": "Emit test image"
            },
            "content": [
                {"type": "content", "content": {"type": "text", "text": "ok"}}
            ]
        });
        tool_activity(&frame, &events, &mut state);
        let DriverEvent::RichActivity(item) = event_rx.try_recv().unwrap() else {
            panic!("expected RichActivity event");
        };
        assert_eq!(item.title, "Emit test image");
        assert_eq!(item.mcp_server.as_deref(), Some("waku_js_repl"));
        assert_eq!(item.tool_name.as_deref(), Some("js"));
        assert!(item.complete);
        assert!(!item.failed);
    }
}

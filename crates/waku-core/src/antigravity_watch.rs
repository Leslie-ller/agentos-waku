//! Antigravity SQLite trajectory watcher (AGE-175) & native failure lookup.
//!
//! `agy acp` returns `PromptResponse { stop_reason: EndTurn }` as soon as the
//! foreground turn finishes even when background shell commands (`TaskDetails`),
//! timers/daemons (`schedule`), or subagents (`invoke_subagent`) keep running
//! inside `agy --worker`, and does NOT emit ACP `session/update` notifications
//! when a `<SYSTEM_MESSAGE>` (`task_notification` / `agent_message`) wakes the
//! worker out-of-turn. Meanwhile, `agy --worker` writes every step and in-place
//! status transition to `<GEMINI_HOME>/antigravity-acp/conversations/<sid>.db`.
//!
//! This watcher polls that SQLite trajectory strictly read-only (`SQLITE_OPEN_READ_ONLY`
//! + `PRAGMA query_only = ON`, gated by `.db` + `.db-wal` stat stamps) and maps
//! live background work and autonomous wakeup turns directly onto Waku's native
//! `DriverEvent::BackgroundWork`, `TurnParked`, `TurnStarted`, `TextDelta`,
//! `ReasoningDelta`, `Activity`, and `TurnFinished` events.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OpenFlags};

use crate::model::{
    ActivityKind, BackgroundWorkEvent, BackgroundWorkItem, BackgroundWorkKey, BackgroundWorkKind,
    BackgroundWorkStatus, DriverEvent,
};
use crate::driver::DriverEventSender;

const POLL_ACTIVE: Duration = Duration::from_secs(1);
const POLL_IDLE: Duration = Duration::from_secs(3);
const AUTONOMOUS_TOOL_GAP_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_STEP_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;
const MAX_LOG_TAIL_BYTES: usize = 16 * 1024;

// `exa.cortex_pb.CortexStepType` wire values used when payload decoding is skipped.
const STEP_TYPE_USER_INPUT: i32 = 14;
const STEP_TYPE_PLANNER_RESPONSE: i32 = 15;
const STEP_TYPE_ERROR: i32 = 17;
const STEP_TYPE_SYSTEM_MESSAGE: i32 = 101;
const STEP_TYPE_GENERIC_TOOL: i32 = 132;

// `exa.cortex_pb.CortexStepStatus` wire values (verified against CLI 1.5.7+).
const STEP_STATUS_PENDING: i32 = 1;
const STEP_STATUS_RUNNING: i32 = 2;
const STEP_STATUS_DONE: i32 = 3;
const STEP_STATUS_INVALID: i32 = 4;
const STEP_STATUS_CLEARED: i32 = 5;
const STEP_STATUS_CANCELED: i32 = 6;
const STEP_STATUS_ERROR: i32 = 7;
const STEP_STATUS_GENERATING: i32 = 8;
const STEP_STATUS_WAITING: i32 = 9;
const STEP_STATUS_QUEUED: i32 = 11;
const STEP_STATUS_INTERRUPTED: i32 = 12;

fn is_step_in_progress(status: i32) -> bool {
    matches!(
        status,
        STEP_STATUS_PENDING
            | STEP_STATUS_RUNNING
            | STEP_STATUS_GENERATING
            | STEP_STATUS_WAITING
            | STEP_STATUS_QUEUED
    )
}

fn is_step_terminal(status: i32) -> bool {
    matches!(
        status,
        STEP_STATUS_DONE
            | STEP_STATUS_INVALID
            | STEP_STATUS_CLEARED
            | STEP_STATUS_CANCELED
            | STEP_STATUS_ERROR
            | STEP_STATUS_INTERRUPTED
    )
}

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency protobuf wire decoder for `gemini_coder.Step`
// ---------------------------------------------------------------------------

struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Option<u64> {
        let mut result = 0_u64;
        let mut shift = 0_u32;
        while self.pos < self.buf.len() && shift < 64 {
            let byte = self.buf[self.pos];
            self.pos += 1;
            result |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Some(result);
            }
            shift += 7;
        }
        None
    }

    fn read_tag(&mut self) -> Option<(u32, u8)> {
        let key = self.read_varint()?;
        Some(((key >> 3) as u32, (key & 0x07) as u8))
    }

    fn read_bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.read_varint()? as usize;
        let end = self.pos.checked_add(len)?;
        if end > self.buf.len() {
            return None;
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Some(slice)
    }

    fn read_string(&mut self) -> Option<String> {
        let bytes = self.read_bytes()?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_field(&mut self, wire_type: u8) -> Option<()> {
        match wire_type {
            0 => {
                self.read_varint()?;
                Some(())
            }
            1 => {
                let end = self.pos.checked_add(8)?;
                if end > self.buf.len() {
                    return None;
                }
                self.pos = end;
                Some(())
            }
            2 => {
                self.read_bytes()?;
                Some(())
            }
            5 => {
                let end = self.pos.checked_add(4)?;
                if end > self.buf.len() {
                    return None;
                }
                self.pos = end;
                Some(())
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct DecodedToolCall {
    id: String,
    name: String,
    arguments_json: String,
}

#[derive(Clone, Debug, Default)]
struct DecodedTaskDetails {
    id: String,
    log_uri: String,
    progress: String,
    description: String,
    is_daemon: bool,
    title: String,
}

#[derive(Clone, Debug, Default)]
struct DecodedSystemMessage {
    event_type: String,
    sender: String,
    content: String,
    render_title: String,
}

#[derive(Clone, Debug, Default)]
struct DecodedSubagent {
    subagent_name: String,
    prompt: String,
    conversation_id: String,
}

#[derive(Clone, Debug, Default)]
struct DecodedPlanner {
    response: String,
    thinking: String,
    has_tool_calls: bool,
}

#[derive(Clone, Debug, Default)]
struct DecodedError {
    user_error_message: String,
    short_error: String,
    full_error: String,
    details: String,
    rpc_error_details: Vec<String>,
    user_error_number: String,
}

#[derive(Clone, Debug, Default)]
struct DecodedStep {
    idx: i64,
    step_type: i32,
    status: i32,
    payload_truncated: bool,
    created_at_secs: Option<i64>,
    has_user_input: bool,
    tool_call: Option<DecodedToolCall>,
    task_details: Option<DecodedTaskDetails>,
    system_message: Option<DecodedSystemMessage>,
    subagent: Option<DecodedSubagent>,
    planner: Option<DecodedPlanner>,
    error: Option<DecodedError>,
    generic_args: Vec<(String, String)>,
    generic_result: Option<String>,
}

fn decode_timestamp_secs(bytes: &[u8]) -> Option<i64> {
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        let (tag, wt) = r.read_tag()?;
        if tag == 1 && wt == 0 {
            return Some(r.read_varint()? as i64);
        }
        r.skip_field(wt)?;
    }
    None
}

fn decode_tool_call(bytes: &[u8]) -> DecodedToolCall {
    let mut out = DecodedToolCall::default();
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        let Some((tag, wt)) = r.read_tag() else {
            break;
        };
        match (tag, wt) {
            (1, 2) => {
                if let Some(s) = r.read_string() {
                    out.id = s;
                }
            }
            (2, 2) => {
                if let Some(s) = r.read_string() {
                    out.name = s;
                }
            }
            (3, 2) => {
                if let Some(s) = r.read_string() {
                    out.arguments_json = s;
                }
            }
            _ => {
                if r.skip_field(wt).is_none() {
                    break;
                }
            }
        }
    }
    out
}

fn decode_task_details(bytes: &[u8]) -> DecodedTaskDetails {
    let mut out = DecodedTaskDetails::default();
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        let Some((tag, wt)) = r.read_tag() else {
            break;
        };
        match (tag, wt) {
            (1, 2) => {
                if let Some(s) = r.read_string() {
                    out.id = s;
                }
            }
            (2, 2) => {
                if let Some(s) = r.read_string() {
                    out.log_uri = s;
                }
            }
            (3, 2) => {
                if let Some(s) = r.read_string() {
                    out.progress = s;
                }
            }
            (4, 2) => {
                if let Some(s) = r.read_string() {
                    out.description = s;
                }
            }
            (6, 0) => {
                if let Some(v) = r.read_varint() {
                    out.is_daemon = v != 0;
                }
            }
            (7, 2) => {
                if let Some(s) = r.read_string() {
                    out.title = s;
                }
            }
            _ => {
                if r.skip_field(wt).is_none() {
                    break;
                }
            }
        }
    }
    out
}

fn decode_render_title(bytes: &[u8]) -> String {
    let mut title = String::new();
    let mut markdown = String::new();
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        let Some((tag, wt)) = r.read_tag() else {
            break;
        };
        match (tag, wt) {
            (1, 2) => {
                if let Some(s) = r.read_string() {
                    title = s;
                }
            }
            (2, 2) => {
                if let Some(s) = r.read_string() {
                    markdown = s;
                }
            }
            _ => {
                if r.skip_field(wt).is_none() {
                    break;
                }
            }
        }
    }
    if !title.trim().is_empty() {
        title
    } else {
        markdown
    }
}

fn decode_system_message(bytes: &[u8]) -> DecodedSystemMessage {
    let mut out = DecodedSystemMessage::default();
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        let Some((tag, wt)) = r.read_tag() else {
            break;
        };
        match (tag, wt) {
            (2, 2) => {
                if let Some(sub) = r.read_bytes() {
                    out.render_title = decode_render_title(sub);
                }
            }
            (3, 2) => {
                if let Some(s) = r.read_string() {
                    out.event_type = s;
                }
            }
            (4, 2) => {
                if let Some(sub) = r.read_bytes() {
                    let mut sr = WireReader::new(sub);
                    while !sr.is_eof() {
                        let Some((stag, swt)) = sr.read_tag() else {
                            break;
                        };
                        match (stag, swt) {
                            (3, 2) => {
                                if let Some(s) = sr.read_string() {
                                    out.sender = s;
                                }
                            }
                            (4, 2) => {
                                if let Some(s) = sr.read_string() {
                                    out.content = s;
                                }
                            }
                            _ => {
                                if sr.skip_field(swt).is_none() {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                if r.skip_field(wt).is_none() {
                    break;
                }
            }
        }
    }
    out
}

fn decode_subagent(bytes: &[u8]) -> DecodedSubagent {
    let mut out = DecodedSubagent::default();
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        let Some((tag, wt)) = r.read_tag() else {
            break;
        };
        match (tag, wt) {
            (1, 2) => {
                if let Some(s) = r.read_string() {
                    out.subagent_name = s;
                }
            }
            (2, 2) => {
                if let Some(s) = r.read_string() {
                    out.prompt = s;
                }
            }
            (5, 2) => {
                if let Some(s) = r.read_string() {
                    out.conversation_id = s;
                }
            }
            _ => {
                if r.skip_field(wt).is_none() {
                    break;
                }
            }
        }
    }
    out
}

fn decode_planner(bytes: &[u8]) -> DecodedPlanner {
    let mut out = DecodedPlanner::default();
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        let Some((tag, wt)) = r.read_tag() else {
            break;
        };
        match (tag, wt) {
            (1, 2) => {
                if let Some(s) = r.read_string() {
                    out.response = s;
                }
            }
            (3, 2) => {
                if let Some(s) = r.read_string() {
                    out.thinking = s;
                }
            }
            (7, 2) => {
                // `PlannerResponse.tool_calls` (repeated ToolCall): when present,
                // this planner step is mid-cascade and will be followed by tool
                // execution + another PlannerResponse.
                if let Some(bytes) = r.read_bytes()
                    && !bytes.is_empty()
                {
                    out.has_tool_calls = true;
                }
            }
            _ => {
                if r.skip_field(wt).is_none() {
                    break;
                }
            }
        }
    }
    out
}

fn decode_error_details(bytes: &[u8]) -> DecodedError {
    let mut out = DecodedError::default();
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        let Some((tag, wt)) = r.read_tag() else {
            break;
        };
        match (tag, wt) {
            (1, 2) => {
                if let Some(s) = r.read_string() {
                    out.user_error_message = s;
                }
            }
            (2, 2) => {
                if let Some(s) = r.read_string() {
                    out.short_error = s;
                }
            }
            (3, 2) => {
                if let Some(s) = r.read_string() {
                    out.full_error = s;
                }
            }
            (5, 2) => {
                if let Some(s) = r.read_string() {
                    out.details = s;
                }
            }
            (10, 2) => {
                if let Some(s) = r.read_string() {
                    out.rpc_error_details.push(s);
                }
            }
            (12, 2) => {
                if let Some(s) = r.read_string() {
                    out.user_error_number = s;
                }
            }
            _ => {
                if r.skip_field(wt).is_none() {
                    break;
                }
            }
        }
    }
    out
}

fn decode_generic_step(bytes: &[u8]) -> (Vec<(String, String)>, Option<String>) {
    let mut args = Vec::new();
    let mut result_text = None;
    let mut r = WireReader::new(bytes);
    while !r.is_eof() {
        let Some((tag, wt)) = r.read_tag() else {
            break;
        };
        match (tag, wt) {
            (1, 2) => {
                if let Some(sub) = r.read_bytes() {
                    let mut name = String::new();
                    let mut val = String::new();
                    let mut sr = WireReader::new(sub);
                    while !sr.is_eof() {
                        let Some((stag, swt)) = sr.read_tag() else {
                            break;
                        };
                        match (stag, swt) {
                            (1, 2) => {
                                if let Some(s) = sr.read_string() {
                                    name = s;
                                }
                            }
                            (2, 2) => {
                                if let Some(s) = sr.read_string() {
                                    val = s;
                                }
                            }
                            _ => {
                                if sr.skip_field(swt).is_none() {
                                    break;
                                }
                            }
                        }
                    }
                    if !name.is_empty() {
                        args.push((name, val));
                    }
                }
            }
            (2, 2) => {
                if let Some(sub) = r.read_bytes() {
                    let mut sr = WireReader::new(sub);
                    while !sr.is_eof() {
                        let Some((stag, swt)) = sr.read_tag() else {
                            break;
                        };
                        if stag == 1 && swt == 2 {
                            if let Some(s) = sr.read_string()
                                && !s.trim().is_empty()
                            {
                                result_text = Some(s);
                            }
                        } else if sr.skip_field(swt).is_none() {
                            break;
                        }
                    }
                }
            }
            _ => {
                if r.skip_field(wt).is_none() {
                    break;
                }
            }
        }
    }
    (args, result_text)
}

fn decode_step(
    idx: i64,
    col_status: i32,
    col_task_details: Option<&[u8]>,
    payload: &[u8],
) -> DecodedStep {
    let mut step = DecodedStep {
        idx,
        status: col_status,
        ..Default::default()
    };
    if let Some(td_bytes) = col_task_details
        && !td_bytes.is_empty()
    {
        let td = decode_task_details(td_bytes);
        if !td.id.trim().is_empty() {
            step.task_details = Some(td);
        }
    }

    let mut r = WireReader::new(payload);
    while !r.is_eof() {
        let Some((tag, wt)) = r.read_tag() else {
            break;
        };
        match (tag, wt) {
            (4, 0) => {
                if let Some(v) = r.read_varint()
                    && v != 0
                {
                    step.status = v as i32;
                }
            }
            (5, 2) => {
                if let Some(sub) = r.read_bytes() {
                    let mut mr = WireReader::new(sub);
                    while !mr.is_eof() {
                        let Some((mtag, mwt)) = mr.read_tag() else {
                            break;
                        };
                        match (mtag, mwt) {
                            (1, 2) => {
                                if let Some(ts) = mr.read_bytes() {
                                    step.created_at_secs = decode_timestamp_secs(ts);
                                }
                            }
                            (4, 2) => {
                                if let Some(tc) = mr.read_bytes() {
                                    let decoded = decode_tool_call(tc);
                                    if !decoded.name.is_empty() || !decoded.id.is_empty() {
                                        step.tool_call = Some(decoded);
                                    }
                                }
                            }
                            _ => {
                                if mr.skip_field(mwt).is_none() {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            (19, 2) => {
                if r.read_bytes().is_some() {
                    step.has_user_input = true;
                }
            }
            (20, 2) => {
                if let Some(sub) = r.read_bytes() {
                    step.planner = Some(decode_planner(sub));
                }
            }
            (24, 2) => {
                if let Some(sub) = r.read_bytes() {
                    let mut er = WireReader::new(sub);
                    while !er.is_eof() {
                        let Some((etag, ewt)) = er.read_tag() else {
                            break;
                        };
                        // `CortexStepErrorMessage` encodes `Error` at field 3 (`24.3`) in
                        // modern `agy` builds (and field 1 in older fixtures).
                        if matches!(etag, 1 | 3) && ewt == 2 {
                            if let Some(err_bytes) = er.read_bytes() {
                                step.error = Some(decode_error_details(err_bytes));
                            }
                        } else if er.skip_field(ewt).is_none() {
                            break;
                        }
                    }
                }
            }
            (31, 2) => {
                if let Some(sub) = r.read_bytes()
                    && step.error.is_none()
                {
                    step.error = Some(decode_error_details(sub));
                }
            }
            (114, 2) => {
                if let Some(sub) = r.read_bytes() {
                    step.system_message = Some(decode_system_message(sub));
                }
            }
            (140, 2) => {
                if let Some(sub) = r.read_bytes() {
                    let (args, res) = decode_generic_step(sub);
                    step.generic_args = args;
                    step.generic_result = res;
                }
            }
            (143, 2) => {
                if let Some(sub) = r.read_bytes() {
                    let subagent = decode_subagent(sub);
                    if !subagent.conversation_id.trim().is_empty() {
                        step.subagent = Some(subagent);
                    }
                }
            }
            (148, 2) => {
                if let Some(sub) = r.read_bytes() {
                    let td = decode_task_details(sub);
                    if !td.id.trim().is_empty() {
                        step.task_details = Some(td);
                    }
                }
            }
            _ => {
                if r.skip_field(wt).is_none() {
                    break;
                }
            }
        }
    }
    step
}

// ---------------------------------------------------------------------------
// SQLite Trajectory Reader (strictly read-only)
// ---------------------------------------------------------------------------

pub fn antigravity_conversations_dir() -> Option<PathBuf> {
    let profile = crate::agent_profiles::resolve_isolated_profile(crate::model::ProviderKind::Antigravity)
        .ok()
        .flatten()?;
    Some(
        profile
            .directory
            .join("antigravity-acp")
            .join("conversations"),
    )
}

fn open_readonly(db: &Path) -> Option<Connection> {
    if !db.is_file() || fs::metadata(db).ok()?.len() == 0 {
        return None;
    }
    let conn = Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .ok()?;
    let _ = conn.busy_timeout(Duration::from_millis(250));
    let _ = conn.execute_batch("PRAGMA query_only = ON;");
    Some(conn)
}

fn db_stat_stamp(db: &Path) -> Option<((u64, u128), Option<(u64, u128)>)> {
    let stamp_of = |p: &Path| -> Option<(u64, u128)> {
        let meta = fs::metadata(p).ok()?;
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(UNIX_EPOCH)
            .ok()?
            .as_nanos();
        Some((meta.len(), mtime))
    };
    let main = stamp_of(db)?;
    let mut wal_os = db.as_os_str().to_os_string();
    wal_os.push("-wal");
    let wal = stamp_of(Path::new(&wal_os));
    Some((main, wal))
}

fn max_step_idx(db: &Path) -> i64 {
    let Some(conn) = open_readonly(db) else {
        return -1;
    };
    conn.query_row("SELECT COALESCE(MAX(idx), -1) FROM steps", [], |r| r.get(0))
        .unwrap_or(-1)
}

fn try_read_steps_since(db: &Path, min_idx: i64) -> Option<Vec<DecodedStep>> {
    let conn = open_readonly(db)?;
    let mut stmt = conn
        .prepare(
            "SELECT idx, step_type, status, task_details, \
             CASE WHEN length(step_payload) <= ?2 THEN step_payload ELSE NULL END, \
             COALESCE(length(step_payload), 0) > ?2 \
             FROM steps WHERE idx >= ?1 ORDER BY idx ASC",
        )
        .or_else(|_| {
            conn.prepare(
                "SELECT idx, 0, status, task_details, \
                 CASE WHEN length(step_payload) <= ?2 THEN step_payload ELSE NULL END, \
                 COALESCE(length(step_payload), 0) > ?2 \
                 FROM steps WHERE idx >= ?1 ORDER BY idx ASC",
            )
        })
        .ok()?;
    let rows = stmt
        .query_map(rusqlite::params![min_idx, MAX_STEP_PAYLOAD_BYTES as i64], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i32>(1).unwrap_or(0),
                r.get::<_, i32>(2).unwrap_or(0),
                r.get::<_, Option<Vec<u8>>>(3).unwrap_or(None),
                r.get::<_, Option<Vec<u8>>>(4).unwrap_or(None),
                r.get::<_, i64>(5).unwrap_or(0) != 0,
            ))
        })
        .ok()?;
    let mut steps = Vec::new();
    for row in rows {
        let (idx, step_type, status, td_col, payload, payload_truncated) = row.ok()?;
        let payload_bytes = payload.unwrap_or_default();
        let mut step = decode_step(idx, status, td_col.as_deref(), &payload_bytes);
        step.step_type = step_type;
        step.payload_truncated = payload_truncated;
        steps.push(step);
    }
    Some(steps)
}

fn read_steps_since(db: &Path, min_idx: i64) -> Vec<DecodedStep> {
    try_read_steps_since(db, min_idx).unwrap_or_default()
}

fn file_uri_to_path(uri: &str) -> Option<PathBuf> {
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix("file://") {
        return Some(PathBuf::from(rest));
    }
    if Path::new(trimmed).is_absolute() {
        return Some(PathBuf::from(trimmed));
    }
    None
}

fn read_log_tail(path: &Path) -> Option<String> {
    let mut file = fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len() as usize;
    if len == 0 {
        return None;
    }
    let start = len.saturating_sub(MAX_LOG_TAIL_BYTES);
    if start > 0 {
        let _ = file.seek(SeekFrom::Start(start as u64));
    }
    let mut buf = Vec::with_capacity(len.saturating_sub(start));
    file.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    (!text.trim().is_empty()).then_some(text)
}

fn is_server_restart_notice(sys: &DecodedSystemMessage) -> bool {
    sys.event_type.trim().is_empty() && sys.sender.trim() == "system"
}

fn is_wakeup_system_message(sys: &DecodedSystemMessage) -> bool {
    matches!(
        sys.event_type.trim(),
        "task_notification" | "agent_message"
    )
}

fn inspect_subagent_status(conversations_dir: &Path, sub_id: &str) -> BackgroundWorkStatus {
    let child_db = conversations_dir.join(format!("{sub_id}.db"));
    let Some(conn) = open_readonly(&child_db) else {
        return BackgroundWorkStatus::Starting;
    };
    let Ok(mut stmt) = conn.prepare("SELECT status FROM steps ORDER BY idx DESC LIMIT 8") else {
        return BackgroundWorkStatus::Running;
    };
    let statuses: Vec<i32> = stmt
        .query_map([], |r| r.get::<_, i32>(0))
        .ok()
        .map(|rows| rows.flatten().collect())
        .unwrap_or_default();
    if statuses.is_empty() {
        return BackgroundWorkStatus::Running;
    }
    if statuses.iter().any(|&s| is_step_in_progress(s)) {
        return BackgroundWorkStatus::Running;
    }
    match statuses[0] {
        STEP_STATUS_ERROR => BackgroundWorkStatus::Failed,
        STEP_STATUS_CANCELED | STEP_STATUS_INTERRUPTED => BackgroundWorkStatus::Stopped,
        _ => BackgroundWorkStatus::Completed,
    }
}

fn extract_background_items(
    conversations_dir: &Path,
    steps: &[DecodedStep],
) -> Vec<(BackgroundWorkItem, bool)> {
    let restart_idx = steps
        .iter()
        .filter(|s| {
            s.system_message
                .as_ref()
                .is_some_and(is_server_restart_notice)
        })
        .map(|s| s.idx)
        .max();

    let mut task_notifs: HashMap<&str, (i64, String)> = HashMap::new();
    for step in steps {
        if let Some(sys) = step.system_message.as_ref()
            && sys.event_type.trim() == "task_notification"
            && !sys.sender.trim().is_empty()
        {
            task_notifs.insert(sys.sender.trim(), (step.idx, sys.content.clone()));
        }
    }

    let mut out = Vec::new();
    for step in steps {
        if let Some(td) = step.task_details.as_ref() {
            let task_id = td.id.trim();
            if task_id.is_empty() {
                continue;
            }
            let is_schedule = step
                .tool_call
                .as_ref()
                .is_some_and(|c| c.name.trim() == "schedule");
            let kind = if is_schedule || td.is_daemon {
                BackgroundWorkKind::Monitor
            } else {
                BackgroundWorkKind::Process
            };
            let title = [td.title.as_str(), td.description.as_str(), task_id]
                .into_iter()
                .map(str::trim)
                .find(|s| !s.is_empty())
                .unwrap_or("Background task")
                .lines()
                .next()
                .unwrap_or("Background task")
                .chars()
                .take(120)
                .collect::<String>();

            let notif = task_notifs.get(task_id);
            let status = if is_step_in_progress(step.status) {
                if restart_idx.is_some_and(|r| step.idx < r) {
                    BackgroundWorkStatus::Stopped
                } else if notif.is_some_and(|(n_idx, _)| *n_idx > step.idx) {
                    BackgroundWorkStatus::Completed
                } else if kind == BackgroundWorkKind::Monitor {
                    BackgroundWorkStatus::Monitoring
                } else {
                    BackgroundWorkStatus::Running
                }
            } else if matches!(step.status, STEP_STATUS_CANCELED | STEP_STATUS_INTERRUPTED) {
                BackgroundWorkStatus::Stopped
            } else if step.status == STEP_STATUS_ERROR {
                BackgroundWorkStatus::Failed
            } else {
                BackgroundWorkStatus::Completed
            };

            let mut item = BackgroundWorkItem::new(kind, task_id.to_owned(), title, status);
            item.background = true;
            if let Some(secs) = step.created_at_secs
                && secs > 0
            {
                item.started_at_ms = (secs as u64) * 1000;
            }
            item.updated_at_ms = unix_ms_now();
            if !td.description.trim().is_empty() {
                item.detail = Some(td.description.trim().chars().take(240).collect());
            } else if !td.progress.trim().is_empty() {
                item.detail = Some(td.progress.trim().chars().take(240).collect());
            }
            item.origin_activity_id = step
                .tool_call
                .as_ref()
                .map(|c| c.id.trim().to_owned())
                .filter(|id| !id.is_empty());
            if let Some(log_path) = file_uri_to_path(&td.log_uri) {
                item.output = read_log_tail(&log_path);
            }
            if item.output.is_none() {
                item.output = step
                    .generic_result
                    .clone()
                    .or_else(|| notif.map(|(_, c)| c.clone()))
                    .filter(|s| !s.trim().is_empty());
            }
            let counts_as_detached_wait = !td.is_daemon && status.is_live();
            out.push((item, counts_as_detached_wait));
            continue;
        }

        if let Some(sub) = step.subagent.as_ref()
            && step.status != STEP_STATUS_ERROR
        {
            let sub_id = sub.conversation_id.trim();
            if sub_id.is_empty() {
                continue;
            }
            let mut killed = restart_idx.is_some_and(|r| step.idx < r);
            let mut agent_reply: Option<String> = None;
            for later in steps.iter().filter(|l| l.idx > step.idx) {
                if let Some(sys) = later.system_message.as_ref()
                    && sys.event_type.trim() == "agent_message"
                    && sys.sender.trim() == sub_id
                    && !sys.content.trim().is_empty()
                {
                    agent_reply = Some(sys.content.clone());
                }
                if let Some(tc) = later.tool_call.as_ref()
                    && tc.name.trim() == "manage_subagents"
                    && later.status != STEP_STATUS_ERROR
                {
                    let args_str = &tc.arguments_json;
                    if args_str.contains("kill_all")
                        || (args_str.contains("kill") && args_str.contains(sub_id))
                    {
                        killed = true;
                    }
                }
            }
            let status = if killed {
                BackgroundWorkStatus::Stopped
            } else {
                inspect_subagent_status(conversations_dir, sub_id)
            };
            let title = if !sub.subagent_name.trim().is_empty() {
                sub.subagent_name.trim().to_owned()
            } else {
                format!("Subagent {}", &sub_id[..sub_id.len().min(8)])
            };
            let mut item = BackgroundWorkItem::new(
                BackgroundWorkKind::Subagent,
                sub_id.to_owned(),
                title,
                status,
            );
            item.background = true;
            if let Some(secs) = step.created_at_secs
                && secs > 0
            {
                item.started_at_ms = (secs as u64) * 1000;
            }
            item.updated_at_ms = unix_ms_now();
            if !sub.prompt.trim().is_empty() {
                item.detail = Some(sub.prompt.trim().chars().take(240).collect());
            }
            item.output = agent_reply;
            let counts_as_detached_wait = status.is_live();
            out.push((item, counts_as_detached_wait));
        }
    }
    out
}

fn extract_turn_failure(steps: &[DecodedStep], after_idx: i64) -> Option<(String, bool)> {
    let last = steps
        .iter()
        .rev()
        .find(|s| s.idx > after_idx && s.task_details.is_none() && s.subagent.is_none())?;
    let err = last.error.as_ref()?;
    let terminal_banner = err.user_error_message.trim().trim_end_matches('.')
        == "Agent execution terminated due to error";
    if !terminal_banner && last.status != STEP_STATUS_ERROR {
        return None;
    }
    let rpc_info = crate::antigravity_media::extract_rpc_error_info(
        &err.rpc_error_details,
        &err.details,
        &err.full_error,
        &err.user_error_number,
    );
    let base = [
        err.short_error.as_str(),
        err.full_error.as_str(),
        err.user_error_message.as_str(),
    ]
    .into_iter()
    .map(str::trim)
    .find(|s| !s.is_empty())
    .unwrap_or_default();
    let decorated =
        crate::antigravity_media::decorate_with_rpc_info(base, rpc_info.as_ref());
    if decorated.trim().is_empty() {
        return None;
    }
    let is_invalid_media = rpc_info
        .as_ref()
        .is_some_and(crate::antigravity_media::RpcErrorInfo::is_invalid_media)
        || crate::antigravity_media::is_invalid_media_error_text(&decorated)
        || crate::antigravity_media::is_invalid_media_error_text(&err.short_error)
        || crate::antigravity_media::is_invalid_media_error_text(&err.full_error);
    Some((decorated.chars().take(800).collect(), is_invalid_media))
}

// ---------------------------------------------------------------------------
// Live Background Watcher Thread
// ---------------------------------------------------------------------------

/// After SQLite records a terminal final `PlannerResponse` in native ACP
/// streaming mode (`agy 1.5.x`), wait briefly for any trailing stdout
/// `agent_message_chunk` frames to drain through `acp.rs` before closing the
/// autonomous turn.
const ACP_STREAM_DRAIN_GRACE: Duration = Duration::from_millis(450);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ForegroundProgressProbe {
    /// Deterministic fingerprint over foreground steps only (`idx > foreground_start_idx`,
    /// excluding detached `TaskDetails`/`Subagent`). Changes when a new foreground step
    /// appears or an active foreground step grows/changes status in place, while ignoring
    /// background task writes in the same SQLite database.
    pub foreground_fingerprint: Option<u64>,
    /// True only when a foreground non-planner tool step is actively executing
    /// (`RUNNING` or `WAITING`), not while merely `GENERATING`, `PENDING`, or `QUEUED`.
    pub running_tool_step: bool,
    /// True when an existing non-empty trajectory DB failed to open or query transiently.
    pub db_read_error: bool,
}

#[derive(Debug)]
pub struct ForegroundSettlement {
    pub has_live_detached_work: bool,
    pub native_failure: Option<String>,
    pub turn_start_idx: i64,
    pub is_invalid_media: bool,
}

/// Strictly read-only inspection of the current foreground attempt (`idx > foreground_start_idx`)
/// performed without clearing `foreground_active` or emitting watcher events.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ForegroundAttemptInspection {
    /// True when SQLite opened and queried cleanly (or no trajectory DB exists yet).
    pub db_readable: bool,
    /// True only when the SQLite trajectory file actually exists on disk and was queried cleanly.
    pub db_exists: bool,
    /// True if a foreground `UserInput` step (tag 19) is persisted after `foreground_start_idx`.
    pub has_user_input_step: bool,
    /// True if any foreground non-detached step recorded tool work, planner response text,
    /// or planner tool calls.
    pub has_tool_or_planner_output: bool,
    /// True if any foreground non-detached tool or unclassified step is still unfinished or was
    /// cancelled/interrupted (status not in `DONE`, `CLEARED`, `ERROR`), blocking mid-turn continuation.
    pub has_unfinished_or_cancelled_tool_step: bool,
    /// True if any detached background task/subagent is currently live.
    pub has_live_detached_work: bool,
    /// Native provider failure recorded in the latest foreground step, if any.
    pub native_failure: Option<String>,
}

struct WatcherShared {
    foreground_active: bool,
    foreground_start_idx: i64,
    birth_step_idx: i64,
    synced_step_idx: i64,
    native_acp_streams_wakeups: bool,
    autonomous_turn_open: bool,
    last_autonomous_progress_at: Option<Instant>,
    acp_last_activity_at: Option<Instant>,
    terminal_reply_seen_at: Option<Instant>,
    has_live_detached_work: bool,
    emitted_thinking_len: HashMap<i64, usize>,
    emitted_response_len: HashMap<i64, usize>,
    emitted_tools: HashSet<(i64, bool)>,
    last_item_fingerprints: HashMap<BackgroundWorkKey, (BackgroundWorkStatus, Option<usize>)>,
    last_stamp: Option<((u64, u128), Option<(u64, u128)>)>,
    force_poll: bool,
}

pub struct AntigravityTrajectoryWatcher {
    conversations_dir: PathBuf,
    db_path: PathBuf,
    events: DriverEventSender,
    shared: Arc<(Mutex<WatcherShared>, Condvar)>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl AntigravityTrajectoryWatcher {
    pub fn start(
        conversations_dir: PathBuf,
        native_session_id: &str,
        events: DriverEventSender,
    ) -> Self {
        Self::start_with_mode(conversations_dir, native_session_id, events, false)
    }

    pub fn start_with_mode(
        conversations_dir: PathBuf,
        native_session_id: &str,
        events: DriverEventSender,
        native_acp_streams_wakeups: bool,
    ) -> Self {
        let db_path = conversations_dir.join(format!("{native_session_id}.db"));
        let initial_max = max_step_idx(&db_path);
        let shared = Arc::new((
            Mutex::new(WatcherShared {
                foreground_active: false,
                foreground_start_idx: initial_max,
                birth_step_idx: (initial_max + 1).max(0),
                synced_step_idx: initial_max,
                native_acp_streams_wakeups,
                autonomous_turn_open: false,
                last_autonomous_progress_at: None,
                acp_last_activity_at: None,
                terminal_reply_seen_at: None,
                has_live_detached_work: false,
                emitted_thinking_len: HashMap::new(),
                emitted_response_len: HashMap::new(),
                emitted_tools: HashSet::new(),
                last_item_fingerprints: HashMap::new(),
                last_stamp: None,
                force_poll: false,
            }),
            Condvar::new(),
        ));
        let stop = Arc::new(AtomicBool::new(false));

        let t_dir = conversations_dir.clone();
        let t_db = db_path.clone();
        let t_events = events.clone();
        let t_shared = shared.clone();
        let t_stop = stop.clone();

        let handle = std::thread::Builder::new()
            .name("waku-agy-bg-watch".into())
            .spawn(move || {
                watch_loop(&t_dir, &t_db, &t_events, &t_shared, &t_stop);
            })
            .ok();

        Self {
            conversations_dir,
            db_path,
            events,
            shared,
            stop,
            handle,
        }
    }

    /// Called by `acp.rs` whenever an unsolicited `session/update` arrives
    /// from `agy 1.5.x` while no foreground `session/prompt` is active.
    /// Ensures `TurnStarted` is emitted before the first ACP delta and keeps
    /// the drain grace timer fresh while stdout chunks are still arriving.
    pub fn note_acp_autonomous_update(&self, opens_turn: bool) {
        let (lock, cvar) = &*self.shared;
        let Ok(mut state) = lock.lock() else {
            return;
        };
        if state.foreground_active {
            return;
        }
        let now = Instant::now();
        state.acp_last_activity_at = Some(now);
        if opens_turn {
            if !state.autonomous_turn_open {
                state.autonomous_turn_open = true;
                state.terminal_reply_seen_at = None;
                state.last_autonomous_progress_at = Some(now);
                let _ = self.events.send(DriverEvent::TurnStarted);
                state.force_poll = true;
                cvar.notify_one();
            } else {
                state.last_autonomous_progress_at = Some(now);
            }
        } else if state.autonomous_turn_open {
            state.last_autonomous_progress_at = Some(now);
        }
    }

    pub fn mark_foreground_start(&self) {
        let cur_max = max_step_idx(&self.db_path);
        let (lock, cvar) = &*self.shared;
        if let Ok(mut state) = lock.lock() {
            state.foreground_active = true;
            state.foreground_start_idx = cur_max;
            state.autonomous_turn_open = false;
            state.last_autonomous_progress_at = None;
            state.acp_last_activity_at = None;
            state.terminal_reply_seen_at = None;
            state.force_poll = true;
            cvar.notify_one();
        }
    }

    pub fn conversations_dir(&self) -> &Path {
        &self.conversations_dir
    }

    pub fn on_foreground_settled(
        &self,
        produced_content: bool,
        prompt_failed: bool,
    ) -> ForegroundSettlement {
        let (lock, cvar) = &*self.shared;
        let Ok(mut state) = lock.lock() else {
            return ForegroundSettlement {
                has_live_detached_work: false,
                native_failure: None,
                turn_start_idx: -1,
                is_invalid_media: false,
            };
        };
        state.foreground_active = false;
        let turn_start_idx = state.foreground_start_idx;
        let steps = read_steps_since(&self.db_path, state.birth_step_idx);
        let failure_tuple = (!produced_content || prompt_failed)
            .then(|| extract_turn_failure(&steps, turn_start_idx))
            .flatten();
        let (native_failure, is_invalid_media) = match failure_tuple {
            Some((msg, invalid_media)) => (Some(msg), invalid_media),
            None => (None, false),
        };
        if let Some(max_idx) = steps.last().map(|s| s.idx) {
            state.synced_step_idx = state.synced_step_idx.max(max_idx);
        }
        let has_live = sync_background_items(&self.conversations_dir, &steps, &self.events, &mut state);
        state.has_live_detached_work = has_live;
        state.last_stamp = db_stat_stamp(&self.db_path);
        state.force_poll = true;
        cvar.notify_one();
        ForegroundSettlement {
            has_live_detached_work: has_live,
            native_failure,
            turn_start_idx,
            is_invalid_media,
        }
    }

    pub fn has_live_detached_work(&self) -> bool {
        self.shared
            .0
            .lock()
            .map(|s| s.has_live_detached_work || s.autonomous_turn_open)
            .unwrap_or(false)
    }

    /// Disables the native-ACP wakeup stream assumption (used when the ACP
    /// connection is permanently fenced after a stalled turn with live detached
    /// background work so subsequent autonomous wakeups still stream from SQLite).
    pub fn disable_native_acp_streams(&self) {
        if let Ok(mut state) = self.shared.0.lock() {
            state.native_acp_streams_wakeups = false;
        }
    }

    /// Lightweight `(db, wal)` stat stamp used by the ACP stall watchdog to avoid
    /// opening SQLite on every tick when nothing changed on disk.
    pub fn db_stamp(&self) -> Option<((u64, u128), Option<(u64, u128)>)> {
        db_stat_stamp(&self.db_path)
    }

    /// Probes ONLY the current foreground cascade (`idx > foreground_start_idx`) in
    /// SQLite strictly read-only:
    /// - Computes a fingerprint over foreground steps (excluding detached `TaskDetails`
    ///   and active `Subagent` rows) so background work cannot mask a stalled foreground stream.
    /// - Loads `step_payload` only for `RUNNING`/`WAITING` rows within the 4 MiB cap
    ///   so long cascades with large completed tool outputs stay cheap to probe.
    /// - Reports `running_tool_step = true` ONLY for foreground non-planner steps in
    ///   `RUNNING` or `WAITING` status (never `GENERATING`/`PENDING`/`QUEUED`).
    pub fn foreground_progress_probe(&self) -> ForegroundProgressProbe {
        let foreground_start_idx = match self.shared.0.lock() {
            Ok(state) => state.foreground_start_idx,
            Err(_) => return ForegroundProgressProbe::default(),
        };
        if !self.db_path.is_file() {
            return ForegroundProgressProbe::default();
        }
        let Some(conn) = open_readonly(&self.db_path) else {
            let db_read_error = fs::metadata(&self.db_path)
                .map(|m| m.len() > 0)
                .unwrap_or(false);
            return ForegroundProgressProbe {
                foreground_fingerprint: None,
                running_tool_step: false,
                db_read_error,
            };
        };
        let min_idx = foreground_start_idx.saturating_add(1);
        let Ok(mut stmt) = conn.prepare(
            "SELECT idx, step_type, status, task_details, COALESCE(length(step_payload), 0), \
             CASE WHEN status IN (2, 9) AND length(step_payload) <= ?2 THEN step_payload ELSE NULL END \
             FROM steps WHERE idx >= ?1 ORDER BY idx ASC",
        ) else {
            return ForegroundProgressProbe {
                foreground_fingerprint: None,
                running_tool_step: false,
                db_read_error: true,
            };
        };
        let Ok(rows) = stmt.query_map(rusqlite::params![min_idx, MAX_STEP_PAYLOAD_BYTES as i64], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i32>(1).unwrap_or(0),
                r.get::<_, i32>(2).unwrap_or(0),
                r.get::<_, Option<Vec<u8>>>(3).unwrap_or(None),
                r.get::<_, i64>(4).unwrap_or(0).max(0) as u64,
                r.get::<_, Option<Vec<u8>>>(5).unwrap_or(None),
            ))
        }) else {
            return ForegroundProgressProbe {
                foreground_fingerprint: None,
                running_tool_step: false,
                db_read_error: true,
            };
        };
        // FNV-1a 64-bit hash over foreground steps only.
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut saw_foreground_step = false;
        let mut running_tool_step = false;
        let mut mix = |v: u64| {
            hash ^= v;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for row in rows {
            let Ok((idx, step_type, status, td_col, payload_len, payload)) = row else {
                return ForegroundProgressProbe {
                    foreground_fingerprint: None,
                    running_tool_step: false,
                    db_read_error: true,
                };
            };
            let payload_bytes = payload.unwrap_or_default();
            let step = decode_step(idx, status, td_col.as_deref(), &payload_bytes);
            if step.task_details.is_some() || step.subagent.is_some() {
                continue;
            }
            saw_foreground_step = true;
            mix(idx as u64);
            mix(step.status as u64);
            mix(payload_len);
            let is_non_tool_step_type =
                matches!(step_type, STEP_TYPE_USER_INPUT | STEP_TYPE_PLANNER_RESPONSE);
            if !is_non_tool_step_type
                && step.planner.is_none()
                && step.system_message.is_none()
                && step.error.is_none()
                && matches!(step.status, STEP_STATUS_RUNNING | STEP_STATUS_WAITING)
                && (step.tool_call.is_some()
                    || !step.generic_args.is_empty()
                    || (payload_bytes.is_empty() && payload_len <= MAX_STEP_PAYLOAD_BYTES as u64)
                    || step.status == STEP_STATUS_RUNNING)
            {
                running_tool_step = true;
            }
        }
        ForegroundProgressProbe {
            foreground_fingerprint: saw_foreground_step.then_some(hash),
            running_tool_step,
            db_read_error: false,
        }
    }

    /// Inspects the current foreground attempt without clearing `foreground_active`
    /// or emitting watcher events, so `acp.rs` can decide automatic stall retry
    /// while keeping watcher foreground ownership intact across retry backoff.
    pub fn inspect_foreground_attempt(&self) -> ForegroundAttemptInspection {
        let (foreground_start_idx, birth_step_idx, cached_live) = match self.shared.0.lock() {
            Ok(state) => (
                state.foreground_start_idx,
                state.birth_step_idx,
                state.has_live_detached_work,
            ),
            Err(_) => {
                return ForegroundAttemptInspection {
                    db_readable: false,
                    ..Default::default()
                };
            }
        };
        if !self.db_path.is_file() {
            return ForegroundAttemptInspection {
                db_readable: true,
                db_exists: false,
                has_live_detached_work: cached_live,
                ..Default::default()
            };
        }
        let min_idx = birth_step_idx.min(foreground_start_idx.saturating_add(1));
        let Some(steps) = try_read_steps_since(&self.db_path, min_idx) else {
            return ForegroundAttemptInspection {
                db_readable: false,
                db_exists: true,
                has_live_detached_work: cached_live,
                ..Default::default()
            };
        };
        let native_failure = extract_turn_failure(&steps, foreground_start_idx).map(|(msg, _)| msg);
        let has_live_detached_work = extract_background_items(&self.conversations_dir, &steps)
            .iter()
            .any(|(_, counts_detached)| *counts_detached);
        let mut has_user_input_step = false;
        let mut has_tool_or_planner_output = false;
        let mut has_unfinished_or_cancelled_tool_step = false;
        for step in steps.iter().filter(|s| s.idx > foreground_start_idx) {
            if step.task_details.is_some() || step.subagent.is_some() {
                continue;
            }
            if step.has_user_input || step.step_type == STEP_TYPE_USER_INPUT {
                has_user_input_step = true;
            }
            let planner_has_output = step
                .planner
                .as_ref()
                .is_some_and(|p| !p.response.trim().is_empty() || p.has_tool_calls);
            let is_known_non_tool_type = matches!(
                step.step_type,
                STEP_TYPE_USER_INPUT
                    | STEP_TYPE_PLANNER_RESPONSE
                    | STEP_TYPE_ERROR
                    | STEP_TYPE_SYSTEM_MESSAGE
            );
            // Identify tool steps from explicit tool metadata or step_type without excluding
            // steps that also carry step-level error details (e.g. a CANCELED tool step with
            // a "context canceled" error blob).
            let has_explicit_tool_identity = step.tool_call.is_some()
                || !step.generic_args.is_empty()
                || step.generic_result.is_some()
                || step.step_type == STEP_TYPE_GENERIC_TOOL;
            let is_unclassified_non_planner = !is_known_non_tool_type
                && !step.has_user_input
                && step.planner.is_none()
                && step.system_message.is_none()
                && step.error.is_none();
            if planner_has_output || has_explicit_tool_identity {
                has_tool_or_planner_output = true;
            }
            let step_settled = matches!(
                step.status,
                STEP_STATUS_DONE | STEP_STATUS_CLEARED | STEP_STATUS_ERROR
            );
            if !step_settled
                && (has_explicit_tool_identity
                    || (is_unclassified_non_planner
                        && (step.step_type != 0 || step.payload_truncated)))
            {
                has_unfinished_or_cancelled_tool_step = true;
            }
        }
        ForegroundAttemptInspection {
            db_readable: true,
            db_exists: true,
            has_user_input_step,
            has_tool_or_planner_output,
            has_unfinished_or_cancelled_tool_step,
            has_live_detached_work,
            native_failure,
        }
    }

    pub fn refresh_now(&self) {
        let (lock, cvar) = &*self.shared;
        if let Ok(mut state) = lock.lock() {
            state.force_poll = true;
            cvar.notify_one();
        }
    }
}

impl Drop for AntigravityTrajectoryWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        {
            let _guard = self.shared.0.lock();
            self.shared.1.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn sync_background_items(
    conversations_dir: &Path,
    steps: &[DecodedStep],
    events: &DriverEventSender,
    state: &mut WatcherShared,
) -> bool {
    let items = extract_background_items(conversations_dir, steps);
    let mut any_live_detached = false;
    for (item, counts_detached) in items {
        if counts_detached {
            any_live_detached = true;
        }
        let fp = (item.status, item.output.as_ref().map(String::len));
        if state.last_item_fingerprints.get(&item.key) != Some(&fp) {
            state.last_item_fingerprints.insert(item.key.clone(), fp);
            let _ = events.send(DriverEvent::BackgroundWork(BackgroundWorkEvent::Upsert(
                item,
            )));
        }
    }
    any_live_detached
}

fn watch_loop(
    conversations_dir: &Path,
    db_path: &Path,
    events: &DriverEventSender,
    shared: &(Mutex<WatcherShared>, Condvar),
    stop: &AtomicBool,
) {
    let (lock, cvar) = shared;
    while !stop.load(Ordering::Acquire) {
        let wait_duration = {
            let Ok(mut state) = lock.lock() else {
                break;
            };
            let stamp = db_stat_stamp(db_path);
            let gap_timed_out = state.autonomous_turn_open
                && state
                    .last_autonomous_progress_at
                    .is_some_and(|t| t.elapsed() >= AUTONOMOUS_TOOL_GAP_TIMEOUT);
            let drain_pending = state.autonomous_turn_open && state.terminal_reply_seen_at.is_some();
            let should_scan = state.force_poll
                || gap_timed_out
                || drain_pending
                || (stamp.is_some() && stamp != state.last_stamp);
            state.force_poll = false;
            if should_scan {
                state.last_stamp = stamp;
                let steps = read_steps_since(db_path, state.birth_step_idx);
                let any_live_detached =
                    sync_background_items(conversations_dir, &steps, events, &mut state);
                state.has_live_detached_work = any_live_detached;

                if !state.foreground_active {
                    drive_autonomous_wakeups(&steps, any_live_detached, events, &mut state);
                }
            }
            if state.terminal_reply_seen_at.is_some() {
                Duration::from_millis(200)
            } else if state.has_live_detached_work
                || state.autonomous_turn_open
                || state.foreground_active
            {
                POLL_ACTIVE
            } else {
                POLL_IDLE
            }
        };

        let Ok(guard) = lock.lock() else {
            break;
        };
        if !stop.load(Ordering::Acquire) && !guard.force_poll {
            let _ = cvar.wait_timeout(guard, wait_duration);
        }
    }
}

fn drive_autonomous_wakeups(
    steps: &[DecodedStep],
    any_live_detached: bool,
    events: &DriverEventSender,
    state: &mut WatcherShared,
) {
    let post_steps: Vec<&DecodedStep> = steps
        .iter()
        .filter(|s| s.idx > state.synced_step_idx)
        .collect();
    if post_steps.is_empty() {
        return;
    }

    let has_wakeup_trigger = post_steps.iter().any(|s| {
        s.system_message
            .as_ref()
            .is_some_and(is_wakeup_system_message)
            || s.planner.is_some()
            || s.tool_call.is_some()
    });
    if !state.autonomous_turn_open && !has_wakeup_trigger {
        return;
    }

    let emit_sqlite_content = !state.native_acp_streams_wakeups;
    let mut any_visible_work = false;
    for step in &post_steps {
        if let Some(planner) = step.planner.as_ref() {
            let prev_t = state
                .emitted_thinking_len
                .get(&step.idx)
                .copied()
                .unwrap_or(0);
            if planner.thinking.len() > prev_t && planner.thinking.is_char_boundary(prev_t) {
                if !state.autonomous_turn_open {
                    state.autonomous_turn_open = true;
                    let _ = events.send(DriverEvent::TurnStarted);
                }
                let delta = planner.thinking[prev_t..].to_owned();
                state
                    .emitted_thinking_len
                    .insert(step.idx, planner.thinking.len());
                if emit_sqlite_content {
                    let _ = events.send(DriverEvent::ReasoningDelta(delta));
                }
                any_visible_work = true;
            }
            let prev_r = state
                .emitted_response_len
                .get(&step.idx)
                .copied()
                .unwrap_or(0);
            if planner.response.len() > prev_r && planner.response.is_char_boundary(prev_r) {
                if !state.autonomous_turn_open {
                    state.autonomous_turn_open = true;
                    let _ = events.send(DriverEvent::TurnStarted);
                }
                let delta = planner.response[prev_r..].to_owned();
                state
                    .emitted_response_len
                    .insert(step.idx, planner.response.len());
                if emit_sqlite_content {
                    let _ = events.send(DriverEvent::TextDelta(delta));
                }
                any_visible_work = true;
            }
        }
        if let Some(tc) = step.tool_call.as_ref()
            && !tc.name.trim().is_empty()
        {
            let complete = is_step_terminal(step.status);
            if state.emitted_tools.insert((step.idx, complete)) {
                if !state.autonomous_turn_open {
                    state.autonomous_turn_open = true;
                    let _ = events.send(DriverEvent::TurnStarted);
                }
                if emit_sqlite_content {
                    let kind = classify_agy_tool_kind(&tc.name);
                    let id = if tc.id.trim().is_empty() {
                        format!("agy-auto-step-{}", step.idx)
                    } else {
                        tc.id.trim().to_owned()
                    };
                    let _ = events.send(DriverEvent::Activity {
                        id: Some(id),
                        kind,
                        title: tc.name.trim().to_owned(),
                        detail: step
                            .generic_result
                            .as_deref()
                            .map(|s| s.chars().take(240).collect()),
                        complete,
                    });
                }
                any_visible_work = true;
            }
        }
    }

    if any_visible_work {
        state.last_autonomous_progress_at = Some(Instant::now());
        state.terminal_reply_seen_at = None;
    }

    if !state.autonomous_turn_open {
        return;
    }

    // Check if every step in this autonomous wakeup cascade has reached a
    // terminal status (excluding background TaskDetails / Subagent steps which
    // stay in progress across turns by design).
    let foreground_step_still_running = post_steps.iter().any(|s| {
        s.task_details.is_none() && s.subagent.is_none() && is_step_in_progress(s.status)
    });
    if foreground_step_still_running {
        state.terminal_reply_seen_at = None;
        return;
    }

    // Never close the autonomous turn immediately after a tool step (e.g.
    // `read_file` -> DONE) or a tool-calling `PlannerResponse`: `agy --worker`
    // is about to insert the follow-up `PlannerResponse` with the final answer
    // on the next tick. Close immediately once the last non-background step is
    // a terminal final `PlannerResponse` (no `tool_calls`) or terminal error/cancel,
    // and fall back to `AUTONOMOUS_TOOL_GAP_TIMEOUT` only if the worker stalls.
    let last_cascade_step = post_steps
        .iter()
        .rev()
        .find(|s| s.task_details.is_none() && s.subagent.is_none());
    let reached_terminal_reply = last_cascade_step.is_some_and(|s| {
        s.error.is_some()
            || matches!(
                s.status,
                STEP_STATUS_ERROR | STEP_STATUS_CANCELED | STEP_STATUS_INTERRUPTED
            )
            || s.planner
                .as_ref()
                .is_some_and(|p| !p.has_tool_calls && is_step_terminal(s.status))
    });
    let ready_to_close_terminal = if reached_terminal_reply {
        if state.native_acp_streams_wakeups {
            let seen_at = *state.terminal_reply_seen_at.get_or_insert_with(Instant::now);
            seen_at.elapsed() >= ACP_STREAM_DRAIN_GRACE
                && state
                    .acp_last_activity_at
                    .is_none_or(|t| t.elapsed() >= ACP_STREAM_DRAIN_GRACE)
        } else {
            true
        }
    } else {
        state.terminal_reply_seen_at = None;
        false
    };
    let gap_timed_out = state
        .last_autonomous_progress_at
        .is_some_and(|t| t.elapsed() >= AUTONOMOUS_TOOL_GAP_TIMEOUT);

    if ready_to_close_terminal || gap_timed_out {
        state.autonomous_turn_open = false;
        state.last_autonomous_progress_at = None;
        state.terminal_reply_seen_at = None;
        state.acp_last_activity_at = None;
        if let Some(max_idx) = post_steps.last().map(|s| s.idx) {
            state.synced_step_idx = state.synced_step_idx.max(max_idx);
        }
        if any_live_detached {
            let _ = events.send(DriverEvent::TurnParked);
        } else {
            let _ = events.send(DriverEvent::TurnFinished {
                success: true,
                summary: None,
            });
        }
    }
}

fn classify_agy_tool_kind(name: &str) -> ActivityKind {
    match name.trim() {
        "run_command" | "manage_task" => ActivityKind::Command,
        "edit_file" | "write_file" => ActivityKind::FileChange,
        "read_file" => ActivityKind::FileRead,
        "grep_search" | "find_by_name" => ActivityKind::FileSearch,
        "list_dir" => ActivityKind::FileList,
        "search_web" => ActivityKind::Search,
        other => ActivityKind::from_tool_name(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
        while v >= 0x80 {
            out.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn encode_field_varint(tag: u32, v: u64, out: &mut Vec<u8>) {
        encode_varint((u64::from(tag) << 3) | 0, out);
        encode_varint(v, out);
    }

    fn encode_field_bytes(tag: u32, bytes: &[u8], out: &mut Vec<u8>) {
        encode_varint((u64::from(tag) << 3) | 2, out);
        encode_varint(bytes.len() as u64, out);
        out.extend_from_slice(bytes);
    }

    fn encode_field_str(tag: u32, s: &str, out: &mut Vec<u8>) {
        encode_field_bytes(tag, s.as_bytes(), out);
    }

    #[test]
    fn decodes_background_task_and_autonomous_wakeup_steps() {
        let dir = std::env::temp_dir().join(format!("waku-agy-watch-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db = dir.join("sess-1.db");
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE steps (
                idx INTEGER PRIMARY KEY,
                step_type INTEGER NOT NULL DEFAULT 0,
                status INTEGER NOT NULL DEFAULT 0,
                task_details BLOB,
                step_payload BLOB
            );",
        )
        .unwrap();

        // Step 0: background run_command TaskDetails (RUNNING)
        let mut td = Vec::new();
        encode_field_str(1, "sess-1/task-0", &mut td);
        encode_field_str(4, "Cargo cloud test", &mut td);
        encode_field_str(7, "Cloud build", &mut td);
        let mut step0 = Vec::new();
        encode_field_varint(4, STEP_STATUS_RUNNING as u64, &mut step0);
        encode_field_bytes(148, &td, &mut step0);
        conn.execute(
            "INSERT INTO steps (idx, status, task_details, step_payload) VALUES (0, ?1, ?2, ?3)",
            rusqlite::params![STEP_STATUS_RUNNING, td, step0],
        )
        .unwrap();

        let (events, rx) = crate::driver::test_event_channel();
        let watcher = AntigravityTrajectoryWatcher::start(dir.clone(), "sess-1", events);
        // Pretend foreground turn started before step 0 so step 0 belongs to this session.
        watcher.shared.0.lock().unwrap().birth_step_idx = 0;
        watcher.shared.0.lock().unwrap().synced_step_idx = -1;
        let settlement = watcher.on_foreground_settled(true, false);
        assert!(settlement.has_live_detached_work);
        assert!(settlement.native_failure.is_none());

        let mut saw_running_bg = false;
        while let Ok(ev) = rx.try_recv() {
            if let DriverEvent::BackgroundWork(BackgroundWorkEvent::Upsert(item)) = ev
                && item.key.provider_id == "sess-1/task-0"
                && item.status == BackgroundWorkStatus::Running
            {
                saw_running_bg = true;
            }
        }
        assert!(saw_running_bg, "expected running background work item");

        // Now simulate task completion + <SYSTEM_MESSAGE> task_notification + autonomous PlannerResponse!
        let mut sys_agent = Vec::new();
        encode_field_str(3, "sess-1/task-0", &mut sys_agent);
        encode_field_str(4, "exit code 0", &mut sys_agent);
        let mut sys_msg = Vec::new();
        encode_field_str(3, "task_notification", &mut sys_msg);
        encode_field_bytes(4, &sys_agent, &mut sys_msg);
        let mut step1 = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut step1);
        encode_field_bytes(114, &sys_msg, &mut step1);

        let mut planner = Vec::new();
        encode_field_str(1, "Background build succeeded!", &mut planner);
        encode_field_str(3, "Checking output", &mut planner);
        let mut step2 = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut step2);
        encode_field_bytes(20, &planner, &mut step2);

        conn.execute(
            "UPDATE steps SET status = ?1 WHERE idx = 0",
            rusqlite::params![STEP_STATUS_DONE],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (1, ?1, ?2)",
            rusqlite::params![STEP_STATUS_DONE, step1],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (2, ?1, ?2)",
            rusqlite::params![STEP_STATUS_DONE, step2],
        )
        .unwrap();

        watcher.refresh_now();
        std::thread::sleep(Duration::from_millis(200));

        let mut saw_completed_bg = false;
        let mut saw_turn_started = false;
        let mut saw_text = String::new();
        let mut saw_turn_finished = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                DriverEvent::BackgroundWork(BackgroundWorkEvent::Upsert(item))
                    if item.key.provider_id == "sess-1/task-0"
                        && item.status == BackgroundWorkStatus::Completed =>
                {
                    saw_completed_bg = true;
                }
                DriverEvent::TurnStarted => saw_turn_started = true,
                DriverEvent::TextDelta(t) => saw_text.push_str(&t),
                DriverEvent::TurnFinished { success: true, .. } => saw_turn_finished = true,
                _ => {}
            }
        }
        assert!(saw_completed_bg);
        assert!(saw_turn_started);
        assert_eq!(saw_text, "Background build succeeded!");
        assert!(saw_turn_finished);

        drop(watcher);
        drop(conn);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn autonomous_wakeup_waits_for_final_planner_after_tool_step() {
        let dir =
            std::env::temp_dir().join(format!("waku-agy-watch-gap-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db = dir.join("sess-gap.db");
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE steps (
                idx INTEGER PRIMARY KEY,
                step_type INTEGER NOT NULL DEFAULT 0,
                status INTEGER NOT NULL DEFAULT 0,
                task_details BLOB,
                step_payload BLOB
            );",
        )
        .unwrap();

        // Step 0: background TaskDetails RUNNING
        let mut td = Vec::new();
        encode_field_str(1, "sess-gap/task-0", &mut td);
        encode_field_str(7, "Build HTML", &mut td);
        let mut step0 = Vec::new();
        encode_field_varint(4, STEP_STATUS_RUNNING as u64, &mut step0);
        encode_field_bytes(148, &td, &mut step0);
        conn.execute(
            "INSERT INTO steps (idx, status, task_details, step_payload) VALUES (0, ?1, ?2, ?3)",
            rusqlite::params![STEP_STATUS_RUNNING, td, step0],
        )
        .unwrap();

        let (events, rx) = crate::driver::test_event_channel();
        let watcher = AntigravityTrajectoryWatcher::start(dir.clone(), "sess-gap", events);
        watcher.shared.0.lock().unwrap().birth_step_idx = 0;
        watcher.shared.0.lock().unwrap().synced_step_idx = -1;
        let settlement = watcher.on_foreground_settled(true, false);
        assert!(settlement.has_live_detached_work);
        while rx.try_recv().is_ok() {}

        // Phase 1: background finishes, <SYSTEM_MESSAGE> wakes worker, PlannerResponse calls read_file,
        // read_file completes (DONE), BEFORE final PlannerResponse is written (1s real-world gap!).
        conn.execute(
            "UPDATE steps SET status = ?1 WHERE idx = 0",
            rusqlite::params![STEP_STATUS_DONE],
        )
        .unwrap();

        let mut sys_agent = Vec::new();
        encode_field_str(3, "sess-gap/task-0", &mut sys_agent);
        encode_field_str(4, "done", &mut sys_agent);
        let mut sys_msg = Vec::new();
        encode_field_str(3, "task_notification", &mut sys_msg);
        encode_field_bytes(4, &sys_agent, &mut sys_msg);
        let mut step1 = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut step1);
        encode_field_bytes(114, &sys_msg, &mut step1);

        // Step 2: PlannerResponse with tag 7 (tool_calls) and no final response text
        let mut tc_blob = Vec::new();
        encode_field_str(1, "call-read-1", &mut tc_blob);
        encode_field_str(2, "read_file", &mut tc_blob);
        let mut planner_tc = Vec::new();
        encode_field_bytes(7, &tc_blob, &mut planner_tc);
        let mut step2 = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut step2);
        encode_field_bytes(20, &planner_tc, &mut step2);

        // Step 3: Tool execution step (read_file -> DONE)
        let mut metadata = Vec::new();
        encode_field_bytes(4, &tc_blob, &mut metadata);
        let mut step3 = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut step3);
        encode_field_bytes(5, &metadata, &mut step3);

        for (idx, payload) in [(1_i64, step1), (2, step2), (3, step3)] {
            conn.execute(
                "INSERT INTO steps (idx, status, step_payload) VALUES (?1, ?2, ?3)",
                rusqlite::params![idx, STEP_STATUS_DONE, payload],
            )
            .unwrap();
        }

        watcher.refresh_now();
        std::thread::sleep(Duration::from_millis(200));

        let mut saw_started = false;
        let mut saw_read_activity = false;
        let mut saw_premature_finish = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                DriverEvent::TurnStarted => saw_started = true,
                DriverEvent::Activity {
                    kind: ActivityKind::FileRead,
                    complete: true,
                    ..
                } => saw_read_activity = true,
                DriverEvent::TurnFinished { .. } | DriverEvent::TurnParked => {
                    saw_premature_finish = true;
                }
                _ => {}
            }
        }
        assert!(saw_started, "expected TurnStarted on tool step");
        assert!(saw_read_activity, "expected FileRead activity");
        assert!(
            !saw_premature_finish,
            "must NOT prematurely close autonomous turn right after tool step finishes"
        );

        // Phase 2: 1s later agy writes step 4 (final PlannerResponse with no tool_calls)
        let mut final_planner = Vec::new();
        encode_field_str(1, "Final character analysis ready!", &mut final_planner);
        let mut step4 = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut step4);
        encode_field_bytes(20, &final_planner, &mut step4);
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (4, ?1, ?2)",
            rusqlite::params![STEP_STATUS_DONE, step4],
        )
        .unwrap();

        watcher.refresh_now();
        std::thread::sleep(Duration::from_millis(200));

        let mut final_text = String::new();
        let mut saw_finish = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                DriverEvent::TextDelta(t) => final_text.push_str(&t),
                DriverEvent::TurnFinished { success: true, .. } => saw_finish = true,
                _ => {}
            }
        }
        assert_eq!(final_text, "Final character analysis ready!");
        assert!(saw_finish, "expected TurnFinished after final PlannerResponse");

        drop(watcher);
        drop(conn);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn native_acp_mode_skips_duplicate_text_and_closes_after_drain_grace() {
        let dir = std::env::temp_dir().join(format!(
            "waku-agy-watch-native-acp-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("sess-native.db");
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute(
            "CREATE TABLE steps (idx INTEGER PRIMARY KEY, status INTEGER, task_details BLOB, step_payload BLOB)",
            [],
        )
        .unwrap();

        let (tx, rx) = crate::driver::test_event_channel();
        let watcher = AntigravityTrajectoryWatcher::start_with_mode(
            dir.clone(),
            "sess-native",
            tx,
            true,
        );
        watcher.mark_foreground_start();

        let mut td = Vec::new();
        encode_field_str(1, "sess-native/task-0", &mut td);
        encode_field_str(7, "USB transfer", &mut td);
        conn.execute(
            "INSERT INTO steps (idx, status, task_details, step_payload) VALUES (0, ?1, ?2, ?3)",
            rusqlite::params![STEP_STATUS_RUNNING, td, Vec::<u8>::new()],
        )
        .unwrap();

        let settlement = watcher.on_foreground_settled(true, false);
        assert!(settlement.has_live_detached_work);
        while rx.try_recv().is_ok() {}

        // Background finishes and agy 1.5.x streams chunks over ACP first.
        conn.execute(
            "UPDATE steps SET status = ?1 WHERE idx = 0",
            rusqlite::params![STEP_STATUS_DONE],
        )
        .unwrap();
        watcher.note_acp_autonomous_update(true);
        watcher.note_acp_autonomous_update(true);

        // Simultaneously SQLite receives the final PlannerResponse step.
        let mut final_planner = Vec::new();
        encode_field_str(1, "You can unplug the phone now!", &mut final_planner);
        encode_field_str(3, "Internal thought", &mut final_planner);
        let mut step1 = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut step1);
        encode_field_bytes(20, &final_planner, &mut step1);
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (1, ?1, ?2)",
            rusqlite::params![STEP_STATUS_DONE, step1],
        )
        .unwrap();

        watcher.refresh_now();
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut started_count = 0usize;
        let mut text_deltas = Vec::new();
        let mut reasoning_deltas = Vec::new();
        let mut finished = false;
        while Instant::now() < deadline && !finished {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    DriverEvent::TurnStarted => started_count += 1,
                    DriverEvent::TextDelta(t) => text_deltas.push(t),
                    DriverEvent::ReasoningDelta(t) => reasoning_deltas.push(t),
                    DriverEvent::TurnFinished { success: true, .. } => finished = true,
                    _ => {}
                }
            }
            if !finished {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        assert_eq!(started_count, 1, "TurnStarted must be emitted exactly once");
        assert!(
            text_deltas.is_empty(),
            "watcher must NOT emit duplicate TextDelta when native ACP streams wakeups: {text_deltas:?}"
        );
        assert!(
            reasoning_deltas.is_empty(),
            "watcher must NOT emit duplicate ReasoningDelta when native ACP streams wakeups: {reasoning_deltas:?}"
        );
        assert!(finished, "expected TurnFinished after ACP drain grace");

        drop(watcher);
        drop(conn);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn extract_turn_failure_surfaces_invalid_media_2011_and_claude_image_error() {
        let mut err_details = Vec::new();
        encode_field_str(1, "Agent execution terminated due to error.", &mut err_details);
        encode_field_str(2, "INVALID_ARGUMENT (code 400): Request contains an invalid argument.", &mut err_details);
        encode_field_str(
            10,
            r#"{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"INVALID_MEDIA","domain":"cloudcode-pa.googleapis.com","metadata":{"error_number":"2011"}}"#,
            &mut err_details,
        );
        let decoded = decode_error_details(&err_details);
        let step = DecodedStep {
            idx: 2,
            status: STEP_STATUS_ERROR,
            error: Some(decoded),
            ..Default::default()
        };
        let (msg, is_invalid_media) = extract_turn_failure(&[step], 1).expect("failure");
        assert!(is_invalid_media);
        assert!(msg.contains("INVALID_MEDIA (error 2011)"), "{msg}");

        let mut claude_err = Vec::new();
        encode_field_str(
            2,
            "INVALID_ARGUMENT (code 400): invalid_request_error: Could not process image",
            &mut claude_err,
        );
        let step_claude = DecodedStep {
            idx: 3,
            status: STEP_STATUS_ERROR,
            error: Some(decode_error_details(&claude_err)),
            ..Default::default()
        };
        let (msg_claude, is_invalid_claude) =
            extract_turn_failure(&[step_claude], 1).expect("claude failure");
        assert!(is_invalid_claude);
        assert!(msg_claude.contains("Could not process image"), "{msg_claude}");

        // Real `agy` builds encode `CortexStepErrorMessage.error` under field 24.3
        // with `status = STEP_STATUS_DONE (3)` and the terminal banner at 24.3.1.
        let mut model_err_details = Vec::new();
        encode_field_str(
            1,
            "Agent execution terminated due to error.",
            &mut model_err_details,
        );
        encode_field_str(
            2,
            "failed to construct executor: unknown model key MODEL_PLACEHOLDER_M532: model not found",
            &mut model_err_details,
        );
        let mut step_error_msg = Vec::new();
        encode_field_bytes(3, &model_err_details, &mut step_error_msg);
        encode_field_varint(5, 1, &mut step_error_msg);
        let mut payload = Vec::new();
        encode_field_varint(1, STEP_TYPE_ERROR as u64, &mut payload);
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut payload);
        encode_field_bytes(24, &step_error_msg, &mut payload);
        let decoded_24_3 = decode_step(4, STEP_STATUS_DONE, None, &payload);
        assert!(decoded_24_3.error.is_some(), "24.3 error must decode");

        // A later detached background task step must not shadow the foreground error step.
        let mut detached_bg = DecodedStep {
            idx: 5,
            status: STEP_STATUS_DONE,
            ..Default::default()
        };
        detached_bg.task_details = Some(DecodedTaskDetails {
            id: "bg-1".into(),
            ..Default::default()
        });
        let (msg_model, is_invalid_model) =
            extract_turn_failure(&[decoded_24_3, detached_bg], 3).expect("24.3 model failure");
        assert!(!is_invalid_model);
        assert_eq!(
            msg_model,
            "failed to construct executor: unknown model key MODEL_PLACEHOLDER_M532: model not found"
        );
    }

    #[test]
    fn foreground_non_planner_step_check_distinguishes_tools_from_planner_and_detached_tasks() {
        let dir = std::env::temp_dir().join(format!(
            "waku-agy-watch-stall-probe-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        let db = dir.join("sess-probe.db");
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE steps (
                idx INTEGER PRIMARY KEY,
                step_type INTEGER NOT NULL DEFAULT 0,
                status INTEGER NOT NULL DEFAULT 0,
                task_details BLOB,
                step_payload BLOB
            );",
        )
        .unwrap();

        // Step 0 (prior turn): detached background TaskDetails still RUNNING.
        let mut td = Vec::new();
        encode_field_str(1, "sess-probe/task-0", &mut td);
        let mut step0 = Vec::new();
        encode_field_varint(4, STEP_STATUS_RUNNING as u64, &mut step0);
        encode_field_bytes(148, &td, &mut step0);
        conn.execute(
            "INSERT INTO steps (idx, status, task_details, step_payload) VALUES (0, ?1, ?2, ?3)",
            rusqlite::params![STEP_STATUS_RUNNING, td, step0],
        )
        .unwrap();

        let (events, _rx) = crate::driver::test_event_channel();
        let watcher = AntigravityTrajectoryWatcher::start(dir.clone(), "sess-probe", events);
        watcher.mark_foreground_start(); // foreground_start_idx = 0

        // Step 1 (current turn): PlannerResponse in GENERATING — must NOT veto stall detection.
        let mut planner = Vec::new();
        encode_field_str(1, "partial text", &mut planner);
        let mut step1 = Vec::new();
        encode_field_varint(4, STEP_STATUS_GENERATING as u64, &mut step1);
        encode_field_bytes(20, &planner, &mut step1);
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (1, ?1, ?2)",
            rusqlite::params![STEP_STATUS_GENERATING, step1],
        )
        .unwrap();
        assert!(!watcher.foreground_progress_probe().running_tool_step);
        let fp1 = watcher.foreground_progress_probe().foreground_fingerprint;
        assert!(fp1.is_some());
        assert!(watcher.db_stamp().is_some());

        // Background task update in step 0 must NOT change the foreground fingerprint.
        let mut td_updated = Vec::new();
        encode_field_str(1, "sess-probe/task-0", &mut td_updated);
        encode_field_str(3, "50% done", &mut td_updated);
        let mut step0_updated = Vec::new();
        encode_field_varint(4, STEP_STATUS_RUNNING as u64, &mut step0_updated);
        encode_field_bytes(148, &td_updated, &mut step0_updated);
        conn.execute(
            "UPDATE steps SET task_details = ?1, step_payload = ?2 WHERE idx = 0",
            rusqlite::params![td_updated, step0_updated],
        )
        .unwrap();
        assert_eq!(
            watcher.foreground_progress_probe().foreground_fingerprint,
            fp1,
            "detached background updates must not alter foreground fingerprint"
        );

        // Step 2 (current turn): tool step still GENERATING must NOT veto cancellation.
        let mut step2_gen = Vec::new();
        encode_field_varint(4, STEP_STATUS_GENERATING as u64, &mut step2_gen);
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (2, ?1, ?2)",
            rusqlite::params![STEP_STATUS_GENERATING, step2_gen],
        )
        .unwrap();
        let probe_gen = watcher.foreground_progress_probe();
        assert!(!probe_gen.running_tool_step);
        assert_ne!(probe_gen.foreground_fingerprint, fp1);

        // Step 2 transitions to RUNNING — MUST veto cancellation.
        let mut step2_run = Vec::new();
        encode_field_varint(4, STEP_STATUS_RUNNING as u64, &mut step2_run);
        conn.execute(
            "UPDATE steps SET status = ?1, step_payload = ?2 WHERE idx = 2",
            rusqlite::params![STEP_STATUS_RUNNING, step2_run],
        )
        .unwrap();
        assert!(watcher.foreground_progress_probe().running_tool_step);

        // Once step 2 completes, veto clears.
        let mut step2_done = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut step2_done);
        conn.execute(
            "UPDATE steps SET status = ?1, step_payload = ?2 WHERE idx = 2",
            rusqlite::params![STEP_STATUS_DONE, step2_done],
        )
        .unwrap();
        assert!(!watcher.foreground_progress_probe().running_tool_step);

        // Oversized (>4 MB) foreground planner row (step_type = 15) must NOT veto
        // the watchdog even while RUNNING, while oversized tool rows preserve status transitions.
        let huge_payload = vec![0u8; MAX_STEP_PAYLOAD_BYTES + 16];
        conn.execute(
            "INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, ?1, ?2, ?3)",
            rusqlite::params![STEP_TYPE_PLANNER_RESPONSE, STEP_STATUS_RUNNING, huge_payload],
        )
        .unwrap();
        assert!(
            !watcher.foreground_progress_probe().running_tool_step,
            "oversized planner row must not veto stall watchdog"
        );
        conn.execute(
            "UPDATE steps SET step_type = 0 WHERE idx = 3",
            [],
        )
        .unwrap();
        let probe_huge_run = watcher.foreground_progress_probe();
        assert!(probe_huge_run.running_tool_step);
        conn.execute(
            "UPDATE steps SET status = ?1 WHERE idx = 3",
            rusqlite::params![STEP_STATUS_DONE],
        )
        .unwrap();
        let probe_huge_done = watcher.foreground_progress_probe();
        assert!(!probe_huge_done.running_tool_step);
        assert_ne!(
            probe_huge_done.foreground_fingerprint,
            probe_huge_run.foreground_fingerprint
        );

        drop(watcher);
        drop(conn);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn inspect_foreground_attempt_detects_user_input_output_and_keeps_foreground_active() {
        let dir = std::env::temp_dir().join(format!(
            "waku-agy-watch-retry-inspect-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        let db = dir.join("sess-inspect.db");
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE steps (
                idx INTEGER PRIMARY KEY,
                step_type INTEGER NOT NULL DEFAULT 0,
                status INTEGER NOT NULL DEFAULT 0,
                task_details BLOB,
                step_payload BLOB
            );",
        )
        .unwrap();

        // Prior turn steps (0, 1) before foreground_start_idx must be ignored.
        let mut old_user = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut old_user);
        encode_field_bytes(19, b"prior prompt", &mut old_user);
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (0, ?1, ?2)",
            rusqlite::params![STEP_STATUS_DONE, old_user],
        )
        .unwrap();
        let mut old_planner = Vec::new();
        encode_field_str(1, "prior answer", &mut old_planner);
        let mut old_step1 = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut old_step1);
        encode_field_bytes(20, &old_planner, &mut old_step1);
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (1, ?1, ?2)",
            rusqlite::params![STEP_STATUS_DONE, old_step1],
        )
        .unwrap();
        assert!(decode_step(0, STEP_STATUS_DONE, None, &old_user).has_user_input);
        assert!(!decode_step(1, STEP_STATUS_DONE, None, &old_step1).has_user_input);

        let (events, rx) = crate::driver::test_event_channel();
        let watcher = AntigravityTrajectoryWatcher::start(dir.clone(), "sess-inspect", events);
        watcher.mark_foreground_start(); // foreground_start_idx = 1

        let insp0 = watcher.inspect_foreground_attempt();
        assert!(insp0.db_readable);
        assert!(!insp0.has_user_input_step);
        assert!(!insp0.has_tool_or_planner_output);

        // Step 2: persisted UserInput (tag 19) with no planner or tool output yet.
        let mut user_step = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut user_step);
        encode_field_bytes(19, b"hello", &mut user_step);
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (2, ?1, ?2)",
            rusqlite::params![STEP_STATUS_DONE, user_step],
        )
        .unwrap();

        let insp1 = watcher.inspect_foreground_attempt();
        assert!(insp1.db_readable);
        assert!(insp1.has_user_input_step);
        assert!(!insp1.has_tool_or_planner_output);
        assert!(!insp1.has_live_detached_work);
        assert!(insp1.native_failure.is_none());

        // Watcher must retain foreground ownership so autonomous wakeups cannot fire during retry backoff.
        watcher.note_acp_autonomous_update(true);
        assert!(
            rx.try_recv().is_err(),
            "inspect_foreground_attempt must keep foreground_active=true"
        );

        // Step 3: PlannerResponse with visible text -> must report has_tool_or_planner_output.
        let mut planner = Vec::new();
        encode_field_str(1, "already answered", &mut planner);
        let mut step3 = Vec::new();
        encode_field_varint(4, STEP_STATUS_DONE as u64, &mut step3);
        encode_field_bytes(20, &planner, &mut step3);
        conn.execute(
            "INSERT INTO steps (idx, status, step_payload) VALUES (3, ?1, ?2)",
            rusqlite::params![STEP_STATUS_DONE, step3],
        )
        .unwrap();

        let insp2 = watcher.inspect_foreground_attempt();
        assert!(insp2.db_readable);
        assert!(insp2.has_user_input_step);
        assert!(insp2.has_tool_or_planner_output);
        assert!(!insp2.has_unfinished_or_cancelled_tool_step);

        drop(watcher);
        drop(conn);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn inspect_foreground_attempt_distinguishes_settled_vs_unfinished_tool_steps() {
        let dir = std::env::temp_dir().join(format!(
            "waku-agy-tool-settle-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        let db = dir.join("sess-tool-settle.db");
        let conn = Connection::open(&db).unwrap();
        conn.execute(
            "CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER, status INTEGER, task_details BLOB, step_payload BLOB)",
            [],
        )
        .unwrap();

        let (events, _rx) = crate::driver::test_event_channel();
        let watcher = AntigravityTrajectoryWatcher::start(dir.clone(), "sess-tool-settle", events);
        watcher.mark_foreground_start();

        // Completed, compacted/cleared, and errored tool steps plus a cancelled planner step
        // must all be treated as settled (safe for mid-turn continuation).
        conn.execute(
            "INSERT INTO steps (idx, step_type, status, step_payload) VALUES (1, ?1, ?2, X'')",
            rusqlite::params![STEP_TYPE_GENERIC_TOOL, STEP_STATUS_DONE],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, step_type, status, step_payload) VALUES (2, ?1, ?2, X'')",
            rusqlite::params![STEP_TYPE_GENERIC_TOOL, STEP_STATUS_CLEARED],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, ?1, ?2, X'')",
            rusqlite::params![STEP_TYPE_GENERIC_TOOL, STEP_STATUS_ERROR],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, ?1, ?2, X'')",
            rusqlite::params![STEP_TYPE_PLANNER_RESPONSE, STEP_STATUS_CANCELED],
        )
        .unwrap();

        let insp_settled = watcher.inspect_foreground_attempt();
        assert!(insp_settled.db_readable);
        assert!(insp_settled.db_exists);
        assert!(insp_settled.has_tool_or_planner_output);
        assert!(
            !insp_settled.has_unfinished_or_cancelled_tool_step,
            "completed/cleared/errored tools and cancelled planner must not block continuation"
        );

        // A cancelled tool step carrying step-level error details (field 31) must STILL block.
        let mut err_blob = Vec::new();
        encode_field_str(2, "context canceled", &mut err_blob);
        let mut cancelled_with_err = Vec::new();
        encode_field_varint(4, STEP_STATUS_CANCELED as u64, &mut cancelled_with_err);
        encode_field_bytes(31, &err_blob, &mut cancelled_with_err);
        conn.execute(
            "INSERT INTO steps (idx, step_type, status, step_payload) VALUES (5, ?1, ?2, ?3)",
            rusqlite::params![STEP_TYPE_GENERIC_TOOL, STEP_STATUS_CANCELED, cancelled_with_err],
        )
        .unwrap();
        let insp_cancelled = watcher.inspect_foreground_attempt();
        assert!(insp_cancelled.has_unfinished_or_cancelled_tool_step);

        // An unrecognized non-132 foreground step with empty payload and CANCELED status must also block.
        conn.execute(
            "UPDATE steps SET step_type = 42, status = ?1, step_payload = X'' WHERE idx = 5",
            rusqlite::params![STEP_STATUS_CANCELED],
        )
        .unwrap();
        let insp_unknown_tool = watcher.inspect_foreground_attempt();
        assert!(insp_unknown_tool.has_unfinished_or_cancelled_tool_step);

        // Replacing step 5 with a running tool step must also block continuation.
        conn.execute(
            "UPDATE steps SET step_type = ?1, status = ?2 WHERE idx = 5",
            rusqlite::params![STEP_TYPE_GENERIC_TOOL, STEP_STATUS_RUNNING],
        )
        .unwrap();
        let insp_running = watcher.inspect_foreground_attempt();
        assert!(insp_running.has_unfinished_or_cancelled_tool_step);

        drop(watcher);
        drop(conn);
        let _ = fs::remove_dir_all(dir);

        // Missing DB file must report db_readable=true, db_exists=false.
        let missing_dir = std::env::temp_dir().join(format!(
            "waku-agy-missing-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&missing_dir).unwrap();
        let (events2, _rx2) = crate::driver::test_event_channel();
        let watcher2 = AntigravityTrajectoryWatcher::start(missing_dir.clone(), "no-db-yet", events2);
        let insp_missing = watcher2.inspect_foreground_attempt();
        assert!(insp_missing.db_readable);
        assert!(!insp_missing.db_exists);
        drop(watcher2);
        let _ = fs::remove_dir_all(missing_dir);
    }
}

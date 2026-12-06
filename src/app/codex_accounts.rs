use super::*;

#[derive(Clone, Copy, Default)]
pub(super) enum CodexAccountState {
    #[default]
    Unknown,
    Checking,
    Missing,
    Ready,
    SigningIn,
}

impl Waku {
    fn request_codex_account(&mut self, sign_in_for: Option<Uuid>, cx: &mut Context<Self>) {
        self.codex_account_state = if sign_in_for.is_some() {
            self.show_toast(tr!("codex_account.finish_in_browser"));
            CodexAccountState::SigningIn
        } else {
            CodexAccountState::Checking
        };
        let client = self.daemon.client();
        cx.spawn(async move |waku, cx| {
            let command = if sign_in_for.is_some() {
                waku_client::Command::SignInSecondaryCodexAccount
            } else {
                waku_client::Command::CodexAccountStatus
            };
            let result = cx
                .background_executor()
                .spawn(async move { client.request(Uuid::nil(), Uuid::nil(), command) })
                .await;
            let _ = waku.update(cx, |waku, cx| {
                match result {
                    Ok(waku_client::ResponsePayload::CodexAccountStatus { secondary_ready }) => {
                        waku.codex_account_state = if secondary_ready {
                            CodexAccountState::Ready
                        } else {
                            CodexAccountState::Missing
                        };
                        if let Some(session_id) = sign_in_for.filter(|_| secondary_ready) {
                            waku.select_codex_account(session_id, true, cx);
                        }
                    }
                    result => {
                        waku.codex_account_state = CodexAccountState::Missing;
                        if sign_in_for.is_some() {
                            let error = match result {
                                Err(error) => error.to_string(),
                                _ => tr!("codex_account.invalid_response").to_string(),
                            };
                            waku.show_toast(tr!("codex_account.sign_in_failed", error = error));
                        }
                    }
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn select_codex_account(&mut self, session_id: Uuid, secondary: bool, cx: &mut Context<Self>) {
        let Some(session) = self
            .state
            .sessions
            .iter()
            .find(|session| session.id == session_id)
        else {
            return;
        };
        if session.provider != ProviderKind::Codex
            || !session.detail_loaded
            || session.codex_secondary_account.unwrap_or_default() == secondary
            || (secondary && !matches!(self.codex_account_state, CodexAccountState::Ready))
        {
            return;
        }
        if self.submission_preparations.contains(&session_id)
            || self.goal_runtime_starts.contains(&session_id)
            || self.response_fork_preparations.contains_key(&session_id)
            || (session.is_busy() && !self.runtimes.contains_key(&session_id))
        {
            self.show_toast(tr!("codex_account.try_after_preparation"));
            return;
        }

        let idle = self.runtime_can_close(session_id);
        if let Some(session) = self.state.session_mut(session_id) {
            session.codex_secondary_account = Some(secondary);
            session.updated_at = unix_time();
        }
        if idle {
            self.reset_session_runtime(session_id);
        } else if let Some(runtime) = self.runtimes.get_mut(&session_id) {
            runtime.restart_for_codex_account = true;
            self.show_toast(tr!("codex_account.switch_when_idle"));
        }
        self.save();
        cx.notify();
    }

    pub(super) fn render_codex_account_control(
        &self,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !cfg!(unix) {
            return None;
        }
        let session = self.selected_session()?;
        if session.provider != ProviderKind::Codex {
            return None;
        }
        let session_id = session.id;
        let secondary = session.codex_secondary_account.unwrap_or_default();
        let local = !self.daemon.is_remote();
        let label = if secondary {
            tr!("codex_account.secondary")
        } else {
            tr!("codex_account.primary")
        };
        let weak = cx.entity().downgrade();
        let observer = weak.clone();
        let handle = self.menu_handle_with("codex-account", cx, move |open, _, cx| {
            if open {
                let _ = observer.update(cx, |waku, cx| {
                    if matches!(waku.codex_account_state, CodexAccountState::Unknown) {
                        waku.request_codex_account(None, cx);
                    }
                });
            }
        });
        Some(dropdown_menu(
            MenuChip::new("codex-account")
                .label(label)
                .selected(handle.is_open()),
            "codex-account-menu",
            &handle,
            MenuAlign::AboveLeft,
            move |cx| {
                let Some(waku) = weak.upgrade() else {
                    return Vec::new();
                };
                let state = waku.read(cx).codex_account_state;
                let pick = |secondary| {
                    let weak = weak.clone();
                    let label = if secondary {
                        tr!("codex_account.secondary")
                    } else {
                        tr!("codex_account.primary")
                    };
                    MenuItem::new(label, move |_, cx| {
                        let _ = weak.update(cx, |waku, cx| {
                            waku.select_codex_account(session_id, secondary, cx);
                        });
                    })
                };
                let mut items = vec![pick(false).selected(!secondary)];
                match state {
                    CodexAccountState::Ready => items.push(pick(true).selected(secondary)),
                    CodexAccountState::Missing if local => {
                        let weak = weak.clone();
                        items.push(MenuItem::new(
                            tr!("codex_account.add_secondary"),
                            move |_, cx| {
                                let _ = weak.update(cx, |waku, cx| {
                                    if matches!(
                                        waku.codex_account_state,
                                        CodexAccountState::Missing
                                    ) {
                                        waku.request_codex_account(Some(session_id), cx);
                                    }
                                });
                            },
                        ));
                    }
                    CodexAccountState::Missing => {}
                    CodexAccountState::SigningIn => items.push(
                        MenuItem::new(tr!("codex_account.finish_in_browser"), |_, _| {})
                            .disabled(true),
                    ),
                    CodexAccountState::Unknown | CodexAccountState::Checking => items.push(
                        MenuItem::new(tr!("codex_account.checking"), |_, _| {}).disabled(true),
                    ),
                }
                items
            },
        ))
    }
}

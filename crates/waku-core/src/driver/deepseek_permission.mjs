export const inject = ['permissionPresets']

export function apply(ctx) {
  const preset = process.env.WAKU_DSH_PERMISSION_PRESET
  if (preset !== 'workspace-write' && preset !== 'danger-full-access') {
    throw new Error('Waku did not supply a valid DSH permission preset')
  }

  // ACP exposes model options only. The agent creation hook runs after DSH
  // restores permission events and before ACP accepts the first prompt.
  ctx.on('agent/created', ({ agent }) => {
    if (agent.session.header.origin !== 'subagent') {
      ctx.permissionPresets.set(agent.session, preset)
    }
  })
}

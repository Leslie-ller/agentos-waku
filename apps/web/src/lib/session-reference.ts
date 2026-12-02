import type { AgentSession } from '@waku/client'

export function formatSessionReferenceMarkdown(title: string, sessionId: string): string {
  const safeTitle = title
    .replaceAll('[', '(')
    .replaceAll(']', ')')
    .replaceAll('\r', ' ')
    .replaceAll('\n', ' ')
    .trim()
  const label = safeTitle || 'Session'
  return `[${label}](agentos://session/${sessionId})`
}

export function insertSessionReference(
  content: string,
  cursor: number,
  reference: string,
): { text: string; cursor: number } {
  const clamped = Math.max(0, Math.min(cursor, content.length))
  const before = content.slice(0, clamped)
  const after = content.slice(clamped)
  const needsLeadingSpace = before.length > 0 && !/\s$/.test(before)
  const needsTrailingSpace = after.length === 0 || !/^\s/.test(after)
  const insertion = `${needsLeadingSpace ? ' ' : ''}${reference}${needsTrailingSpace ? ' ' : ''}`
  return {
    text: `${before}${insertion}${after}`,
    cursor: clamped + insertion.length,
  }
}

export function providerNativeSessionId(session: AgentSession): string | null {
  const cursor = session.provider_cursor
  if (!cursor) return null
  const raw = 'threadId' in cursor ? cursor.threadId : cursor.sessionId
  const trimmed = raw.trim()
  return trimmed.length > 0 ? trimmed : null
}

function fallbackCopyText(text: string): boolean {
  if (typeof document === 'undefined' || !document.body) return false
  const textarea = document.createElement('textarea')
  textarea.value = text
  textarea.setAttribute('readonly', '')
  textarea.style.position = 'fixed'
  textarea.style.top = '0'
  textarea.style.left = '-9999px'
  document.body.appendChild(textarea)
  const selection = document.getSelection()
  const previousRange = selection && selection.rangeCount > 0 ? selection.getRangeAt(0) : null
  textarea.select()
  textarea.setSelectionRange(0, text.length)
  let copied = false
  try {
    copied = document.execCommand('copy')
  } catch {
    copied = false
  } finally {
    textarea.remove()
    if (selection && previousRange) {
      selection.removeAllRanges()
      selection.addRange(previousRange)
    }
  }
  return copied
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text)
      return true
    } catch {
      return fallbackCopyText(text)
    }
  }
  return fallbackCopyText(text)
}

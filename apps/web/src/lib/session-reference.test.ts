import { describe, expect, test } from 'bun:test'
import type { AgentSession } from '@waku/client'
import {
  formatSessionReferenceMarkdown,
  insertSessionReference,
  providerNativeSessionId,
} from './session-reference'

describe('session-reference helpers', () => {
  test('formats markdown session references and escapes brackets and newlines', () => {
    expect(
      formatSessionReferenceMarkdown('  [Fix] bug\r\nnow  ', '123e4567-e89b-12d3-a456-426614174000'),
    ).toBe('[(Fix) bug  now](agentos://session/123e4567-e89b-12d3-a456-426614174000)')

    expect(
      formatSessionReferenceMarkdown('   ', '123e4567-e89b-12d3-a456-426614174000'),
    ).toBe('[Session](agentos://session/123e4567-e89b-12d3-a456-426614174000)')
  })

  test('inserts references with smart surrounding whitespace and preserves both sides', () => {
    const link = '[Task](agentos://session/123e4567-e89b-12d3-a456-426614174000)'

    expect(insertSessionReference('', 0, link)).toEqual({
      text: `${link} `,
      cursor: link.length + 1,
    })

    expect(insertSessionReference('看看', 2, link)).toEqual({
      text: `看看 ${link} `,
      cursor: `看看 ${link} `.length,
    })

    expect(insertSessionReference('看看 ', 3, link)).toEqual({
      text: `看看 ${link} `,
      cursor: `看看 ${link} `.length,
    })

    expect(insertSessionReference('hello world', 5, link)).toEqual({
      text: `hello ${link} world`,
      cursor: `hello ${link}`.length,
    })

    expect(insertSessionReference('hello world', 6, link)).toEqual({
      text: `hello ${link} world`,
      cursor: `hello ${link} `.length,
    })

    const emoji = 'a🎉b'
    const afterEmoji = 'a🎉'.length
    expect(insertSessionReference(emoji, afterEmoji, link)).toEqual({
      text: `a🎉 ${link} b`,
      cursor: `a🎉 ${link} `.length,
    })
  })

  test('derives provider native thread or session ID from provider_cursor', () => {
    const base = {
      id: '123e4567-e89b-12d3-a456-426614174000',
      provider_cursor: null,
    } as unknown as AgentSession

    expect(providerNativeSessionId(base)).toBeNull()
    expect(
      providerNativeSessionId({
        ...base,
        provider_cursor: { provider: 'codex', threadId: ' 019cfd7a-thread ' },
      }),
    ).toBe('019cfd7a-thread')
    expect(
      providerNativeSessionId({
        ...base,
        provider_cursor: { provider: 'antigravity', sessionId: 'agy-123' },
      }),
    ).toBe('agy-123')
    expect(
      providerNativeSessionId({
        ...base,
        provider_cursor: { provider: 'claude', sessionId: '   ', resumeAt: null },
      }),
    ).toBeNull()
  })
})

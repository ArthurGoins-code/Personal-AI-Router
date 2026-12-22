// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, expect, it, vi } from 'vitest'
import type { LlamaCppMetricsUpdate } from '@/shared/types/metrics'
import { useLlamaCppMetricsStore } from '@/ui/stores/llamacpp-metrics.store'

afterEach(() => {
    useLlamaCppMetricsStore.getState().cleanup()
    useLlamaCppMetricsStore.getState().clearAll()
    vi.unstubAllGlobals()
    vi.useRealTimers()
})

function deliverUpdate(update: LlamaCppMetricsUpdate): void {
    let deliver: ((metrics: LlamaCppMetricsUpdate) => void) | undefined
    const onUpdate = vi.fn<Window['pairApi']['llamacppMetrics']['onUpdate']>(handler => {
        deliver = handler
        return () => {
            deliver = undefined
        }
    })
    vi.stubGlobal('window', { pairApi: { llamacppMetrics: { onUpdate } } })
    useLlamaCppMetricsStore.getState().initialize()
    if (!deliver) throw new Error('llamacpp metrics subscription was not installed')
    deliver(update)
}

it('keeps the same model id on different nodes as independent series', () => {
    // The same model runs on three nodes under different folder names; the
    // store must key by node first and never merge nodes by model id.
    const id = 'ggml-org/gemma-3-1b-it-GGUF:Q4_K_M'
    const now = new Date().toISOString()
    deliverUpdate({
        hostUuid: 'node-a',
        sampledAt: now,
        supported: true,
        models: [{ id, tokensPerSecond: 42 }]
    })
    deliverUpdate({
        hostUuid: 'node-b',
        sampledAt: now,
        supported: true,
        models: [{ id, tokensPerSecond: 17 }]
    })

    expect(useLlamaCppMetricsStore.getState().speedFor('node-a', id)).toBe(42)
    expect(useLlamaCppMetricsStore.getState().speedFor('node-b', id)).toBe(17)
    expect(useLlamaCppMetricsStore.getState().speedFor('node-c', id)).toBeUndefined()
})

it('drops a node when metrics become unsupported', () => {
    const id = 'org/model:Q4_K_M'
    const now = new Date().toISOString()
    deliverUpdate({
        hostUuid: 'node-a',
        sampledAt: now,
        supported: true,
        models: [{ id, tokensPerSecond: 42 }]
    })
    expect(useLlamaCppMetricsStore.getState().speedFor('node-a', id)).toBe(42)

    deliverUpdate({ hostUuid: 'node-a', sampledAt: now, supported: false, models: [] })
    expect(useLlamaCppMetricsStore.getState().speedFor('node-a', id)).toBeUndefined()
})

it('retains the last measured speed when updates are delayed', () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-01-01T00:00:00Z'))
    const id = 'org/model:Q4_K_M'
    deliverUpdate({
        hostUuid: 'node-a',
        sampledAt: '2026-01-01T00:00:00Z',
        supported: true,
        models: [{ id, tokensPerSecond: 42 }]
    })
    expect(useLlamaCppMetricsStore.getState().speedFor('node-a', id)).toBe(42)

    vi.setSystemTime(new Date('2026-01-01T00:00:11Z'))
    expect(useLlamaCppMetricsStore.getState().speedFor('node-a', id)).toBe(42)
})

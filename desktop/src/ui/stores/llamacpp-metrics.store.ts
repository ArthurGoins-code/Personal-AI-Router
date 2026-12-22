// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { create } from 'zustand'
import type { LlamaCppMetricsUpdate } from '@/shared/types/metrics'

interface NodeLlamaSpeeds {
    byModelId: Map<string, number>
}

interface LlamaCppMetricsStore {
    /** Latest speeds per node, keyed by host UUID then router-reported model id. */
    byNode: Map<string, NodeLlamaSpeeds>
    generation: number
    initialize: () => void
    clearAll: () => void
    cleanup: () => void
    /** Average measured tok/s for one model, or undefined when unknown. */
    speedFor: (nodeId: string, modelId: string) => number | undefined
    // (speedFor is retained for tests and non-reactive reads; components
    // subscribe to byNode directly so a new sample re-renders the row.)
}

let unsubs: Array<() => void> = []

export const useLlamaCppMetricsStore = create<LlamaCppMetricsStore>((set, get) => ({
    byNode: new Map(),
    generation: 0,

    clearAll: () => {
        set({ byNode: new Map(), generation: get().generation + 1 })
    },

    initialize: () => {
        if (!window.pairApi) return
        unsubs.push(
            window.pairApi.llamacppMetrics.onUpdate((update: LlamaCppMetricsUpdate) => {
                const map = new Map(get().byNode)
                if (!update.supported) {
                    map.delete(update.hostUuid)
                } else {
                    const byModelId = new Map<string, number>()
                    for (const model of update.models) {
                        if (model.tokensPerSecond !== undefined) {
                            byModelId.set(model.id, model.tokensPerSecond)
                        }
                    }
                    map.set(update.hostUuid, { byModelId })
                }
                set({ byNode: map, generation: get().generation + 1 })
            })
        )
    },

    cleanup: () => {
        unsubs.forEach(u => u())
        unsubs = []
    },

    speedFor: (nodeId, modelId) => {
        const entry = get().byNode.get(nodeId)
        return entry?.byModelId.get(modelId)
    }
}))

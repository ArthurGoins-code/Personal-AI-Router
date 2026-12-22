// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export interface GpuMetricValue {
    id: string // GPU ID from topology
    value: number
}

export interface GpuPowerMetricValue extends GpuMetricValue {
    maxValue?: number // maximum supported power limit in watts
}

export interface NodeItemMetricsEntry {
    timestamp: number // milliseconds since epoch
    cpuUtilization: number // percentage
    memoryUsage: number // percentage
    gpuUtilization: GpuMetricValue[] // percentage per GPU
    gpuVramUsage: GpuMetricValue[] // percentage per GPU
    gpuTemperature?: GpuMetricValue[] // degrees Celsius per GPU, absent when unsupported
    gpuPower?: GpuPowerMetricValue[] // watts per GPU, absent when unsupported
}

export interface NodeItemMetrics {
    id: string
    current: NodeItemMetricsEntry
    historical: NodeItemMetricsEntry[]
}

/**
 * One llama.cpp model's average generation speed. `id` is the
 * router-reported model id for that node, byte-for-byte — never a folder
 * name or file path — so a renamed model folder cannot disturb another
 * node's series. `tokensPerSecond` is absent until a measurement exists.
 */
export interface LlamaCppModelSpeed {
    id: string
    tokensPerSecond?: number
}

/**
 * A node's llama.cpp generation-speed observation, pushed from the broker
 * as `engine:llamacpp-metrics`. Display-only: the desktop renders the
 * backend-computed value and never derives routing or scheduling from it.
 */
export interface LlamaCppMetricsUpdate {
    /** Node (HostUUID) the speeds belong to. */
    hostUuid: string
    /** Engine-manager scrape time, RFC 3339. */
    sampledAt: string
    /** False when the engine was started without --metrics (or is stopped). */
    supported: boolean
    models: LlamaCppModelSpeed[]
}

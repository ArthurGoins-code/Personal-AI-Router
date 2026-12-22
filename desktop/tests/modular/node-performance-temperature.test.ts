// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, expect, it, vi } from 'vitest'
import type { NodeItem } from '@/shared/types/nodes'
import type { NodeMetricsHistory } from '@/ui/stores/metrics.store'
import NodePerformance from '@/ui/components/NodeList/NodePerformance'
import SvgLineChart from '@/ui/components/SvgLineChart'

const metrics = vi.hoisted(() => ({ nodeMetrics: new Map<string, NodeMetricsHistory>() }))
vi.mock('@/ui/stores/metrics.store', () => ({
    useMetricsStore: (selector: (state: typeof metrics) => NodeMetricsHistory | undefined) =>
        selector(metrics)
}))

afterEach(() => metrics.nodeMetrics.clear())

it('scales 85°C and hotter to the chart top without changing percentage scales', () => {
    const html = renderToStaticMarkup(
        createElement(SvgLineChart, {
            datasets: [
                {
                    key: 'temperature',
                    label: 'Temperature',
                    color: '#EA4335',
                    yAxisMax: 85,
                    alignRight: true,
                    data: [
                        { timestamp: 1, value: 85 },
                        { timestamp: 2, value: 100 }
                    ]
                },
                {
                    key: 'usage',
                    label: 'Usage',
                    color: '#0074df',
                    data: [{ timestamp: 2, value: 85 }]
                }
            ],
            maxDataPoints: 3
        })
    )

    expect(html).toContain('d="M 150 4 C')
    expect(html).toContain('296 4" fill="none" stroke="#EA4335"')
    expect(html).toContain('d="M 4 32.80000000000001" fill="none" stroke="#0074df"')
})

it('shows actual temperatures beside the correct GPUs and hides unavailable readings', () => {
    const node: NodeItem = {
        id: 'node',
        name: 'Node',
        status: 'active',
        ipAddress: '127.0.0.1',
        port: 1,
        allIpAddresses: [],
        os: 'Linux',
        topology: {
            cpu: { model: 'CPU', cores: 4, threads: 8 },
            gpus: [
                { id: 'node:gpu:0', name: 'GPU A', vramTotal: 1024 },
                { id: 'node:gpu:1', name: 'GPU B', vramTotal: 1024 },
                { id: 'node:gpu:2', name: 'GPU C', vramTotal: 1024 }
            ],
            ram: 2048,
            storage: []
        }
    }
    metrics.nodeMetrics.set('node', {
        gpuUtilization: [],
        gpuVramUsage: [],
        gpuTemperature: [
            { id: 'node:gpu:0', data: [{ timestamp: 1, value: 91 }] },
            { id: 'node:gpu:2', data: [{ timestamp: 1, value: 0 }] }
        ],
        gpuPower: [
            { id: 'node:gpu:0', data: [{ timestamp: 1, value: 150 }], maxValue: 300 },
            { id: 'node:gpu:1', data: [{ timestamp: 1, value: 100 }], maxValue: 100 },
            { id: 'node:gpu:2', data: [{ timestamp: 1, value: 12.5 }] }
        ],
        cpuUtilization: [],
        memoryUsage: []
    })

    const html = renderToStaticMarkup(createElement(NodePerformance, { node }))
    const text = html.replace(/<[^>]*>/g, '')
    expect(text).toMatch(/GPU A[\s\S]*?Temperature[\s\S]*?91°C[\s\S]*?GPU B/)
    expect(text).toMatch(/GPU B(?:(?!Temperature).)*GPU C/)
    expect(text).toMatch(/GPU C[\s\S]*?Temperature[\s\S]*?0°C/)
    expect(text).not.toContain('85°C scale')
    expect(text).toMatch(/GPU A[\s\S]*?Power150 W[\s\S]*?GPU B/)
    expect(text).toMatch(/GPU B[\s\S]*?Power100 W[\s\S]*?GPU C/)
    expect(text).toMatch(/GPU C[\s\S]*?Power12.5 W/)
    expect(html).toContain('d="M 296 100" fill="none" stroke="#16a6b6"')
    expect(html).toContain('d="M 296 4" fill="none" stroke="#a2c94a"')
    expect(html).not.toContain('stroke="#db72bd"')
})

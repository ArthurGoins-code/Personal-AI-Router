// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"log/slog"
	"sync"
	"time"

	"nvpair-shared/noderec"
)

// llamaMetricsStaleAfter bounds how long a cached llama.cpp generation-speed
// sample stays in the broker's cache when fetches stop answering.
const llamaMetricsStaleAfter = 10 * time.Second

// llamaMetricsCache holds the latest generation-speed sample per node. It is
// display-only: unlike the telemetry cache it is never fanned out to the
// scheduler, and it lives apart from the discovery store so a frequent
// value never churns discovery:node-updated.
type llamaMetricsCache struct {
	mu     sync.RWMutex
	byHost map[string]noderec.LlamaMetricsEvent
}

func newLlamaMetricsCache() *llamaMetricsCache {
	return &llamaMetricsCache{byHost: make(map[string]noderec.LlamaMetricsEvent)}
}

// upsert stores a fresh sample, dropping entries that have gone stale.
func (c *llamaMetricsCache) upsert(event noderec.LlamaMetricsEvent) {
	c.mu.Lock()
	defer c.mu.Unlock()
	cutoff := time.Now().Add(-llamaMetricsStaleAfter)
	for host, cached := range c.byHost {
		if cached.SampledAt.Before(cutoff) {
			delete(c.byHost, host)
		}
	}
	c.byHost[event.HostUUID] = event
}

func (c *llamaMetricsCache) remove(hostUUID string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.byHost, hostUUID)
}

// pushLlamaMetrics caches a scanner's generation-speed sample and relays it
// to the subscribed client as engine:llamacpp-metrics. The desktop displays
// the value; nothing here feeds routing or scheduling.
func (b *Broker) pushLlamaMetrics(event noderec.LlamaMetricsEvent) {
	if event.HostUUID == "" {
		return
	}
	b.llamaMetrics.upsert(event)
	b.subMu.Lock()
	defer b.subMu.Unlock()
	if !b.subscribed {
		return
	}
	if err := b.codec.Notify("engine:llamacpp-metrics", event); err != nil {
		slog.Warn("forward llama metrics failed", "host_uuid", event.HostUUID, "err", err)
	}
}

func (b *Broker) removeLlamaMetrics(hostUUID string) {
	if b.llamaMetrics != nil {
		b.llamaMetrics.remove(hostUUID)
	}
}

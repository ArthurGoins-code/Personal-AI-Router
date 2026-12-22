// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"crypto/x509"
	"encoding/json"
	"io"
	"log/slog"
	"maps"
	"net"
	"net/http"
	"slices"
	"strconv"
	"sync"
	"time"

	"nvpair-shared/httpcon"
	"nvpair-shared/noderec"
)

// llamaMetricsInterval is the cadence of the llama.cpp generation-speed
// fetch. Keep it close to the engine-manager cadence so active speeds appear promptly.
const llamaMetricsInterval = time.Second

// llamaMetricsConcurrency caps how many /v1/llamacpp-metrics fetches a
// single sweep runs at once.
const llamaMetricsConcurrency = 16

// refreshLlamaMetricsLoop fetches each known node's llama.cpp generation
// speeds from its engine-manager and emits discovery:llama-metrics. The
// loop is independent of the model sweep so a slow inventory refresh never
// delays speeds and vice versa.
func (d *daemon) refreshLlamaMetricsLoop(ctx context.Context) {
	ticker := time.NewTicker(llamaMetricsInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			d.refreshLlamaMetricsOnce()
		}
	}
}

// refreshLlamaMetricsOnce sweeps every node advertising an engine-manager
// endpoint, concurrently, and emits a metrics event per node that answered.
func (d *daemon) refreshLlamaMetricsOnce() {
	sem := make(chan struct{}, llamaMetricsConcurrency)
	var wg sync.WaitGroup
	for _, target := range d.dir.snapshot(noderec.ServiceEngineManager) {
		if !target.HasService(noderec.ServiceEngineManager) || target.IP == "" ||
			(target.IdentityVerification != noderec.IdentityLocal && target.IdentityVerification != noderec.IdentityPinned) {
			continue
		}
		target.IPs = slices.Clone(target.CandidateIPs())
		target.Services = maps.Clone(target.Services)
		sem <- struct{}{}
		wg.Go(func() {
			defer func() { <-sem }()
			d.refreshNodeLlamaMetrics(target)
		})
	}
	wg.Wait()
}

// refreshNodeLlamaMetrics fetches one node's speeds and emits them. Local
// reads use the owned engine-manager's loopback HTTP endpoint; remote reads
// require the verified peer's pinned mTLS. Failures keep the last-good
// sample by simply not emitting.
func (d *daemon) refreshNodeLlamaMetrics(target noderec.DirectoryNode) {
	if _, present := d.dir.get(target.HostUUID); !present {
		return
	}
	hosts := target.CandidateIPs()
	emPort := target.Services[noderec.ServiceEngineManager].Port
	clusterUUID := target.ClusterUUID
	if d.reg != nil && target.HostUUID == d.reg.record().HostUUID {
		hosts = []string{loopbackHost}
		clusterUUID = ""
	}
	type fetchedMetrics struct {
		event noderec.LlamaMetricsEvent
		cert  *x509.Certificate
	}
	ask := func(host string) (fetchedMetrics, bool) {
		event, cert, ok := d.fetchLlamaMetrics(host, emPort, clusterUUID)
		return fetchedMetrics{event: event, cert: cert}, ok
	}
	key := hostKey{recordKey: target.HostUUID, service: noderec.ServiceEngineManager}
	_, fetched, ok := askRemembered(&d.enrichHosts, key, hosts, ask)
	if !ok {
		return
	}
	// Re-check the directory entry before emitting, mirroring
	// refreshNodeModels: a replaced endpoint must not resurrect speeds
	// for the previous one.
	d.peerMu.Lock()
	defer d.peerMu.Unlock()
	d.mesh.Refresh()
	if current, present := d.dir.get(target.HostUUID); present && current.IdentityVerification == noderec.IdentityPinned {
		if current.ClusterUUID != clusterUUID || current.DiscoveryRecordID != target.DiscoveryRecordID ||
			!d.currentPeerRecord(current) || !slices.Equal(current.CandidateIPs(), hosts) ||
			(fetched.cert != nil && !d.mesh.VerifyPeerCertificate(clusterUUID, fetched.cert)) {
			return
		}
	}
	fetched.event.HostUUID = target.HostUUID
	d.emitLlamaMetrics(fetched.event)
}

// fetchLlamaMetrics reads /v1/llamacpp-metrics. Peers use pinned mTLS and
// their verified clusterUUID; the local engine-manager uses loopback HTTP,
// including outside a cluster. The returned certificate lets callers
// recheck the peer before trusting the sample.
func (d *daemon) fetchLlamaMetrics(ip string, port int, clusterUUID string) (noderec.LlamaMetricsEvent, *x509.Certificate, bool) {
	client, scheme, ok := d.modelsClient(ip, clusterUUID)
	if !ok {
		slog.Debug("llama metrics fetch skipped: peer is not a pinned cluster member",
			"ip", ip, "clusterUuid", clusterUUID)
		return noderec.LlamaMetricsEvent{}, nil, false
	}
	url := scheme + "://" + net.JoinHostPort(ip, strconv.Itoa(port)) + "/v1/llamacpp-metrics"
	resp, err := client.Get(url)
	if err != nil {
		slog.Debug("llama metrics fetch failed", "ip", ip, "url", url, "err", err)
		return noderec.LlamaMetricsEvent{}, nil, false
	}
	defer httpcon.DrainAndClose(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return noderec.LlamaMetricsEvent{}, nil, false
	}
	var body struct {
		Supported bool                      `json:"supported"`
		SampledAt time.Time                 `json:"sampledAt"`
		Models    []noderec.LlamaModelSpeed `json:"models"`
	}
	reader := io.LimitReader(resp.Body, modelsMaxResponseBytes)
	if err := json.NewDecoder(reader).Decode(&body); err != nil {
		return noderec.LlamaMetricsEvent{}, nil, false
	}
	event := noderec.LlamaMetricsEvent{
		SampledAt: body.SampledAt,
		Supported: body.Supported,
		Models:    body.Models,
	}
	if event.Models == nil {
		event.Models = []noderec.LlamaModelSpeed{}
	}
	if scheme == "https" {
		d.mesh.Refresh()
		if resp.TLS == nil || len(resp.TLS.PeerCertificates) == 0 || !d.mesh.VerifyPeerCertificate(clusterUUID, resp.TLS.PeerCertificates[0]) {
			return noderec.LlamaMetricsEvent{}, nil, false
		}
		eventCert := resp.TLS.PeerCertificates[0]
		return event, eventCert, true
	}
	return event, nil, true
}

// emitLlamaMetrics pushes a generation-speed observation to the broker.
// Nil-codec-safe so directory-only unit tests can drive the daemon.
func (d *daemon) emitLlamaMetrics(event noderec.LlamaMetricsEvent) {
	if d.codec == nil {
		return
	}
	if err := d.codec.Notify(noderec.NotifyLlamaMetrics, event); err != nil {
		slog.Warn("failed to emit llama metrics", "host_uuid", event.HostUUID, "err", err)
	}
}

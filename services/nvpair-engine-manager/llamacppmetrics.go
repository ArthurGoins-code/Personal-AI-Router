// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"nvpair-shared/httpcon"
)

// llamaMetricsInterval is the cadence of the llama.cpp generation-speed
// poller. The short interval allows active generation to be measured promptly.
const llamaMetricsInterval = time.Second

// llamaMetricsRequestTimeout bounds one /metrics scrape. The endpoint is
// loopback and the payload is a few kilobytes; a scrape that takes longer
// than this is a hung engine, not a slow one.
const llamaMetricsRequestTimeout = 1500 * time.Millisecond

const llamaMetricsMaxResponseBytes = 1 << 20

// llamaMetricsEngine is the only engine with a /metrics surface this
// service knows how to read.
const llamaMetricsEngine = "llamacpp"

// llamaCounterSample is one raw reading of the generation counters.
type llamaCounterSample struct {
	tokens  float64
	seconds float64
	at      time.Time
}

type llamaSlot struct {
	ID           int  `json:"id"`
	TaskID       *int `json:"id_task"`
	IsProcessing bool `json:"is_processing"`
	NextToken    []struct {
		Decoded int64 `json:"n_decoded"`
	} `json:"next_token"`
}

type llamaSlotSample struct {
	at    time.Time
	slots []llamaSlot
}

// llamaAverage combines completed generation counters with provisional
// measurements for active requests. Completed counters replace provisional
// measurements when they advance, preventing completed work being counted twice.
type llamaAverage struct {
	pastTokens, pastSeconds     float64
	counter                     llamaCounterSample
	haveCounter                 bool
	activeTokens, activeSeconds float64
	slots                       llamaSlotSample
}

// llamaModelSpeedWire is one model's entry in the /v1/llamacpp-metrics
// response. TokensPerSecond is the running average generation speed and is
// omitted until a measurement exists.
type llamaModelSpeedWire struct {
	ID              string   `json:"id"`
	TokensPerSecond *float64 `json:"tokensPerSecond,omitempty"`
}

// llamaMetricsWire is the /v1/llamacpp-metrics response. Supported is
// false when the engine does not answer /metrics (501), which distinguishes
// "metrics not enabled" from "enabled, nothing loaded".
type llamaMetricsWire struct {
	Engine    string                `json:"engine"`
	Supported bool                  `json:"supported"`
	SampledAt time.Time             `json:"sampledAt"`
	Models    []llamaModelSpeedWire `json:"models"`
}

// llamaMetrics returns the poller's current snapshot, or an unsupported
// empty one when no tick has run yet.
func (e *Executor) llamaMetrics() llamaMetricsWire {
	e.llamaMu.Lock()
	defer e.llamaMu.Unlock()
	if !e.llamaSeen {
		return llamaMetricsWire{Engine: llamaMetricsEngine, Models: []llamaModelSpeedWire{}}
	}
	snap := e.llamaSnap
	if snap.Models == nil {
		snap.Models = []llamaModelSpeedWire{}
	}
	return snap
}

// watchLlamaMetrics polls the running llama.cpp engine's metrics and slots
// and derives generation speeds. It runs for the
// life of the Executor (started next to watchLoaded) and reads the engine's
// live running/port state each tick, so an engine adopted later is picked
// up without a restart. It never emits notifications: consumers read the
// cached snapshot from GET /v1/llamacpp-metrics.
func (e *Executor) watchLlamaMetrics(ctx context.Context) {
	t := time.NewTicker(llamaMetricsInterval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			e.pollLlamaMetrics(ctx)
		}
	}
}

// pollLlamaMetrics performs one scrape round: resolve the live loaded set
// from the router, scrape metrics and slots for each loaded model, and
// refresh the cached snapshot. A failed loaded-set query keeps the
// last-good snapshot rather than clearing it.
func (e *Executor) pollLlamaMetrics(ctx context.Context) {
	st, err := e.state(llamaMetricsEngine)
	if err != nil {
		e.resetLlamaMetrics()
		return
	}
	st.mu.Lock()
	running, port, gen := st.running, st.port, st.gen
	var spec *ActionResult
	if act, ok := st.manifest.Actions["loaded_models"]; ok {
		spec = act.Result
	}
	st.mu.Unlock()
	if !running || port == 0 || spec == nil {
		e.resetLlamaMetrics()
		return
	}
	e.llamaMu.Lock()
	if e.llamaPort != port || e.llamaGen != gen {
		e.clearLlamaMetricsLocked()
		e.llamaPort, e.llamaGen = port, gen
	}
	e.llamaMu.Unlock()
	loaded, ok := e.queryModelList(ctx, llamaMetricsEngine, "loaded_models", spec)
	if !ok {
		return // keep last-good snapshot
	}

	now := time.Now()
	supported := true
	models := make([]llamaModelSpeedWire, 0, len(loaded))
	seen := make(map[string]bool, len(loaded))

	// Scrape loaded models concurrently; each scrape is bounded and a slow
	// model must not delay the others.
	type scrapeResult struct {
		id          string
		count       llamaCounterSample
		ok          bool
		unsupported bool
		slots       []llamaSlot
		slotsOK     bool
	}
	results := make(chan scrapeResult, len(loaded))
	var wg sync.WaitGroup
	for _, id := range loaded {
		seen[id] = true
		wg.Add(1)
		go func(id string) {
			defer wg.Done()
			type slotsResult struct {
				slots []llamaSlot
				ok    bool
			}
			slotResult := make(chan slotsResult, 1)
			go func() {
				slots, ok := e.scrapeLlamaSlots(ctx, port, id)
				slotResult <- slotsResult{slots: slots, ok: ok}
			}()
			sample, ok, unsupported := e.scrapeLlamaMetrics(ctx, port, id, now)
			slots := <-slotResult
			results <- scrapeResult{id: id, count: sample, ok: ok, unsupported: unsupported, slots: slots.slots, slotsOK: slots.ok}
		}(id)
	}
	wg.Wait()
	close(results)

	st.mu.Lock()
	defer st.mu.Unlock()
	if !st.running || st.port != port || st.gen != gen {
		return
	}
	e.llamaMu.Lock()
	defer e.llamaMu.Unlock()
	if e.llamaAverages == nil {
		e.llamaAverages = make(map[string]*llamaAverage)
	}
	byID := make(map[string]scrapeResult, len(loaded))
	for r := range results {
		byID[r.id] = r
		if r.unsupported {
			supported = false
		}
	}
	// A 501 means the engine was started without --metrics; drop every
	// baseline and retained speed rather than showing stale values.
	if !supported {
		e.llamaAverages = nil
		for _, id := range loaded {
			models = append(models, llamaModelSpeedWire{ID: id})
		}
		e.llamaSnap = llamaMetricsWire{Engine: llamaMetricsEngine, Supported: false, SampledAt: now, Models: models}
		e.llamaSeen = true
		return
	}
	// Preserve totals across unloads, but never compare counters across loads.
	for id, average := range e.llamaAverages {
		if !seen[id] {
			average.unload()
		}
	}
	for _, id := range loaded {
		entry := llamaModelSpeedWire{ID: id}
		r, present := byID[id]
		average := e.llamaAverages[id]
		if average == nil {
			average = &llamaAverage{}
			e.llamaAverages[id] = average
		}
		counterAdvanced := false
		if present && r.ok {
			counterAdvanced = average.observeCounter(r.count)
		}
		if present && r.slotsOK {
			slots := llamaSlotSample{at: now, slots: r.slots}
			if counterAdvanced {
				average.slots = slots
			} else {
				average.observeSlots(slots)
			}
		}
		if speed, ok := average.speed(); ok {
			entry.TokensPerSecond = &speed
		}
		models = append(models, entry)
	}
	var unloaded []string
	for id, average := range e.llamaAverages {
		if _, ok := average.speed(); !seen[id] && ok {
			unloaded = append(unloaded, id)
		}
	}
	slices.Sort(unloaded)
	for _, id := range unloaded {
		speed, _ := e.llamaAverages[id].speed()
		models = append(models, llamaModelSpeedWire{ID: id, TokensPerSecond: &speed})
	}
	e.llamaSnap = llamaMetricsWire{
		Engine:    llamaMetricsEngine,
		Supported: supported,
		SampledAt: now,
		Models:    models,
	}
	e.llamaSeen = true
}

// resetLlamaMetrics clears the cached snapshot and baselines, used when the
// engine is not running or has no usable port.
func (e *Executor) resetLlamaMetrics() {
	e.llamaMu.Lock()
	defer e.llamaMu.Unlock()
	e.clearLlamaMetricsLocked()
}

func (e *Executor) clearLlamaMetricsLocked() {
	e.llamaAverages = nil
	e.llamaPort = 0
	e.llamaGen = 0
	e.llamaSnap = llamaMetricsWire{Engine: llamaMetricsEngine, Models: []llamaModelSpeedWire{}}
	e.llamaSeen = false
}

// scrapeLlamaSlots reads only slot counters; responses can contain prompt data
// in debug configurations and must never be logged or forwarded.
func (e *Executor) scrapeLlamaSlots(ctx context.Context, port int, id string) ([]llamaSlot, bool) {
	ctx, cancel := context.WithTimeout(ctx, llamaMetricsRequestTimeout)
	defer cancel()
	u := fmt.Sprintf("http://127.0.0.1:%d/slots?model=%s", port, url.QueryEscape(id))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, false
	}
	resp, err := e.client.Do(req)
	if err != nil {
		return nil, false
	}
	defer httpcon.DrainAndClose(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return nil, false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, llamaMetricsMaxResponseBytes+1))
	if err != nil || len(body) > llamaMetricsMaxResponseBytes {
		return nil, false
	}
	var slots []llamaSlot
	if err := json.Unmarshal(body, &slots); err != nil || slots == nil {
		return nil, false
	}
	return slots, true
}

func llamaSlotDelta(prev, cur llamaSlotSample) (float64, float64) {
	elapsed := cur.at.Sub(prev.at)
	if prev.at.IsZero() || elapsed < llamaMetricsInterval/2 || elapsed > 3*llamaMetricsInterval {
		return 0, 0
	}
	var tokens int64
	var seconds float64
	for _, slot := range cur.slots {
		if !slot.IsProcessing || slot.TaskID == nil || len(slot.NextToken) == 0 {
			continue
		}
		for _, old := range prev.slots {
			if old.IsProcessing && old.ID == slot.ID && old.TaskID != nil &&
				*old.TaskID == *slot.TaskID && len(old.NextToken) > 0 {
				delta := slot.NextToken[0].Decoded - old.NextToken[0].Decoded
				if delta > 0 {
					tokens += delta
					seconds += elapsed.Seconds()
				}
				break
			}
		}
	}
	return float64(tokens), seconds
}

func (a *llamaAverage) observeCounter(cur llamaCounterSample) bool {
	advanced := cur.tokens != a.counter.tokens || cur.seconds != a.counter.seconds
	if a.haveCounter && (cur.tokens < a.counter.tokens || cur.seconds < a.counter.seconds) {
		a.pastTokens += a.counter.tokens
		a.pastSeconds += a.counter.seconds
		a.activeTokens, a.activeSeconds = 0, 0
		a.slots = llamaSlotSample{}
	} else if advanced {
		// The engine's completed counters supersede sampled active work.
		a.activeTokens, a.activeSeconds = 0, 0
	}
	a.counter, a.haveCounter = cur, true
	return advanced
}

func (a *llamaAverage) observeSlots(cur llamaSlotSample) {
	tokens, seconds := llamaSlotDelta(a.slots, cur)
	a.activeTokens += tokens
	a.activeSeconds += seconds
	a.slots = cur
}

func (a *llamaAverage) unload() {
	a.pastTokens += a.counter.tokens + a.activeTokens
	a.pastSeconds += a.counter.seconds + a.activeSeconds
	a.counter, a.haveCounter = llamaCounterSample{}, false
	a.activeTokens, a.activeSeconds = 0, 0
	a.slots = llamaSlotSample{}
}

func (a *llamaAverage) speed() (float64, bool) {
	tokens := a.pastTokens + a.counter.tokens + a.activeTokens
	seconds := a.pastSeconds + a.counter.seconds + a.activeSeconds
	if tokens <= 0 || seconds <= 0 {
		return 0, false
	}
	return tokens / seconds, true
}

// scrapeLlamaMetrics fetches one loaded model's /metrics counters. The id
// is URL-escaped: router ids contain '/' and ':' (owner/repo:quant).
// unsupported reports the 501 returned when the engine was started without
// --metrics; any other failure is a plain miss.
func (e *Executor) scrapeLlamaMetrics(ctx context.Context, port int, id string, at time.Time) (llamaCounterSample, bool, bool) {
	scrapeCtx, cancel := context.WithTimeout(ctx, llamaMetricsRequestTimeout)
	defer cancel()
	u := fmt.Sprintf("http://127.0.0.1:%d/metrics?model=%s", port, url.QueryEscape(id))
	req, err := http.NewRequestWithContext(scrapeCtx, http.MethodGet, u, nil)
	if err != nil {
		return llamaCounterSample{}, false, false
	}
	resp, err := e.client.Do(req)
	if err != nil {
		return llamaCounterSample{}, false, false
	}
	defer httpcon.DrainAndClose(resp.Body)
	if resp.StatusCode == http.StatusNotImplemented {
		return llamaCounterSample{}, false, true
	}
	if resp.StatusCode != http.StatusOK {
		return llamaCounterSample{}, false, false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, llamaMetricsMaxResponseBytes+1))
	if err != nil || len(body) > llamaMetricsMaxResponseBytes {
		return llamaCounterSample{}, false, false
	}
	sample, ok := parseLlamaCounters(string(body), at)
	return sample, ok, false
}

// parseLlamaCounters extracts the two generation counters from Prometheus
// text exposition. Other series, HELP/TYPE comments, and malformed lines
// are ignored; a missing counter makes the sample unusable.
func parseLlamaCounters(body string, at time.Time) (llamaCounterSample, bool) {
	var sample llamaCounterSample
	var haveTokens, haveSeconds bool
	for _, line := range strings.Split(body, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, valueText, ok := strings.Cut(line, " ")
		if !ok {
			continue
		}
		if idx := strings.IndexByte(name, '{'); idx >= 0 {
			name = name[:idx]
		}
		value, err := strconv.ParseFloat(strings.TrimSpace(valueText), 64)
		if err != nil || math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
			continue
		}
		switch name {
		case "llamacpp:tokens_predicted_total":
			sample.tokens, haveTokens = value, true
		case "llamacpp:tokens_predicted_seconds_total":
			sample.seconds, haveSeconds = value, true
		}
	}
	if !haveTokens || !haveSeconds {
		return llamaCounterSample{}, false
	}
	sample.at = at
	return sample, true
}

// llamaMetricsHandler serves the cached generation-speed snapshot over the
// LAN HTTP surface. The snapshot is display-only data computed locally; it
// never touches routing or scheduling.
func llamaMetricsHandler(e *Executor) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(e.llamaMetrics())
	}
}

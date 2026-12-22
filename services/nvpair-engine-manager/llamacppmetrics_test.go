// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseLlamaCounters_ExtractsGenerationCounters(t *testing.T) {
	body := `# HELP llamacpp:tokens_predicted_total Number of generation tokens processed.
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 1200
llamacpp:tokens_predicted_seconds_total 30.5
llamacpp:predicted_tokens_seconds 39.34
llamacpp:prompt_tokens_total 400
`
	sample, ok := parseLlamaCounters(body, time.Unix(100, 0))
	require.True(t, ok)
	assert.Equal(t, 1200.0, sample.tokens)
	assert.Equal(t, 30.5, sample.seconds)
}

func TestParseLlamaCounters_RejectsMissingCounter(t *testing.T) {
	_, ok := parseLlamaCounters("llamacpp:tokens_predicted_total 10\n", time.Now())
	assert.False(t, ok)
}

func TestParseLlamaCounters_RejectsMalformedValue(t *testing.T) {
	_, ok := parseLlamaCounters("llamacpp:tokens_predicted_total not-a-number\nllamacpp:tokens_predicted_seconds_total 2\n", time.Now())
	assert.False(t, ok)
}

func TestParseLlamaCounters_RejectsNonFiniteAndNegativeValues(t *testing.T) {
	for _, value := range []string{"NaN", "+Inf", "-1"} {
		t.Run(value, func(t *testing.T) {
			_, ok := parseLlamaCounters("llamacpp:tokens_predicted_total "+value+"\nllamacpp:tokens_predicted_seconds_total 2\n", time.Now())
			assert.False(t, ok)
		})
	}
}

func TestLlamaAverage_WeightsCompletedGenerationByTime(t *testing.T) {
	var average llamaAverage
	average.observeCounter(llamaCounterSample{tokens: 100, seconds: 10})
	average.observeCounter(llamaCounterSample{tokens: 220, seconds: 12})

	speed, ok := average.speed()
	require.True(t, ok)
	assert.InDelta(t, 220.0/12.0, speed, 0.001)
}

func TestLlamaAverage_RetainsTotalsAcrossUnloadAndCounterReset(t *testing.T) {
	var average llamaAverage
	average.observeCounter(llamaCounterSample{tokens: 100, seconds: 10})
	average.unload()
	average.observeCounter(llamaCounterSample{tokens: 60, seconds: 2})
	average.observeCounter(llamaCounterSample{tokens: 30, seconds: 1})

	speed, ok := average.speed()
	require.True(t, ok)
	assert.InDelta(t, 190.0/13.0, speed, 0.001)
}

func TestLlamaAverage_CompletedCountersReplaceActiveEstimates(t *testing.T) {
	var average llamaAverage
	average.observeCounter(llamaCounterSample{tokens: 100, seconds: 10})
	average.activeTokens, average.activeSeconds = 60, 2
	average.observeCounter(llamaCounterSample{tokens: 180, seconds: 12})

	speed, ok := average.speed()
	require.True(t, ok)
	assert.Equal(t, 15.0, speed)
}

func TestLlamaAverage_WeightsActiveSamplesByElapsedTime(t *testing.T) {
	var average llamaAverage
	for _, sample := range []struct {
		at      int64
		decoded int
	}{
		{100, 10},
		{101, 30},
		{103, 90},
	} {
		var slots []llamaSlot
		require.NoError(t, json.Unmarshal([]byte(fmt.Sprintf(
			`[{"id":0,"id_task":1,"is_processing":true,"next_token":[{"n_decoded":%d}]}]`,
			sample.decoded,
		)), &slots))
		average.observeSlots(llamaSlotSample{at: time.Unix(sample.at, 0), slots: slots})
	}

	speed, ok := average.speed()
	require.True(t, ok)
	assert.InDelta(t, 80.0/3.0, speed, 0.001)
}

func TestLlamaAverage_IdleDoesNotReduceAverage(t *testing.T) {
	var average llamaAverage
	average.observeCounter(llamaCounterSample{tokens: 100, seconds: 5})
	average.observeCounter(llamaCounterSample{tokens: 100, seconds: 5})
	average.unload()

	speed, ok := average.speed()
	require.True(t, ok)
	assert.Equal(t, 20.0, speed)
}

func TestLlamaAverage_HidesUntilGenerationIsMeasured(t *testing.T) {
	var average llamaAverage
	average.observeCounter(llamaCounterSample{})
	_, ok := average.speed()
	assert.False(t, ok)
}

func TestScrapeLlamaMetrics_URLEscapesModelID(t *testing.T) {
	var gotModel string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotModel = r.URL.Query().Get("model")
		_, _ = w.Write([]byte("llamacpp:tokens_predicted_total 42\nllamacpp:tokens_predicted_seconds_total 2\n"))
	}))
	defer srv.Close()
	// httptest binds an ephemeral port; parse it back for the scrape.
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	port, err := strconv.Atoi(u.Port())
	require.NoError(t, err)

	exec := NewExecutor(NewRegistry(), NewReporter(nil), func(string, any) {}, t.TempDir())
	sample, ok, unsupported := exec.scrapeLlamaMetrics(context.Background(), port, "ggml-org/gemma-3-1b-it-GGUF:Q4_K_M", time.Now())
	require.True(t, ok)
	assert.False(t, unsupported)
	assert.Equal(t, "ggml-org/gemma-3-1b-it-GGUF:Q4_K_M", gotModel, "the router id must survive URL escaping intact")
	assert.Equal(t, 42.0, sample.tokens)
}

func TestScrapeLlamaMetrics_ReportsUnsupportedOn501(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "This server does not support metrics endpoint.", http.StatusNotImplemented)
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	port, err := strconv.Atoi(u.Port())
	require.NoError(t, err)

	exec := NewExecutor(NewRegistry(), NewReporter(nil), func(string, any) {}, t.TempDir())
	_, ok, unsupported := exec.scrapeLlamaMetrics(context.Background(), port, "model", time.Now())
	assert.False(t, ok)
	assert.True(t, unsupported, "a 501 means the engine was started without --metrics")
}

func TestLlamaMetricsHandler_ReportsUnsupportedBeforeFirstTick(t *testing.T) {
	exec := NewExecutor(NewRegistry(), NewReporter(nil), func(string, any) {}, t.TempDir())
	rec := httptest.NewRecorder()
	llamaMetricsHandler(exec).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/llamacpp-metrics", nil))
	require.Equal(t, http.StatusOK, rec.Code)
	var got llamaMetricsWire
	require.NoError(t, json.NewDecoder(rec.Body).Decode(&got))
	assert.Equal(t, "llamacpp", got.Engine)
	assert.False(t, got.Supported)
	assert.Empty(t, got.Models)
}

func TestLlamaMetricsHandler_RejectsNonGET(t *testing.T) {
	exec := NewExecutor(NewRegistry(), NewReporter(nil), func(string, any) {}, t.TempDir())
	rec := httptest.NewRecorder()
	llamaMetricsHandler(exec).ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/llamacpp-metrics", nil))
	assert.Equal(t, http.StatusMethodNotAllowed, rec.Code)
}

func TestLlamaSlotSpeed_ShowsGenerationBeforeRequestEnds(t *testing.T) {
	task := 12
	prev := llamaSlotSample{at: time.Unix(100, 0), slots: []llamaSlot{{
		ID: 0, TaskID: &task, IsProcessing: true,
	}}}
	prev.slots[0].NextToken = append(prev.slots[0].NextToken, struct {
		Decoded int64 `json:"n_decoded"`
	}{Decoded: 10})
	cur := llamaSlotSample{at: time.Unix(101, 0), slots: []llamaSlot{{
		ID: 0, TaskID: &task, IsProcessing: true,
	}}}
	cur.slots[0].NextToken = append(cur.slots[0].NextToken, struct {
		Decoded int64 `json:"n_decoded"`
	}{Decoded: 45})

	tokens, seconds := llamaSlotDelta(prev, cur)
	assert.Equal(t, 35.0, tokens)
	assert.Equal(t, 1.0, seconds)
}

func TestLlamaSlotSpeed_IgnoresReplacementRequests(t *testing.T) {
	var prev, cur llamaSlotSample
	prev.at, cur.at = time.Unix(100, 0), time.Unix(101, 0)
	require.NoError(t, json.Unmarshal([]byte(`[{"id":0,"id_task":1,"is_processing":true,"next_token":[{"n_decoded":10}]}]`), &prev.slots))
	require.NoError(t, json.Unmarshal([]byte(`[{"id":0,"id_task":2,"is_processing":true,"next_token":[{"n_decoded":40}]}]`), &cur.slots))

	tokens, seconds := llamaSlotDelta(prev, cur)
	assert.Zero(t, tokens)
	assert.Zero(t, seconds)
}

func TestPollLlamaMetrics_RetainsSpeedAcrossUnloadAndClearsOnRestart(t *testing.T) {
	loaded := true
	tokens, seconds := 100, 2
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			if loaded {
				_, _ = fmt.Fprint(w, `{"data":[{"id":"org/model"}]}`)
			} else {
				_, _ = fmt.Fprint(w, `{"data":[]}`)
			}
		case "/metrics":
			_, _ = fmt.Fprintf(w, "llamacpp:tokens_predicted_total %d\nllamacpp:tokens_predicted_seconds_total %d\n", tokens, seconds)
		case "/slots":
			_, _ = fmt.Fprint(w, `[]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	u, err := url.Parse(server.URL)
	require.NoError(t, err)
	port, err := strconv.Atoi(u.Port())
	require.NoError(t, err)
	manifest := testEngineManifest(fakeEngineBin)
	manifest.Engine = llamaMetricsEngine
	manifest.Actions["loaded_models"] = Action{
		HTTP:   &ActionHTTP{Method: http.MethodGet, Path: "/models"},
		Result: &ActionResult{Array: "data", Field: "id"},
	}
	exec := newTestExecutor(t, manifest)
	state, err := exec.state(llamaMetricsEngine)
	require.NoError(t, err)
	state.running, state.port, state.gen = true, port, 1

	exec.pollLlamaMetrics(t.Context())
	require.Len(t, exec.llamaMetrics().Models, 1)
	require.NotNil(t, exec.llamaMetrics().Models[0].TokensPerSecond)
	assert.Equal(t, 50.0, *exec.llamaMetrics().Models[0].TokensPerSecond)

	tokens, seconds = 160, 5
	exec.pollLlamaMetrics(t.Context())
	require.NotNil(t, exec.llamaMetrics().Models[0].TokensPerSecond)
	assert.Equal(t, 32.0, *exec.llamaMetrics().Models[0].TokensPerSecond)

	loaded = false
	exec.pollLlamaMetrics(t.Context())
	require.Len(t, exec.llamaMetrics().Models, 1)
	require.NotNil(t, exec.llamaMetrics().Models[0].TokensPerSecond)
	assert.Equal(t, 32.0, *exec.llamaMetrics().Models[0].TokensPerSecond)

	loaded, tokens, seconds = true, 0, 0
	exec.pollLlamaMetrics(t.Context())
	require.NotNil(t, exec.llamaMetrics().Models[0].TokensPerSecond)
	assert.Equal(t, 32.0, *exec.llamaMetrics().Models[0].TokensPerSecond)

	tokens, seconds = 80, 4
	exec.pollLlamaMetrics(t.Context())
	require.NotNil(t, exec.llamaMetrics().Models[0].TokensPerSecond)
	assert.InDelta(t, 240.0/9.0, *exec.llamaMetrics().Models[0].TokensPerSecond, 0.001)

	state.gen++
	tokens, seconds = 0, 0
	exec.pollLlamaMetrics(t.Context())
	require.Len(t, exec.llamaMetrics().Models, 1)
	assert.Nil(t, exec.llamaMetrics().Models[0].TokensPerSecond)

	tokens, seconds = 100, 2
	exec.pollLlamaMetrics(t.Context())
	require.NotNil(t, exec.llamaMetrics().Models[0].TokensPerSecond)
	state.running = false
	exec.pollLlamaMetrics(t.Context())
	assert.Empty(t, exec.llamaMetrics().Models)
	assert.False(t, exec.llamaMetrics().Supported)
}

func TestPollLlamaMetrics_ShowsSpeedDuringFirstRequest(t *testing.T) {
	var decoded atomic.Int64
	var completed atomic.Bool
	decoded.Store(10)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"org/model"}]}`)
		case "/metrics":
			if completed.Load() {
				_, _ = fmt.Fprint(w, "llamacpp:tokens_predicted_total 80\nllamacpp:tokens_predicted_seconds_total 4\n")
			} else {
				_, _ = fmt.Fprint(w, "llamacpp:tokens_predicted_total 0\nllamacpp:tokens_predicted_seconds_total 0\n")
			}
		case "/slots":
			if completed.Load() {
				_, _ = fmt.Fprint(w, `[]`)
			} else {
				_, _ = fmt.Fprintf(w, `[{"id":0,"id_task":1,"is_processing":true,"next_token":[{"n_decoded":%d}]}]`, decoded.Load())
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	u, err := url.Parse(server.URL)
	require.NoError(t, err)
	port, err := strconv.Atoi(u.Port())
	require.NoError(t, err)
	manifest := testEngineManifest(fakeEngineBin)
	manifest.Engine = llamaMetricsEngine
	manifest.Actions["loaded_models"] = Action{
		HTTP:   &ActionHTTP{Method: http.MethodGet, Path: "/models"},
		Result: &ActionResult{Array: "data", Field: "id"},
	}
	exec := newTestExecutor(t, manifest)
	state, err := exec.state(llamaMetricsEngine)
	require.NoError(t, err)
	state.running, state.port, state.gen = true, port, 1

	exec.pollLlamaMetrics(t.Context())
	require.Len(t, exec.llamaMetrics().Models, 1)
	assert.Nil(t, exec.llamaMetrics().Models[0].TokensPerSecond)

	time.Sleep(600 * time.Millisecond)
	decoded.Store(40)
	exec.pollLlamaMetrics(t.Context())
	require.Len(t, exec.llamaMetrics().Models, 1)
	require.NotNil(t, exec.llamaMetrics().Models[0].TokensPerSecond)
	assert.Positive(t, *exec.llamaMetrics().Models[0].TokensPerSecond)

	completed.Store(true)
	exec.pollLlamaMetrics(t.Context())
	require.NotNil(t, exec.llamaMetrics().Models[0].TokensPerSecond)
	assert.Equal(t, 20.0, *exec.llamaMetrics().Models[0].TokensPerSecond)
}

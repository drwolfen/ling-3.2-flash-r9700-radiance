//! Server support primitives (`rad-server`):
//! - [`json_partial`]: streaming JSON completion, UTF-8 / escape prefix boundaries, SIMD escaping
//! - [`text_split`]: incremental sentence/clause splitter (EN, CJK, Devanagari, Arabic)
//! - [`metrics`]: lock-free atomic `Histogram`, `Counter`, `Gauge`, vLLM buckets, Prometheus text
//! - [`history`]: rolling time-series ring buffers, stats, and downsampling
//! - [`oai`]: OpenAI/Anthropic/Responses JSON parsing, key vetting, SSE, and response serialization
//! - [`fleet`]: fleet scheduling, card routing, health/sysfs telemetry, status, and metrics
#![allow(non_camel_case_types)]

pub mod fleet;
pub mod history;
pub mod json_partial;
pub mod metrics;
pub mod oai;
pub mod text_split;

pub use history::{
    downsample_avg, round4, series_stats, Ring, Sample, Series, SeriesSlice, SeriesStats,
    DEFAULT_ROWS, KEEP_SECS,
};
pub use json_partial::{
    json_complete, json_complete_bytes, json_escape, json_escape_into, json_quote_append,
    json_stable_prefix, utf8_trunc,
};
pub use metrics::{
    buckets_1_2_5, buckets_latency, buckets_tpot, buckets_ttft, esc_label, fmt_prom_num, Counter,
    Gauge, Histogram, PromWriter,
};
pub use text_split::{take_text_units, TextSplit, TextSplitter};

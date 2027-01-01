//! AI provider abstraction with real Gemini and local Ollama implementations.
//!
//! Providers receive structured requests (including optional screen images)
//! and return text, optionally streamed. No provider silently downloads a
//! model, and credentials are read from the environment or a configured
//! environment variable name rather than stored in the configuration file.

use std::fmt;
use std::io::{BufRead, BufReader};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use reqwest::blocking::{Client, Response};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::app::events::ProviderStatus;
use crate::control::cancellation::CancellationToken;

pub const DEFAULT_OLLAMA_ENDPOINT: &str = "http://127.0.0.1:11434";
pub const DEFAULT_GEMINI_ENDPOINT: &str = "https://generativelanguage.googleapis.com/v1beta";
pub const DEFAULT_GEMINI_KEY_ENV: &str = "GEMINI_API_KEY";
/// Default model for the cloud Gemini API. Users can override it in config.
pub const DEFAULT_GEMINI_MODEL: &str = "gemini-3.5-flash-lite";
const DEFAULT_TIMEOUT_SECONDS: u64 = 120;
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const CANCELLATION_POLL: Duration = Duration::from_millis(20);
const MAX_ERROR_BODY: usize = 600;

/// Which provider backend should be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// Explicitly disable AI reasoning.
    None,
    /// Prefer Gemini when a model and API key environment variable are
    /// configured, otherwise fall back to a local Ollama endpoint.
    Auto,
    /// Local Ollama HTTP API (no automatic model download).
    Ollama,
    /// Google Gemini Generative Language API (cloud, default).
    #[default]
    Gemini,
}

impl ProviderKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Auto => "auto",
            Self::Ollama => "ollama",
            Self::Gemini => "gemini",
        }
    }
}

/// Persistent provider settings. Secrets are never serialized here: Gemini
/// reads its API key from `api_key_env` (default `GEMINI_API_KEY`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderConfig {
    pub provider: ProviderKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    pub temperature: f32,
    pub max_output_tokens: u32,
    pub timeout_seconds: u64,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            provider: ProviderKind::Gemini,
            model: Some(DEFAULT_GEMINI_MODEL.to_string()),
            endpoint: None,
            api_key_env: None,
            temperature: 0.0,
            max_output_tokens: 1024,
            timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
        }
    }
}

impl ProviderConfig {
    pub fn disabled() -> Self {
        Self {
            provider: ProviderKind::None,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self
            .model
            .as_deref()
            .is_some_and(|model| model.trim().is_empty())
        {
            return Err("provider model must not be empty when specified".to_string());
        }
        if let Some(endpoint) = &self.endpoint {
            let endpoint = endpoint.trim();
            if endpoint.is_empty() {
                return Err("provider endpoint must not be empty".to_string());
            }
            if !(endpoint.starts_with("http://") || endpoint.starts_with("https://")) {
                return Err("provider endpoint must start with http:// or https://".to_string());
            }
        }
        if self
            .api_key_env
            .as_deref()
            .is_some_and(|name| name.trim().is_empty())
        {
            return Err("provider api_key_env must not be empty when specified".to_string());
        }
        if !(0.0..=2.0).contains(&self.temperature) || !self.temperature.is_finite() {
            return Err("provider temperature must be between 0.0 and 2.0".to_string());
        }
        if self.max_output_tokens == 0 || self.max_output_tokens > 32_768 {
            return Err("provider max_output_tokens must be between 1 and 32768".to_string());
        }
        if self.timeout_seconds == 0 || self.timeout_seconds > 600 {
            return Err("provider timeout_seconds must be between 1 and 600".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderError {
    NotConfigured,
    Config(String),
    MissingCredentials(String),
    Unreachable(String),
    Unavailable(String),
    Unauthorized(String),
    QuotaExceeded(String),
    ModelNotFound(String),
    Timeout(String),
    Cancelled,
    HttpStatus { status: u16, message: String },
    InvalidResponse(String),
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotConfigured => write!(
                f,
                "No AI provider is configured. Configure a provider before sending a task."
            ),
            Self::Config(message) => write!(f, "Invalid AI provider configuration: {message}"),
            Self::MissingCredentials(message) => {
                write!(f, "AI provider credentials are missing: {message}")
            }
            Self::Unreachable(message) => write!(f, "AI provider is unreachable: {message}"),
            Self::Unavailable(message) => write!(f, "AI provider is unavailable: {message}"),
            Self::Unauthorized(message) => {
                write!(f, "AI provider rejected the credentials: {message}")
            }
            Self::QuotaExceeded(message) => {
                write!(f, "AI provider quota or rate limit was exceeded: {message}")
            }
            Self::ModelNotFound(message) => {
                write!(f, "AI provider model is unavailable: {message}")
            }
            Self::Timeout(message) => write!(f, "AI provider request timed out: {message}"),
            Self::Cancelled => write!(f, "AI provider request was cancelled"),
            Self::HttpStatus { status, message } => {
                write!(f, "AI provider returned HTTP {status}: {message}")
            }
            Self::InvalidResponse(message) => {
                write!(f, "AI provider returned an invalid response: {message}")
            }
        }
    }
}

impl std::error::Error for ProviderError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderRole {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderImage {
    pub mime_type: String,
    pub data: Vec<u8>,
}

impl ProviderImage {
    pub fn new(mime_type: impl Into<String>, data: Vec<u8>) -> Self {
        Self {
            mime_type: mime_type.into(),
            data,
        }
    }

    fn base64(&self) -> String {
        BASE64.encode(&self.data)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderMessage {
    pub role: ProviderRole,
    pub text: String,
    pub images: Vec<ProviderImage>,
}

impl ProviderMessage {
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: ProviderRole::User,
            text: text.into(),
            images: Vec::new(),
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: ProviderRole::Assistant,
            text: text.into(),
            images: Vec::new(),
        }
    }

    pub fn with_images(mut self, images: Vec<ProviderImage>) -> Self {
        self.images = images;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProviderRequest {
    pub system: String,
    pub messages: Vec<ProviderMessage>,
    /// Optional JSON schema for structured JSON output.
    pub response_schema: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProviderResponse {
    pub text: String,
    pub model: String,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

/// Provider abstraction used by the agent loop and conversation layer.
pub trait AiProvider: Send + Sync {
    fn status(&self) -> ProviderStatus;
    fn supports_vision(&self) -> bool;
    /// Whether requests and images are transmitted to a remote cloud service.
    /// Local providers keep all data on the machine.
    fn is_cloud(&self) -> bool {
        false
    }

    /// Generate a complete response. Cancellation is propagated promptly even
    /// while the HTTP request is running in the background.
    fn generate(
        &self,
        request: &ProviderRequest,
        cancel: &CancellationToken,
    ) -> Result<ProviderResponse, ProviderError>;

    /// Generate a response, invoking `on_delta` as text arrives. Providers
    /// implement real streaming where their API supports it; cancellation stops
    /// the caller immediately.
    fn generate_stream(
        &self,
        request: &ProviderRequest,
        cancel: &CancellationToken,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ProviderResponse, ProviderError>;
}

enum StreamEvent {
    Delta(String),
    Done(ProviderResponse),
    Failed(ProviderError),
}

fn wait_cancellable<T: Send + 'static>(
    cancel: &CancellationToken,
    operation: impl FnOnce() -> Result<T, ProviderError> + Send + 'static,
) -> Result<T, ProviderError> {
    if cancel.is_cancelled() {
        return Err(ProviderError::Cancelled);
    }
    let (tx, rx) = mpsc::channel();
    thread::Builder::new()
        .name("enam-provider".to_string())
        .spawn(move || {
            let _ = tx.send(operation());
        })
        .map_err(|err| {
            ProviderError::Unavailable(format!("cannot start provider worker: {err}"))
        })?;
    loop {
        if cancel.is_cancelled() {
            return Err(ProviderError::Cancelled);
        }
        match rx.recv_timeout(CANCELLATION_POLL) {
            Ok(result) => return result,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                return Err(ProviderError::InvalidResponse(
                    "provider worker stopped without returning a response".to_string(),
                ))
            }
        }
    }
}

fn run_stream(
    cancel: &CancellationToken,
    on_delta: &mut dyn FnMut(&str),
    stream: impl FnOnce(mpsc::Sender<StreamEvent>) + Send + 'static,
) -> Result<ProviderResponse, ProviderError> {
    if cancel.is_cancelled() {
        return Err(ProviderError::Cancelled);
    }
    let (tx, rx) = mpsc::channel();
    thread::Builder::new()
        .name("enam-provider-stream".to_string())
        .spawn(move || stream(tx))
        .map_err(|err| {
            ProviderError::Unavailable(format!("cannot start provider worker: {err}"))
        })?;
    loop {
        if cancel.is_cancelled() {
            return Err(ProviderError::Cancelled);
        }
        match rx.recv_timeout(CANCELLATION_POLL) {
            Ok(StreamEvent::Delta(delta)) => on_delta(&delta),
            Ok(StreamEvent::Done(response)) => return Ok(response),
            Ok(StreamEvent::Failed(err)) => return Err(err),
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                return Err(ProviderError::InvalidResponse(
                    "provider stream stopped before completion".to_string(),
                ))
            }
        }
    }
}

fn build_client(timeout_seconds: u64) -> Result<Client, ProviderError> {
    Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(timeout_seconds))
        .build()
        .map_err(|err| ProviderError::Config(format!("cannot initialize HTTP client: {err}")))
}

fn probe_client() -> Result<Client, ProviderError> {
    Client::builder()
        .connect_timeout(PROBE_TIMEOUT)
        .timeout(PROBE_TIMEOUT)
        .build()
        .map_err(|err| ProviderError::Config(format!("cannot initialize HTTP client: {err}")))
}

fn map_transport_error(err: reqwest::Error, service: &str) -> ProviderError {
    if err.is_timeout() {
        ProviderError::Timeout(format!("{service} request timed out"))
    } else if err.is_connect() {
        ProviderError::Unreachable(format!("cannot connect to {service}: {err}"))
    } else {
        ProviderError::Unavailable(format!("{service} request failed: {err}"))
    }
}

fn truncate_body(body: &str) -> String {
    let cleaned = body.trim().replace('\n', " ");
    if cleaned.chars().count() <= MAX_ERROR_BODY {
        cleaned
    } else {
        let mut shortened: String = cleaned.chars().take(MAX_ERROR_BODY).collect();
        shortened.push('…');
        shortened
    }
}

fn error_message_from_body(body: &str, service: &str) -> String {
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        if let Some(message) = value.get("error").and_then(|error| {
            error
                .as_str()
                .or_else(|| error.get("message").and_then(Value::as_str))
        }) {
            return truncate_body(message);
        }
        if let Some(message) = value.get("message").and_then(Value::as_str) {
            return truncate_body(message);
        }
    }
    if body.trim().is_empty() {
        service.to_string()
    } else {
        truncate_body(body)
    }
}

fn status_error(status: StatusCode, body: &str, service: &str) -> ProviderError {
    let message = error_message_from_body(body, service);
    match status.as_u16() {
        401 | 403 => ProviderError::Unauthorized(message),
        429 => ProviderError::QuotaExceeded(message),
        404 => ProviderError::ModelNotFound(message),
        500..=599 => ProviderError::Unavailable(message),
        code => ProviderError::HttpStatus {
            status: code,
            message,
        },
    }
}

fn check_response(response: Response, service: &str) -> Result<Response, ProviderError> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().unwrap_or_default();
    Err(status_error(status, &body, service))
}

fn parse_model_list(body: &str) -> Result<Vec<String>, ProviderError> {
    let value: Value = serde_json::from_str(body)
        .map_err(|err| ProviderError::InvalidResponse(format!("bad Ollama tags JSON: {err}")))?;
    let models = value
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ProviderError::InvalidResponse("Ollama tags response has no models".into())
        })?;
    let mut names = Vec::new();
    for model in models {
        if let Some(name) = model
            .get("name")
            .or_else(|| model.get("model"))
            .and_then(Value::as_str)
        {
            names.push(name.to_string());
        }
    }
    Ok(names)
}

/// Local Ollama provider using the real `/api/chat` endpoint.
pub struct OllamaProvider {
    endpoint: String,
    model: String,
    temperature: f32,
    max_output_tokens: u32,
    client: Client,
}

impl OllamaProvider {
    pub fn connect(config: &ProviderConfig) -> Result<Self, ProviderError> {
        let endpoint = config
            .endpoint
            .clone()
            .unwrap_or_else(|| DEFAULT_OLLAMA_ENDPOINT.to_string());
        let endpoint = endpoint.trim_end_matches('/').to_string();
        let client = probe_client()?;
        let tags_url = format!("{endpoint}/api/tags");
        let response = client
            .get(&tags_url)
            .send()
            .map_err(|err| map_transport_error(err, &format!("local Ollama at {endpoint}")))?;
        let response = check_response(response, "local Ollama")?;
        let body = response
            .text()
            .map_err(|err| map_transport_error(err, "local Ollama"))?;
        let installed = parse_model_list(&body)?;
        let model = match config.model.as_deref().map(str::trim) {
            Some(model) if !model.is_empty() => {
                if !installed.iter().any(|name| name == model) {
                    return Err(ProviderError::ModelNotFound(format!(
                        "Ollama model '{model}' is not installed locally; install it manually, ENAM never downloads models"
                    )));
                }
                model.to_string()
            }
            _ => installed.first().cloned().ok_or_else(|| {
                ProviderError::ModelNotFound(
                    "no local Ollama model is installed; install a model manually, ENAM never downloads models".to_string(),
                )
            })?,
        };
        let client = build_client(config.timeout_seconds)?;
        Ok(Self {
            endpoint,
            model,
            temperature: config.temperature,
            max_output_tokens: config.max_output_tokens,
            client,
        })
    }

    fn chat_body(&self, request: &ProviderRequest, stream: bool) -> Value {
        let mut messages = Vec::new();
        if !request.system.trim().is_empty() {
            messages.push(json!({"role": "system", "content": request.system}));
        }
        for message in &request.messages {
            let mut entry = json!({
                "role": match message.role {
                    ProviderRole::User => "user",
                    ProviderRole::Assistant => "assistant",
                },
                "content": message.text,
            });
            if !message.images.is_empty() {
                let images: Vec<String> =
                    message.images.iter().map(ProviderImage::base64).collect();
                entry["images"] = json!(images);
            }
            messages.push(entry);
        }
        let mut body = json!({
            "model": self.model,
            "stream": stream,
            "messages": messages,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_output_tokens,
            }
        });
        if let Some(schema) = &request.response_schema {
            body["format"] = schema.clone();
        }
        body
    }
}

impl AiProvider for OllamaProvider {
    fn status(&self) -> ProviderStatus {
        ProviderStatus {
            available: true,
            label: format!("Ollama · {} ({})", self.model, self.endpoint),
        }
    }

    fn supports_vision(&self) -> bool {
        true
    }

    fn generate(
        &self,
        request: &ProviderRequest,
        cancel: &CancellationToken,
    ) -> Result<ProviderResponse, ProviderError> {
        let endpoint = self.endpoint.clone();
        let model = self.model.clone();
        let body = self.chat_body(request, false);
        let client = self.client.clone();
        wait_cancellable(cancel, move || {
            let response = client
                .post(format!("{endpoint}/api/chat"))
                .json(&body)
                .send()
                .map_err(|err| map_transport_error(err, "local Ollama"))?;
            let response = check_response(response, "local Ollama")?;
            let text = response
                .text()
                .map_err(|err| map_transport_error(err, "local Ollama"))?;
            let value: Value = serde_json::from_str(&text)
                .map_err(|err| ProviderError::InvalidResponse(format!("bad Ollama JSON: {err}")))?;
            if let Some(error) = value.get("error").and_then(Value::as_str) {
                return Err(ProviderError::Unavailable(error.to_string()));
            }
            let content = value
                .get("message")
                .and_then(|message| message.get("content"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ProviderError::InvalidResponse(
                        "Ollama response has no message content".to_string(),
                    )
                })?
                .to_string();
            Ok(ProviderResponse {
                text: content,
                model: value
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or(&model)
                    .to_string(),
                prompt_tokens: value.get("prompt_eval_count").and_then(Value::as_u64),
                completion_tokens: value.get("eval_count").and_then(Value::as_u64),
            })
        })
    }

    fn generate_stream(
        &self,
        request: &ProviderRequest,
        cancel: &CancellationToken,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ProviderResponse, ProviderError> {
        let endpoint = self.endpoint.clone();
        let model = self.model.clone();
        let client = self.client.clone();
        let body = self.chat_body(request, true);
        run_stream(cancel, on_delta, move |tx| {
            let result = (|| -> Result<(), ProviderError> {
                let response = client
                    .post(format!("{endpoint}/api/chat"))
                    .json(&body)
                    .send()
                    .map_err(|err| map_transport_error(err, "local Ollama"))?;
                let response = check_response(response, "local Ollama")?;
                let mut text = String::new();
                let mut response_model = model.clone();
                let mut prompt_tokens = None;
                let mut completion_tokens = None;
                for line in BufReader::new(response).lines() {
                    let line = line.map_err(|err| {
                        ProviderError::Unavailable(format!(
                            "local Ollama stream read failed: {err}"
                        ))
                    })?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let value: Value = serde_json::from_str(&line).map_err(|err| {
                        ProviderError::InvalidResponse(format!("bad Ollama stream line: {err}"))
                    })?;
                    if let Some(error) = value.get("error").and_then(Value::as_str) {
                        return Err(ProviderError::Unavailable(error.to_string()));
                    }
                    if let Some(chunk) = value
                        .get("message")
                        .and_then(|message| message.get("content"))
                        .and_then(Value::as_str)
                    {
                        if !chunk.is_empty() {
                            text.push_str(chunk);
                            let _ = tx.send(StreamEvent::Delta(chunk.to_string()));
                        }
                    }
                    if let Some(name) = value.get("model").and_then(Value::as_str) {
                        response_model = name.to_string();
                    }
                    if let Some(count) = value.get("prompt_eval_count").and_then(Value::as_u64) {
                        prompt_tokens = Some(count);
                    }
                    if let Some(count) = value.get("eval_count").and_then(Value::as_u64) {
                        completion_tokens = Some(count);
                    }
                    if value.get("done").and_then(Value::as_bool) == Some(true) {
                        break;
                    }
                }
                let _ = tx.send(StreamEvent::Done(ProviderResponse {
                    text,
                    model: response_model,
                    prompt_tokens,
                    completion_tokens,
                }));
                Ok(())
            })();
            if let Err(err) = result {
                let _ = tx.send(StreamEvent::Failed(err));
            }
        })
    }
}

/// Google Gemini provider using the real Generative Language REST API.
pub struct GeminiProvider {
    endpoint: String,
    model: String,
    api_key: String,
    temperature: f32,
    max_output_tokens: u32,
    client: Client,
}

impl GeminiProvider {
    pub fn connect(config: &ProviderConfig) -> Result<Self, ProviderError> {
        let model = config
            .model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .ok_or_else(|| {
                ProviderError::Config(
                    "Gemini requires an explicit model in provider.model; no model ID is hardcoded"
                        .to_string(),
                )
            })?
            .to_string();
        let env_name = config
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .unwrap_or(DEFAULT_GEMINI_KEY_ENV);
        let api_key = std::env::var(env_name)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                ProviderError::MissingCredentials(format!(
                    "set environment variable {env_name} to the Gemini API key"
                ))
            })?;
        let endpoint = config
            .endpoint
            .clone()
            .unwrap_or_else(|| DEFAULT_GEMINI_ENDPOINT.to_string());
        let client = build_client(config.timeout_seconds)?;
        Ok(Self {
            endpoint: endpoint.trim_end_matches('/').to_string(),
            model,
            api_key,
            temperature: config.temperature,
            max_output_tokens: config.max_output_tokens,
            client,
        })
    }

    fn build_body(&self, request: &ProviderRequest) -> Value {
        let contents: Vec<Value> = request
            .messages
            .iter()
            .map(|message| {
                let mut parts = vec![json!({"text": message.text})];
                for image in &message.images {
                    parts.push(json!({
                        "inlineData": {
                            "mimeType": image.mime_type,
                            "data": image.base64(),
                        }
                    }));
                }
                json!({
                    "role": match message.role {
                        ProviderRole::User => "user",
                        ProviderRole::Assistant => "model",
                    },
                    "parts": parts,
                })
            })
            .collect();
        let mut generation_config = json!({
            "temperature": self.temperature,
            "maxOutputTokens": self.max_output_tokens,
        });
        if let Some(schema) = &request.response_schema {
            generation_config["responseMimeType"] = json!("application/json");
            generation_config["responseSchema"] = gemini_schema(schema);
        }
        let mut body = json!({
            "contents": contents,
            "generationConfig": generation_config,
        });
        if !request.system.trim().is_empty() {
            body["systemInstruction"] = json!({
                "parts": [{"text": request.system}]
            });
        }
        body
    }

    fn request_url(&self, stream: bool) -> String {
        if stream {
            format!(
                "{}/models/{}:streamGenerateContent?alt=sse",
                self.endpoint, self.model
            )
        } else {
            format!("{}/models/{}:generateContent", self.endpoint, self.model)
        }
    }
}

fn gemini_schema(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (key, item) in map {
                if key == "additionalProperties" {
                    continue;
                }
                if key == "type" {
                    let converted = item
                        .as_str()
                        .map(|name| Value::String(name.to_ascii_uppercase()))
                        .unwrap_or_else(|| gemini_schema(item));
                    out.insert(key.clone(), converted);
                } else if key == "properties" {
                    if let Some(properties) = item.as_object() {
                        let mut converted = serde_json::Map::new();
                        for (name, schema) in properties {
                            converted.insert(name.clone(), gemini_schema(schema));
                        }
                        out.insert(key.clone(), Value::Object(converted));
                    } else {
                        out.insert(key.clone(), item.clone());
                    }
                } else if key == "required" || key == "enum" {
                    out.insert(key.clone(), item.clone());
                } else {
                    out.insert(key.clone(), gemini_schema(item));
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(gemini_schema).collect()),
        other => other.clone(),
    }
}

fn gemini_extract_text(value: &Value) -> Result<(String, Option<u64>, Option<u64>), ProviderError> {
    if let Some(error) = value.get("error") {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| error.as_str())
            .unwrap_or("unknown Gemini error");
        return Err(ProviderError::Unavailable(message.to_string()));
    }
    let candidate = value
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|candidates| candidates.first());
    let Some(candidate) = candidate else {
        let blocked = value
            .get("promptFeedback")
            .and_then(|feedback| feedback.get("blockReason"))
            .and_then(Value::as_str)
            .unwrap_or("no candidates were returned");
        return Err(ProviderError::InvalidResponse(format!(
            "Gemini response has no candidates ({blocked})"
        )));
    };
    let mut text = String::new();
    if let Some(parts) = candidate
        .get("content")
        .and_then(|content| content.get("parts"))
        .and_then(Value::as_array)
    {
        for part in parts {
            if let Some(chunk) = part.get("text").and_then(Value::as_str) {
                text.push_str(chunk);
            }
        }
    }
    if text.is_empty() {
        if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str) {
            if reason != "STOP" {
                return Err(ProviderError::InvalidResponse(format!(
                    "Gemini finished without text ({reason})"
                )));
            }
        }
        return Err(ProviderError::InvalidResponse(
            "Gemini response contains no text".to_string(),
        ));
    }
    let usage = value.get("usageMetadata");
    let prompt_tokens = usage
        .and_then(|usage| usage.get("promptTokenCount"))
        .and_then(Value::as_u64);
    let completion_tokens = usage
        .and_then(|usage| usage.get("candidatesTokenCount"))
        .and_then(Value::as_u64);
    Ok((text, prompt_tokens, completion_tokens))
}

impl AiProvider for GeminiProvider {
    fn status(&self) -> ProviderStatus {
        ProviderStatus {
            available: true,
            label: format!("Gemini (cloud) · {} ({})", self.model, self.endpoint),
        }
    }

    fn supports_vision(&self) -> bool {
        true
    }

    fn is_cloud(&self) -> bool {
        true
    }

    fn generate(
        &self,
        request: &ProviderRequest,
        cancel: &CancellationToken,
    ) -> Result<ProviderResponse, ProviderError> {
        let url = self.request_url(false);
        let client = self.client.clone();
        let api_key = self.api_key.clone();
        let body = self.build_body(request);
        let model = self.model.clone();
        wait_cancellable(cancel, move || {
            let response = client
                .post(url)
                .header("x-goog-api-key", api_key)
                .header("content-type", "application/json")
                .json(&body)
                .send()
                .map_err(|err| map_transport_error(err, "Gemini"))?;
            let response = check_response(response, "Gemini")?;
            let text = response
                .text()
                .map_err(|err| map_transport_error(err, "Gemini"))?;
            let value: Value = serde_json::from_str(&text)
                .map_err(|err| ProviderError::InvalidResponse(format!("bad Gemini JSON: {err}")))?;
            let (content, prompt_tokens, completion_tokens) = gemini_extract_text(&value)?;
            Ok(ProviderResponse {
                text: content,
                model,
                prompt_tokens,
                completion_tokens,
            })
        })
    }

    fn generate_stream(
        &self,
        request: &ProviderRequest,
        cancel: &CancellationToken,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ProviderResponse, ProviderError> {
        let url = self.request_url(true);
        let client = self.client.clone();
        let api_key = self.api_key.clone();
        let body = self.build_body(request);
        let model = self.model.clone();
        run_stream(cancel, on_delta, move |tx| {
            let result = (|| -> Result<(), ProviderError> {
                let response = client
                    .post(url)
                    .header("x-goog-api-key", api_key)
                    .header("content-type", "application/json")
                    .json(&body)
                    .send()
                    .map_err(|err| map_transport_error(err, "Gemini"))?;
                let response = check_response(response, "Gemini")?;
                let mut full = String::new();
                let mut prompt_tokens = None;
                let mut completion_tokens = None;
                for line in BufReader::new(response).lines() {
                    let line = line.map_err(|err| {
                        ProviderError::Unavailable(format!("Gemini stream read failed: {err}"))
                    })?;
                    let Some(data) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let data = data.trim();
                    if data.is_empty() || data == "[DONE]" {
                        continue;
                    }
                    let value: Value = serde_json::from_str(data).map_err(|err| {
                        ProviderError::InvalidResponse(format!("bad Gemini stream JSON: {err}"))
                    })?;
                    if let Some(parts) = value
                        .get("candidates")
                        .and_then(Value::as_array)
                        .and_then(|candidates| candidates.first())
                        .and_then(|candidate| candidate.get("content"))
                        .and_then(|content| content.get("parts"))
                        .and_then(Value::as_array)
                    {
                        for part in parts {
                            if let Some(chunk) = part.get("text").and_then(Value::as_str) {
                                if !chunk.is_empty() {
                                    full.push_str(chunk);
                                    let _ = tx.send(StreamEvent::Delta(chunk.to_string()));
                                }
                            }
                        }
                    }
                    if let Some(usage) = value.get("usageMetadata") {
                        if let Some(count) = usage.get("promptTokenCount").and_then(Value::as_u64) {
                            prompt_tokens = Some(count);
                        }
                        if let Some(count) =
                            usage.get("candidatesTokenCount").and_then(Value::as_u64)
                        {
                            completion_tokens = Some(count);
                        }
                    }
                }
                if full.is_empty() {
                    return Err(ProviderError::InvalidResponse(
                        "Gemini stream returned no text".to_string(),
                    ));
                }
                let _ = tx.send(StreamEvent::Done(ProviderResponse {
                    text: full,
                    model: model.clone(),
                    prompt_tokens,
                    completion_tokens,
                }));
                Ok(())
            })();
            if let Err(err) = result {
                let _ = tx.send(StreamEvent::Failed(err));
            }
        })
    }
}

/// Resolve the configured provider into a concrete real provider. `Auto`
/// prefers the cloud Gemini API when an explicit model and API key environment
/// variable are configured, and only falls back to a local Ollama endpoint when
/// cloud Gemini is unavailable.
pub fn resolve_provider(config: &ProviderConfig) -> Result<Arc<dyn AiProvider>, ProviderError> {
    config.validate().map_err(ProviderError::Config)?;
    match config.provider {
        ProviderKind::None => Err(ProviderError::NotConfigured),
        ProviderKind::Ollama => Ok(Arc::new(OllamaProvider::connect(config)?)),
        ProviderKind::Gemini => Ok(Arc::new(GeminiProvider::connect(config)?)),
        ProviderKind::Auto => {
            let key_env = config
                .api_key_env
                .as_deref()
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .unwrap_or(DEFAULT_GEMINI_KEY_ENV);
            let has_key = std::env::var(key_env)
                .map(|value| !value.trim().is_empty())
                .unwrap_or(false);
            let has_model = config
                .model
                .as_deref()
                .map(str::trim)
                .is_some_and(|model| !model.is_empty());
            if has_model && has_key {
                match GeminiProvider::connect(config) {
                    Ok(provider) => Ok(Arc::new(provider)),
                    Err(gemini_error) => match OllamaProvider::connect(config) {
                        Ok(provider) => Ok(Arc::new(provider)),
                        Err(ollama_error) => Err(ProviderError::Unavailable(format!(
                            "Gemini failed: {gemini_error}; local Ollama failed: {ollama_error}"
                        ))),
                    },
                }
            } else {
                match OllamaProvider::connect(config) {
                    Ok(provider) => Ok(Arc::new(provider)),
                    Err(ollama_error) => Err(ProviderError::Unavailable(format!(
                        "No AI provider is available (configure provider.model and {key_env} or a local Ollama model; local Ollama: {ollama_error})"
                    ))),
                }
            }
        }
    }
}

/// Probe provider availability for the UI and diagnostics without starting a
/// request. Returns an explicit unavailable status when no provider works.
pub fn provider_status(config: &ProviderConfig) -> (Option<Arc<dyn AiProvider>>, ProviderStatus) {
    match resolve_provider(config) {
        Ok(provider) => {
            let status = provider.status();
            (Some(provider), status)
        }
        Err(err) => (
            None,
            ProviderStatus {
                available: false,
                label: err.to_string(),
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::Instant;

    static ENV_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct MockResponse {
        status: u16,
        content_type: &'static str,
        body: String,
        delay: Duration,
    }

    struct MockServer {
        endpoint: String,
        requests: Arc<Mutex<Vec<String>>>,
        thread: Option<JoinHandle<()>>,
    }

    impl MockServer {
        fn start(responses: Vec<MockResponse>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
            let address = listener.local_addr().expect("mock addr");
            let requests = Arc::new(Mutex::new(Vec::new()));
            let captured = Arc::clone(&requests);
            let thread = thread::spawn(move || {
                for response in responses {
                    let Ok((mut stream, _)) = listener.accept() else {
                        break;
                    };
                    let request = read_http_request(&mut stream);
                    captured.lock().unwrap().push(request);
                    if !response.delay.is_zero() {
                        thread::sleep(response.delay);
                    }
                    let reason = match response.status {
                        200 => "OK",
                        401 => "Unauthorized",
                        404 => "Not Found",
                        429 => "Too Many Requests",
                        _ => "Error",
                    };
                    let payload = format!(
                        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        response.status,
                        reason,
                        response.content_type,
                        response.body.len(),
                        response.body
                    );
                    let _ = stream.write_all(payload.as_bytes());
                    let _ = stream.flush();
                }
            });
            Self {
                endpoint: format!("http://{}", address),
                requests,
                thread: Some(thread),
            }
        }

        fn finish(mut self) -> Vec<String> {
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
            self.requests.lock().unwrap().clone()
        }
    }

    fn read_http_request(stream: &mut TcpStream) -> String {
        let mut data = Vec::new();
        let mut buffer = [0u8; 2048];
        let header_end;
        loop {
            match stream.read(&mut buffer) {
                Ok(0) => return String::from_utf8_lossy(&data).to_string(),
                Ok(read) => {
                    data.extend_from_slice(&buffer[..read]);
                    if let Some(index) = data.windows(4).position(|window| window == b"\r\n\r\n") {
                        header_end = index + 4;
                        break;
                    }
                }
                Err(_) => return String::from_utf8_lossy(&data).to_string(),
            }
        }
        let headers = String::from_utf8_lossy(&data[..header_end]).to_string();
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        while data.len() < header_end + content_length {
            match stream.read(&mut buffer) {
                Ok(0) | Err(_) => break,
                Ok(read) => data.extend_from_slice(&buffer[..read]),
            }
        }
        String::from_utf8_lossy(&data).to_string()
    }

    fn json_response(body: Value) -> MockResponse {
        MockResponse {
            status: 200,
            content_type: "application/json",
            body: body.to_string(),
            delay: Duration::ZERO,
        }
    }

    fn unique_env(prefix: &str) -> String {
        format!(
            "{prefix}_{}_{}",
            std::process::id(),
            ENV_COUNTER.fetch_add(1, Ordering::Relaxed)
        )
    }

    fn ollama_config(endpoint: &str, model: Option<&str>) -> ProviderConfig {
        ProviderConfig {
            provider: ProviderKind::Ollama,
            model: model.map(str::to_string),
            endpoint: Some(endpoint.to_string()),
            timeout_seconds: 5,
            ..ProviderConfig::default()
        }
    }

    fn tags_body(names: &[&str]) -> Value {
        json!({"models": names.iter().map(|name| json!({"name": name})).collect::<Vec<_>>()})
    }

    fn gemini_config(endpoint: &str, model: Option<&str>, env_name: &str) -> ProviderConfig {
        ProviderConfig {
            provider: ProviderKind::Gemini,
            model: model.map(str::to_string),
            endpoint: Some(endpoint.to_string()),
            api_key_env: Some(env_name.to_string()),
            timeout_seconds: 5,
            ..ProviderConfig::default()
        }
    }

    #[test]
    fn provider_config_validation_rejects_invalid_settings() {
        assert!(ProviderConfig::default().validate().is_ok());
        for config in [
            ProviderConfig {
                model: Some("  ".to_string()),
                ..ProviderConfig::default()
            },
            ProviderConfig {
                endpoint: Some("ftp://example.test".to_string()),
                ..ProviderConfig::default()
            },
            ProviderConfig {
                api_key_env: Some(String::new()),
                ..ProviderConfig::default()
            },
            ProviderConfig {
                temperature: 3.0,
                ..ProviderConfig::default()
            },
            ProviderConfig {
                max_output_tokens: 0,
                ..ProviderConfig::default()
            },
            ProviderConfig {
                timeout_seconds: 0,
                ..ProviderConfig::default()
            },
        ] {
            assert!(config.validate().is_err(), "{config:?}");
        }
        let disabled = resolve_provider(&ProviderConfig::disabled())
            .err()
            .expect("disabled provider must fail");
        assert_eq!(disabled, ProviderError::NotConfigured);
    }

    #[test]
    fn ollama_connects_checks_tags_and_generates_structured_vision_response() {
        let server = MockServer::start(vec![
            json_response(tags_body(&["vision-model:latest"])),
            json_response(json!({
                "model": "vision-model:latest",
                "message": {"role": "assistant", "content": "{\"ok\":true}"},
                "prompt_eval_count": 12,
                "eval_count": 7
            })),
        ]);
        let config = ollama_config(&server.endpoint, Some("vision-model:latest"));
        let provider = OllamaProvider::connect(&config).unwrap();
        assert!(provider.status().available);
        assert!(provider.status().label.contains("vision-model:latest"));
        assert!(provider.supports_vision());

        let request = ProviderRequest {
            system: "system prompt".to_string(),
            messages: vec![ProviderMessage::user("look")
                .with_images(vec![ProviderImage::new("image/jpeg", vec![1, 2, 3, 4])])],
            response_schema: Some(json!({"type": "object"})),
        };
        let response = provider
            .generate(&request, &CancellationToken::new())
            .unwrap();
        assert_eq!(response.text, "{\"ok\":true}");
        assert_eq!(response.model, "vision-model:latest");
        assert_eq!(response.prompt_tokens, Some(12));
        assert_eq!(response.completion_tokens, Some(7));

        let requests = server.finish();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].starts_with("GET /api/tags HTTP/1.1"));
        assert!(requests[1].starts_with("POST /api/chat HTTP/1.1"));
        let body: Value =
            serde_json::from_str(requests[1].split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(body["model"], "vision-model:latest");
        assert_eq!(body["stream"], false);
        assert_eq!(body["format"], json!({"type": "object"}));
        assert_eq!(body["options"]["temperature"], 0.0);
        assert_eq!(body["options"]["num_predict"], 1024);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["images"][0], "AQIDBA==");
    }

    #[test]
    fn ollama_streams_ndjson_deltas_and_accumulates_text() {
        let stream_body = [
            json!({"model": "vision-model:latest", "message": {"content": "Hel"}, "done": false}),
            json!({"model": "vision-model:latest", "message": {"content": "lo"}, "done": false}),
            json!({
                "model": "vision-model:latest",
                "message": {"content": ""},
                "done": true,
                "prompt_eval_count": 3,
                "eval_count": 2
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let server = MockServer::start(vec![
            json_response(tags_body(&["vision-model:latest"])),
            MockResponse {
                status: 200,
                content_type: "application/x-ndjson",
                body: stream_body,
                delay: Duration::ZERO,
            },
        ]);
        let config = ollama_config(&server.endpoint, None);
        let provider = OllamaProvider::connect(&config).unwrap();
        let request = ProviderRequest {
            system: String::new(),
            messages: vec![ProviderMessage::user("hi")],
            response_schema: None,
        };
        let mut deltas = Vec::new();
        let response = provider
            .generate_stream(&request, &CancellationToken::new(), &mut |delta| {
                deltas.push(delta.to_string())
            })
            .unwrap();
        assert_eq!(deltas, vec!["Hel", "lo"]);
        assert_eq!(response.text, "Hello");
        assert_eq!(response.completion_tokens, Some(2));
        let requests = server.finish();
        assert_eq!(requests.len(), 2);
        assert!(requests[1]
            .split("\r\n\r\n")
            .nth(1)
            .unwrap()
            .contains("\"stream\":true"));
    }

    #[test]
    fn ollama_requires_local_model_and_never_downloads() {
        let server = MockServer::start(vec![json_response(tags_body(&["other:latest"]))]);
        let config = ollama_config(&server.endpoint, Some("missing:latest"));
        let error = OllamaProvider::connect(&config).err().unwrap();
        assert!(matches!(error, ProviderError::ModelNotFound(_)));
        assert!(error.to_string().contains("never downloads"));
        assert_eq!(server.finish().len(), 1);

        let server = MockServer::start(vec![json_response(tags_body(&[]))]);
        let config = ollama_config(&server.endpoint, None);
        let error = OllamaProvider::connect(&config).err().unwrap();
        assert!(matches!(error, ProviderError::ModelNotFound(_)));
        assert_eq!(server.finish().len(), 1);
    }

    #[test]
    fn gemini_requires_explicit_model_and_environment_key() {
        let env_name = unique_env("ENAM_GEMINI_KEY");
        let config = gemini_config("http://127.0.0.1:1", None, &env_name);
        assert!(matches!(
            GeminiProvider::connect(&config).err(),
            Some(ProviderError::Config(_))
        ));

        let config = gemini_config("http://127.0.0.1:1", Some("test-model"), &env_name);
        let error = GeminiProvider::connect(&config).err().unwrap();
        assert!(matches!(error, ProviderError::MissingCredentials(_)));
        assert!(error.to_string().contains(&env_name));
    }

    #[test]
    fn gemini_builds_structured_vision_request_and_parses_response() {
        let env_name = unique_env("ENAM_GEMINI_KEY");
        std::env::set_var(&env_name, "test-key-secret");
        let server = MockServer::start(vec![json_response(json!({
            "candidates": [{
                "content": {"parts": [{"text": "{\"verified\":true}"}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4}
        }))]);
        let config = gemini_config(&server.endpoint, Some("test-model"), &env_name);
        let provider = GeminiProvider::connect(&config).unwrap();
        assert!(!provider.status().label.contains("test-key-secret"));
        let request = ProviderRequest {
            system: "be precise".to_string(),
            messages: vec![ProviderMessage::user("describe")
                .with_images(vec![ProviderImage::new("image/png", vec![9, 8, 7])])],
            response_schema: Some(json!({
                "type": "object",
                "properties": {
                    "verified": {"type": "boolean"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}},
                            "required": ["name"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["verified"],
                "additionalProperties": false
            })),
        };
        let response = provider
            .generate(&request, &CancellationToken::new())
            .unwrap();
        assert_eq!(response.text, "{\"verified\":true}");
        assert_eq!(response.prompt_tokens, Some(9));
        assert_eq!(response.completion_tokens, Some(4));
        let requests = server.finish();
        std::env::remove_var(&env_name);
        assert_eq!(requests.len(), 1);
        let (headers, body) = requests[0].split_once("\r\n\r\n").unwrap();
        assert!(headers.starts_with("POST /models/test-model:generateContent HTTP/1.1"));
        assert!(headers
            .to_ascii_lowercase()
            .contains("x-goog-api-key: test-key-secret"));
        let body: Value = serde_json::from_str(body).unwrap();
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "be precise");
        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(body["contents"][0]["parts"][0]["text"], "describe");
        assert_eq!(
            body["contents"][0]["parts"][1]["inlineData"]["mimeType"],
            "image/png"
        );
        assert_eq!(
            body["contents"][0]["parts"][1]["inlineData"]["data"],
            "CQgH"
        );
        let generation = &body["generationConfig"];
        assert_eq!(generation["responseMimeType"], "application/json");
        assert_eq!(generation["responseSchema"]["type"], "OBJECT");
        assert_eq!(
            generation["responseSchema"]["properties"]["verified"]["type"],
            "BOOLEAN"
        );
        assert_eq!(
            generation["responseSchema"]["properties"]["items"]["items"]["type"],
            "OBJECT"
        );
        assert!(generation["responseSchema"]
            .get("additionalProperties")
            .is_none());
        assert!(generation["responseSchema"]["properties"]["items"]["items"]
            .get("additionalProperties")
            .is_none());
    }

    #[test]
    fn gemini_streams_sse_deltas_from_all_parts() {
        let env_name = unique_env("ENAM_GEMINI_KEY");
        std::env::set_var(&env_name, "stream-key");
        let sse = [
            format!(
                "data: {}",
                json!({"candidates": [{"content": {"parts": [{"text": "{\"a\":"}, {"text": "1"}]}}]})
            ),
            format!(
                "data: {}",
                json!({
                    "candidates": [{"content": {"parts": [{"text": "}"}]}}],
                    "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3}
                })
            ),
        ]
        .join("\n\n");
        let server = MockServer::start(vec![MockResponse {
            status: 200,
            content_type: "text/event-stream",
            body: sse,
            delay: Duration::ZERO,
        }]);
        let config = gemini_config(&server.endpoint, Some("test-model"), &env_name);
        let provider = GeminiProvider::connect(&config).unwrap();
        let request = ProviderRequest {
            system: String::new(),
            messages: vec![ProviderMessage::user("go")],
            response_schema: None,
        };
        let mut deltas = Vec::new();
        let response = provider
            .generate_stream(&request, &CancellationToken::new(), &mut |delta| {
                deltas.push(delta.to_string())
            })
            .unwrap();
        let requests = server.finish();
        std::env::remove_var(&env_name);
        assert_eq!(deltas, vec!["{\"a\":", "1", "}"]);
        assert_eq!(response.text, "{\"a\":1}");
        assert_eq!(response.prompt_tokens, Some(5));
        assert_eq!(response.completion_tokens, Some(3));
        assert!(requests[0]
            .starts_with("POST /models/test-model:streamGenerateContent?alt=sse HTTP/1.1"));
    }

    #[test]
    fn provider_streaming_cancellation_returns_promptly() {
        let server = MockServer::start(vec![
            json_response(tags_body(&["vision-model"])),
            MockResponse {
                status: 200,
                content_type: "application/x-ndjson",
                body: json!({
                    "model": "vision-model",
                    "message": {"content": "late"},
                    "done": true
                })
                .to_string(),
                delay: Duration::from_millis(400),
            },
        ]);
        let config = ollama_config(&server.endpoint, Some("vision-model"));
        let provider = OllamaProvider::connect(&config).unwrap();
        let request = ProviderRequest {
            system: String::new(),
            messages: vec![ProviderMessage::user("slow stream")],
            response_schema: None,
        };
        let cancel = CancellationToken::new();
        let cancel_thread = cancel.clone();
        let trigger = thread::spawn(move || {
            thread::sleep(Duration::from_millis(40));
            cancel_thread.cancel();
        });
        let started = Instant::now();
        let mut deltas = Vec::new();
        let result = provider.generate_stream(&request, &cancel, &mut |delta| {
            deltas.push(delta.to_string())
        });
        let elapsed = started.elapsed();
        trigger.join().unwrap();
        assert_eq!(result, Err(ProviderError::Cancelled));
        assert!(deltas.is_empty());
        assert!(
            elapsed < Duration::from_millis(250),
            "stream cancellation waited {elapsed:?}"
        );
        assert_eq!(server.finish().len(), 2);
    }

    #[test]
    fn provider_http_errors_are_mapped_explicitly() {
        let server = MockServer::start(vec![MockResponse {
            status: 429,
            content_type: "application/json",
            body: json!({"error": {"message": "quota exhausted"}}).to_string(),
            delay: Duration::ZERO,
        }]);
        let env_name = unique_env("ENAM_GEMINI_KEY");
        std::env::set_var(&env_name, "key");
        let config = gemini_config(&server.endpoint, Some("test-model"), &env_name);
        let provider = GeminiProvider::connect(&config).unwrap();
        let request = ProviderRequest {
            system: String::new(),
            messages: vec![ProviderMessage::user("go")],
            response_schema: None,
        };
        let error = provider
            .generate(&request, &CancellationToken::new())
            .unwrap_err();
        let requests = server.finish();
        std::env::remove_var(&env_name);
        assert!(
            matches!(error, ProviderError::QuotaExceeded(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains("quota exhausted"));
        assert_eq!(requests.len(), 1);

        let server = MockServer::start(vec![MockResponse {
            status: 401,
            content_type: "application/json",
            body: json!({"error": {"message": "bad key"}}).to_string(),
            delay: Duration::ZERO,
        }]);
        let env_name = unique_env("ENAM_GEMINI_KEY");
        std::env::set_var(&env_name, "key");
        let config = gemini_config(&server.endpoint, Some("test-model"), &env_name);
        let provider = GeminiProvider::connect(&config).unwrap();
        let error = provider
            .generate(&request, &CancellationToken::new())
            .unwrap_err();
        let _ = server.finish();
        std::env::remove_var(&env_name);
        assert!(matches!(error, ProviderError::Unauthorized(_)), "{error:?}");
    }

    #[test]
    fn provider_cancellation_is_prompt_during_http_request() {
        let server = MockServer::start(vec![
            json_response(tags_body(&["vision-model"])),
            MockResponse {
                status: 200,
                content_type: "application/json",
                body: json!({"message": {"content": "late"}}).to_string(),
                delay: Duration::from_millis(400),
            },
        ]);
        let config = ollama_config(&server.endpoint, Some("vision-model"));
        let provider = OllamaProvider::connect(&config).unwrap();
        let request = ProviderRequest {
            system: String::new(),
            messages: vec![ProviderMessage::user("slow")],
            response_schema: None,
        };
        let cancel = CancellationToken::new();
        let cancel_thread = cancel.clone();
        let trigger = thread::spawn(move || {
            thread::sleep(Duration::from_millis(40));
            cancel_thread.cancel();
        });
        let started = Instant::now();
        let result = provider.generate(&request, &cancel);
        let elapsed = started.elapsed();
        trigger.join().unwrap();
        assert_eq!(result, Err(ProviderError::Cancelled));
        assert!(
            elapsed < Duration::from_millis(250),
            "cancellation waited {elapsed:?}"
        );
        // Let the mock server finish its delayed response so the test leaves
        // no background thread behind.
        assert_eq!(server.finish().len(), 2);
    }

    #[test]
    fn defaults_to_gemini_cloud_without_falling_back_to_local_ollama() {
        let env_name = unique_env("ENAM_DEFAULT_GEMINI_KEY");
        let config = ProviderConfig {
            api_key_env: Some(env_name.clone()),
            ..ProviderConfig::default()
        };
        assert_eq!(config.provider, ProviderKind::Gemini);
        assert_eq!(config.model.as_deref(), Some(DEFAULT_GEMINI_MODEL));

        let error = resolve_provider(&config).err().unwrap();
        assert!(matches!(
            error,
            ProviderError::MissingCredentials(ref name) if name.contains(&env_name)
        ));

        std::env::set_var(&env_name, "default-key");
        let provider = resolve_provider(&config).unwrap();
        std::env::remove_var(&env_name);
        assert!(provider.is_cloud());
        assert!(provider.status().label.contains("Gemini"));
        assert!(provider.status().label.contains(DEFAULT_GEMINI_MODEL));
    }

    #[test]
    fn auto_prefers_configured_gemini_and_falls_back_to_ollama() {
        let env_name = unique_env("ENAM_GEMINI_KEY");
        std::env::set_var(&env_name, "auto-key");
        let config = ProviderConfig {
            provider: ProviderKind::Auto,
            model: Some("gemini-model".to_string()),
            endpoint: Some("https://example.invalid/v1beta".to_string()),
            api_key_env: Some(env_name.clone()),
            ..ProviderConfig::default()
        };
        let provider = resolve_provider(&config).unwrap();
        assert!(provider.status().label.contains("Gemini"));
        assert!(provider.is_cloud());
        std::env::remove_var(&env_name);

        let server = MockServer::start(vec![json_response(tags_body(&["local-model"]))]);
        let config = ProviderConfig {
            provider: ProviderKind::Auto,
            model: None,
            endpoint: Some(server.endpoint.clone()),
            ..ProviderConfig::default()
        };
        let provider = resolve_provider(&config).unwrap();
        assert!(provider.status().label.contains("Ollama"));
        assert!(provider.status().label.contains("local-model"));
        let requests = server.finish();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].starts_with("GET /api/tags"));
    }
}

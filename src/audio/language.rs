//! Languages supported by local speech recognition and playback.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpeechLanguage {
    #[default]
    English,
    French,
}

impl SpeechLanguage {
    pub const ALL: [Self; 2] = [Self::English, Self::French];

    /// ISO 639-1 code accepted by whisper.cpp and speech-dispatcher.
    pub fn code(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::French => "fr",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::French => "French",
        }
    }
}

impl fmt::Display for SpeechLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for SpeechLanguage {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "en" | "english" => Ok(Self::English),
            "fr" | "french" | "francais" | "français" => Ok(Self::French),
            other => Err(format!(
                "unsupported speech language '{other}' (expected English/en or French/fr)"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_have_iso_codes_and_parse_aliases() {
        assert_eq!(SpeechLanguage::English.code(), "en");
        assert_eq!(SpeechLanguage::French.code(), "fr");
        assert_eq!(
            "fr".parse::<SpeechLanguage>().unwrap(),
            SpeechLanguage::French
        );
        assert_eq!(
            "English".parse::<SpeechLanguage>().unwrap(),
            SpeechLanguage::English
        );
        assert!("de".parse::<SpeechLanguage>().is_err());
    }
}
